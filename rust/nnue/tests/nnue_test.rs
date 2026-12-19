use std::sync::OnceLock;
use std::time::Instant;

use reversi_mcts::endgame::solve;
use reversi_mcts::random_opening;
use reversi_minimax::board::Board;
use reversi_nn::layers::softmax;
use reversi_nn::net::NueRev;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::board::stable_discs;
use reversi_nnue::search::final_score;
use reversi_nnue::search_position;

static WEIGHTS: &[u8] = include_bytes!("../../../weights/nuerev/champion.bin");

fn clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.
}

/// `(me, opp)` of a random position after `plies` moves.
fn position(plies: u32, seed: u64) -> (u64, u64) {
    let (board, black) = random_opening(plies, seed);
    if black { (board.black, board.white) } else { (board.white, board.black) }
}

#[test]
fn moves_and_flips_match_the_reference_board() {
    for seed in 0..300 {
        let (me, opp) = position((seed % 55) as u32, seed);
        let board = Board::new(me, opp);
        assert_eq!(moves(me, opp), board.legal_moves(true), "seed {seed}");
        let mut legal = moves(me, opp);
        while legal != 0 {
            let sq = legal.trailing_zeros();
            legal &= legal - 1;
            let next = board.apply_move(true, 1u64 << sq);
            assert_eq!(play(me, opp, sq, flips(me, opp, sq)), (next.white, next.black));
        }
    }
}

#[test]
fn incremental_accumulators_match_a_refresh() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let n = net.acc_len();
    let (mut parent, mut child, mut fresh) = (vec![0i16; n], vec![0i16; n], vec![0i16; n]);
    for seed in 0..20 {
        let (mut me, mut opp) = position(0, seed);
        net.refresh(me, opp, &mut parent);
        let mut rng = seed;
        loop {
            let legal = moves(me, opp);
            if legal == 0 {
                if moves(opp, me) == 0 {
                    break;
                }
                net.pass(&parent, &mut child);
                (me, opp) = (opp, me);
            } else {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mut pick = legal;
                for _ in 0..(rng >> 33) % u64::from(legal.count_ones()) {
                    pick &= pick - 1;
                }
                let sq = pick.trailing_zeros();
                let f = flips(me, opp, sq);
                net.play(&parent, &mut child, sq, f);
                (me, opp) = play(me, opp, sq, f);
            }
            std::mem::swap(&mut parent, &mut child);
            net.refresh(me, opp, &mut fresh);
            for (a, b) in parent.iter().zip(&fresh) {
                assert_eq!(a, b, "incremental accumulator must be bit-exact with refresh");
            }
        }
    }
}

#[test]
fn evaluation_matches_the_mcts_network() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let reference = NueRev::load(WEIGHTS).unwrap();
    let mut acc = vec![0i16; net.acc_len()];
    for seed in 0..50 {
        let (me, opp) = position((seed % 50) as u32, seed);
        net.refresh(me, opp, &mut acc);
        let mut logits = [0.; 64];
        let value = net.policy(&acc, &mut logits);
        assert!((value - net.evaluate(&acc)).abs() < 1e-6);
        softmax(&mut logits);
        let (policy, ref_value) = reference.forward(me, opp);
        assert!((value.tanh() - ref_value).abs() < 1e-2, "{} vs {ref_value}", value.tanh());
        for (a, b) in logits.iter().zip(&policy) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
    }
}

#[test]
fn deep_enough_search_solves_the_endgame() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let tt = Tt::new(16);
    let mut checked = 0;
    for seed in 0..40 {
        let (me, opp) = position(46 + (seed % 4) as u32, seed);
        if moves(me, opp) == 0 || (!(me | opp)).count_ones() < 10 {
            continue;
        }
        checked += 1;
        let (_, diff) = solve(Board::new(me, opp), true);
        let result = search_position(&net, &tt, me, opp, 1e9, 1, clock);
        assert!(result.exact, "seed {seed}");
        assert_eq!(result.score, final_score(diff), "seed {seed}");
        // The move reaches the score.
        let sq = result.best.unwrap();
        let (a, b) = play(me, opp, sq, flips(me, opp, sq));
        let (_, after) = solve(Board::new(a, b), true);
        assert_eq!(-after, diff, "seed {seed}");
    }
    assert!(checked >= 20, "only {checked} endgames");
}

#[test]
fn threads_agree_on_solved_positions() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let tt = Tt::new(16);
    for seed in 100..110 {
        let (me, opp) = position(48, seed);
        if moves(me, opp) == 0 {
            continue;
        }
        let (_, diff) = solve(Board::new(me, opp), true);
        tt.clear();
        let result = search_position(&net, &tt, me, opp, 1e9, 4, clock);
        assert_eq!(result.score, final_score(diff), "seed {seed}");
    }
}

#[test]
fn stable_discs_are_never_flipped() {
    for seed in 0..80u64 {
        let (mut me, mut opp) = position(20 + (seed % 32) as u32, seed + 900);
        let mut s_me = stable_discs(me, opp);
        let mut s_opp = stable_discs(opp, me);
        assert_eq!(s_me & !me, 0);
        assert_eq!(s_opp & !opp, 0);
        let mut rng = seed.wrapping_mul(6364136223846793005) | 1;
        loop {
            let legal = moves(me, opp);
            if legal == 0 {
                if moves(opp, me) == 0 {
                    break;
                }
                (me, opp) = (opp, me);
                std::mem::swap(&mut s_me, &mut s_opp);
                continue;
            }
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut pick = legal;
            for _ in 0..(rng >> 33) % u64::from(legal.count_ones()) {
                pick &= pick - 1;
            }
            let sq = pick.trailing_zeros();
            let f = flips(me, opp, sq);
            assert_eq!(f & s_opp, 0, "seed {seed}: stable opponent disc flipped!");
            (me, opp) = play(me, opp, sq, f);
            std::mem::swap(&mut s_me, &mut s_opp);
            s_me |= stable_discs(me, opp);
            s_opp |= stable_discs(opp, me);
        }
    }
}

#[test]
fn a_timed_search_returns_in_time_with_a_legal_move() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let tt = Tt::new(16);
    for seed in 0..5 {
        let (me, opp) = position(10, seed);
        let start = clock();
        let result = search_position(&net, &tt, me, opp, 50., 2, clock);
        let took = clock() - start;
        assert!(took < 80., "took {took} ms");
        let sq = result.best.unwrap();
        assert_ne!(moves(me, opp) & (1u64 << sq), 0);
        assert!(result.depth >= 3, "depth {}", result.depth);
    }
}
