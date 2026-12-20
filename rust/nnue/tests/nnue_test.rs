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
        // A loaded machine can stop a thread for a long time: the limit is wide.
        assert!(took < 200., "took {took} ms");
        let sq = result.best.unwrap();
        assert_ne!(moves(me, opp) & (1u64 << sq), 0);
        assert!(result.depth >= 3, "depth {}", result.depth);
    }
}

fn build_synthetic_pnn2(pat_set: u16, global_dim: u16, pairwise: bool) -> Vec<u8> {
    let width = 32usize;
    let h1 = 32usize;
    let h2 = 32usize;
    let buckets = 8usize;
    let (n_groups, total_features) =
        if pat_set == 0 { (11usize, 61_389usize) } else { (12, 143_766) };
    let act_dim = if pairwise { width } else { 2 * width };
    let in_dim = act_dim + usize::from(global_dim);
    let flags = if pairwise { 2u16 } else { 0u16 };
    let mut out = Vec::new();
    out.extend_from_slice(b"PNN2");
    for v in [2u16, width as u16, h1 as u16, h2 as u16, buckets as u16, pat_set, global_dim, flags]
    {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(total_features as u32).to_le_bytes());
    let mut rng = 0x1234_5678_9ABC_DEF1u64 ^ u64::from(pat_set);
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for _ in 0..n_groups {
        out.extend_from_slice(&0.002f32.to_le_bytes());
    }
    for _ in 0..total_features * width {
        out.push(((next_u64() % 251) as i8).wrapping_sub(125) as u8);
    }
    let mut push_f32s = |n: usize, scale: f32| {
        for _ in 0..n {
            let u = (next_u64() & 0xFFFF) as f32 / 32768.0 - 1.0;
            out.extend_from_slice(&(u * scale).to_le_bytes());
        }
    };
    push_f32s(width, 0.2);
    push_f32s(buckets * h1 * in_dim, 0.1);
    push_f32s(buckets * h1, 0.05);
    push_f32s(buckets * h2 * h1, 0.1);
    push_f32s(buckets * h2, 0.05);
    push_f32s(buckets * h2, 0.2);
    push_f32s(buckets, 0.1);
    push_f32s(buckets * in_dim, 0.05);
    out
}

fn rot90_bb(mut x: u64) -> u64 {
    let mut out = 0u64;
    while x != 0 {
        let sq = x.trailing_zeros() as usize;
        x &= x - 1;
        let (r, c) = (sq / 8, sq % 8);
        out |= 1u64 << (c * 8 + (7 - r));
    }
    out
}

fn transpose_bb(mut x: u64) -> u64 {
    let mut out = 0u64;
    while x != 0 {
        let sq = x.trailing_zeros() as usize;
        x &= x - 1;
        let (r, c) = (sq / 8, sq % 8);
        out |= 1u64 << (c * 8 + r);
    }
    out
}

#[test]
fn pnn2_incremental_parity_and_d4_invariance() {
    for (pat_set, pairwise) in [(0u16, false), (1u16, false), (1u16, true)] {
        let bytes = build_synthetic_pnn2(pat_set, 16, pairwise);
        let net = Nnue::load(&bytes).unwrap();
        let mut st = net.new_stack(130);
        let mut ref_st = net.new_stack(2);
        // Incremental play/pass vs refresh parity across 8 full random games.
        for seed in 0..8u64 {
            let (mut me, mut opp) = position(0, seed);
            net.refresh_ply(&mut st, 0, me, opp);
            let mut rng = seed.wrapping_mul(6364136223846793005) | 1;
            let mut ply = 0usize;
            loop {
                let legal = moves(me, opp);
                if legal == 0 {
                    if moves(opp, me) == 0 {
                        break;
                    }
                    net.pass_ply(&mut st, ply);
                    (me, opp) = (opp, me);
                } else {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let mut pick = legal;
                    for _ in 0..(rng >> 33) % u64::from(legal.count_ones()) {
                        pick &= pick - 1;
                    }
                    let sq = pick.trailing_zeros();
                    let f = flips(me, opp, sq);
                    net.play_ply(&mut st, ply, sq, f);
                    (me, opp) = play(me, opp, sq, f);
                }
                ply += 1;
                let v_inc = net.eval_ply(&st, ply);
                net.refresh_ply(&mut ref_st, 0, me, opp);
                let v_ref = net.eval_ply(&ref_st, 0);
                assert!(
                    (v_inc - v_ref).abs() < 1e-5,
                    "pat_set {pat_set} seed {seed} ply {ply}: inc={v_inc} vs ref={v_ref}"
                );
            }
        }
        // D4 symmetry invariance across all 8 symmetries on 25 positions.
        for seed in 0..25u64 {
            let (me, opp) = position((seed % 50) as u32, seed + 500);
            net.refresh_ply(&mut ref_st, 0, me, opp);
            let base = net.eval_ply(&ref_st, 0);
            for tr in [false, true] {
                let (mut a, mut b) =
                    if tr { (transpose_bb(me), transpose_bb(opp)) } else { (me, opp) };
                for k in 0..4 {
                    net.refresh_ply(&mut ref_st, 0, a, b);
                    let v = net.eval_ply(&ref_st, 0);
                    assert!(
                        (v - base).abs() < 1e-5,
                        "pat_set {pat_set} seed {seed} tr={tr} rot={k}: {v} vs {base}"
                    );
                    a = rot90_bb(a);
                    b = rot90_bb(b);
                }
            }
        }
    }
}

#[test]
fn solve_exact_diff_matches_full_exact_search() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let tt_ref = Tt::new(16);
    let tt_bi = Tt::new(16);
    for seed in 0..20u64 {
        let plies = 46 + (seed % 7) as u32;
        let (me, opp) = position(plies, seed + 100);
        if moves(me, opp) == 0 && moves(opp, me) == 0 {
            continue;
        }
        tt_ref.clear();
        tt_bi.clear();
        let ref_res = reversi_nnue::search::search_depth(&net, &tt_ref, me, opp, 64);
        let (bi_diff, _) = reversi_nnue::search::solve_exact_diff(&net, &tt_bi, me, opp);
        assert_eq!(
            reversi_nnue::search::final_score(bi_diff),
            ref_res.score,
            "seed {seed} plies {plies}: bi_diff={bi_diff} vs ref_score={}",
            ref_res.score
        );
    }
}

#[test]
fn search_nodes_returns_legal_move_within_budget() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let tt = Tt::new(16);
    for seed in 0..5u64 {
        let (me, opp) = position(12, seed + 42);
        let r = reversi_nnue::search::search_nodes(&net, &tt, me, opp, 20_000);
        let sq = r.best.expect("legal move");
        assert_ne!(moves(me, opp) & (1u64 << sq), 0);
        assert!(r.depth >= 3, "depth {}", r.depth);
    }
}

#[test]
fn search_nodes_with_checkpoint_captures_mid_search_snapshot() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let tt = Tt::new(16);
    let (me, opp) = position(16, 123);
    let (ckpt, fin) =
        reversi_nnue::search::search_nodes_with_checkpoint(&net, &tt, me, opp, 4_000, 40_000);
    let sq_c = ckpt.best.expect("checkpoint move");
    let sq_f = fin.best.expect("final move");
    assert_ne!(moves(me, opp) & (1u64 << sq_c), 0);
    assert_ne!(moves(me, opp) & (1u64 << sq_f), 0);
    assert!(ckpt.nodes >= 4_000, "ckpt nodes {}", ckpt.nodes);
    assert!(ckpt.depth <= fin.depth, "ckpt depth {} > final depth {}", ckpt.depth, fin.depth);
    assert!(fin.nodes >= ckpt.nodes, "final nodes {} < ckpt nodes {}", fin.nodes, ckpt.nodes);
}
