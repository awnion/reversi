//! Micro-benchmarks and search diagnostics for `reversi_nnue`.
//!
//! Run with: `cargo run --release -p reversi_nnue --example bench`

use std::time::Instant;

use reversi_mcts::random_opening;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::search::search_depth;

static WEIGHTS: &[u8] = include_bytes!("../../../weights/nuerev/champion.bin");

fn pos(plies: u32, seed: u64) -> (u64, u64) {
    let (board, black) = random_opening(plies, seed);
    if black { (board.black, board.white) } else { (board.white, board.black) }
}

fn main() {
    let net = Nnue::load(WEIGHTS).unwrap();
    let w2 = net.acc_len();
    let mut acc = vec![0i16; w2];
    let mut child = vec![0i16; w2];
    let scale = Nnue::acc_scale();

    // 1. Accumulator statistics: sparsity and dynamic range.
    let (mut total, mut positive, mut saturated) = (0usize, 0usize, 0usize);
    let (mut acc_min, mut acc_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for seed in 0..200 {
        let (me, opp) = pos(6 + (seed % 46) as u32, seed);
        net.refresh(me, opp, &mut acc);
        for &v in &acc {
            let vf = f32::from(v) / scale;
            total += 1;
            if v > 0 {
                positive += 1;
            }
            if vf >= 1. {
                saturated += 1;
            }
            acc_min = acc_min.min(vf);
            acc_max = acc_max.max(vf);
        }
    }
    println!(
        "acc stats: active {:.1}%, saturated {:.1}%, range [{:.3}, {:.3}]",
        100. * positive as f64 / total as f64,
        100. * saturated as f64 / total as f64,
        acc_min,
        acc_max,
    );

    // 2. Micro-timings: evaluate, policy, play, moves+flips.
    let positions: Vec<(u64, u64)> = (0..64).map(|s| pos(12 + (s % 36) as u32, s)).collect();
    let mut accs: Vec<Vec<i16>> = positions
        .iter()
        .map(|&(me, opp)| {
            let mut a = vec![0i16; w2];
            net.refresh(me, opp, &mut a);
            a
        })
        .collect();

    let n = 200_000usize;
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for i in 0..n {
        sink += net.evaluate(&accs[i & 63]);
    }
    let dt_eval = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut logits = [0.; 64];
    for i in 0..n {
        sink += net.policy(&accs[i & 63], &mut logits) + logits[i & 63];
    }
    let dt_pol = t0.elapsed().as_secs_f64();

    let sample_moves: Vec<(u32, u64)> = positions
        .iter()
        .map(|&(me, opp)| {
            let m = moves(me, opp);
            let sq = if m != 0 { m.trailing_zeros() } else { 0 };
            (sq, flips(me, opp, sq))
        })
        .collect();
    let t0 = Instant::now();
    for i in 0..n {
        let (sq, f) = sample_moves[i & 63];
        net.play(&accs[i & 63], &mut child, sq, f);
        sink += f32::from(child[i & 63]);
    }
    let dt_play = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut bsink = 0u64;
    for i in 0..n * 10 {
        let (me, opp) = positions[i & 63];
        let mut m = moves(me, opp);
        bsink ^= m;
        if m != 0 {
            let sq = m.trailing_zeros();
            let f = flips(me, opp, sq);
            let (a, b) = play(me, opp, sq, f);
            bsink ^= a ^ b;
            m &= m - 1;
            bsink ^= m;
        }
    }
    let dt_board = t0.elapsed().as_secs_f64();

    println!(
        "micro: eval {:.0} ns ({:.2} M/s) | policy {:.0} ns | play_acc {:.0} ns | moves+flips {:.0} ns | sink={:.1} {}",
        dt_eval / n as f64 * 1e9,
        n as f64 / dt_eval / 1e6,
        dt_pol / n as f64 * 1e9,
        dt_play / n as f64 * 1e9,
        dt_board / (n * 10) as f64 * 1e9,
        sink,
        bsink
    );
    let _ = &mut accs;

    // 3. Fixed-depth search benchmark (depth 8 on 24 midgame positions).
    let tt = Tt::new(16);
    let t0 = Instant::now();
    let mut nodes = 0u64;
    let mut sum_score = 0i64;
    for seed in 0..24 {
        let (me, opp) = pos(10 + (seed % 26) as u32, seed + 100);
        tt.clear();
        let r = search_depth(&net, &tt, me, opp, 8);
        nodes += r.nodes;
        sum_score += i64::from(r.score);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "depth 8 (24 pos): {:.3} s, {} nodes ({:.0} nodes/pos, {:.0} k nps), checksum={}",
        dt,
        nodes,
        nodes as f64 / 24.,
        nodes as f64 / dt / 1000.,
        sum_score
    );

    // 4. Exact endgame benchmark (14 empties, 24 positions).
    let t0 = Instant::now();
    let mut eg_nodes = 0u64;
    let mut eg_sum = 0i64;
    let mut eg_n = 0;
    for seed in 0..40 {
        let (me, opp) = pos(46, seed + 500);
        if (!(me | opp)).count_ones() != 14 || moves(me, opp) == 0 {
            continue;
        }
        tt.clear();
        let r = search_depth(&net, &tt, me, opp, 64);
        eg_nodes += r.nodes;
        eg_sum += i64::from(r.score);
        eg_n += 1;
        if eg_n >= 24 {
            break;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "endgame 14 empties ({} pos): {:.3} s, {} nodes ({:.0} nodes/pos, {:.0} k nps), checksum={}",
        eg_n,
        dt,
        eg_nodes,
        eg_nodes as f64 / eg_n.max(1) as f64,
        eg_nodes as f64 / dt / 1000.,
        eg_sum
    );
}
