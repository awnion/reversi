//! Verify incremental vs refresh parity, Python reference parity, and
//! micro-benchmarks for a `PNN1` Pattern-NNUE weight file.
//!
//! Run: `cargo run --release -p reversi_nnue --example pnnue_check <weights.bin>`

use std::time::Instant;

use reversi_mcts::random_opening;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::search::search_depth;

fn main() {
    let path = std::env::args().nth(1).expect("pnnue_check <weights.bin>");
    let bytes = std::fs::read(&path).unwrap();
    let net = Nnue::load(&bytes).unwrap();
    println!("loaded {} ({} KB)", path, bytes.len() / 1024);

    // 1. Reference values for Python parity comparison.
    let cases = [
        ((1u64 << 28) | (1u64 << 35), (1u64 << 27) | (1u64 << 36)),
        (0x0000_183C_1800_0000u64, 0x0000_0402_2418_0000u64),
        (0x8100_183C_1800_0081u64, 0x423C_2442_243C_4200u64),
    ];
    let mut stack = net.new_stack(4);
    for (me, opp) in cases {
        net.refresh_ply(&mut stack, 0, me, opp);
        let v = net.eval_ply(&stack, 0);
        println!("{me:#018x} {opp:#018x} rust={v:+.5}");
    }

    // 2. Incremental play/pass vs refresh parity across 30 full random games.
    let mut max_diff = 0.0f32;
    for seed in 0..30u64 {
        let (mut me, mut opp) = ((1u64 << 28) | (1u64 << 35), (1u64 << 27) | (1u64 << 36));
        net.refresh_ply(&mut stack, 0, me, opp);
        let mut rng = seed.wrapping_mul(6364136223846793005) | 1;
        let mut ply = 0usize;
        let mut st = net.new_stack(130);
        net.refresh_ply(&mut st, 0, me, opp);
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
            net.refresh_ply(&mut stack, 0, me, opp);
            let v_ref = net.eval_ply(&stack, 0);
            let diff = (v_inc - v_ref).abs();
            max_diff = max_diff.max(diff);
            assert!(diff < 1e-5, "seed {seed} ply {ply}: inc={v_inc} vs ref={v_ref}");
        }
    }
    println!("incremental vs refresh (30 full games): PASS (max_diff={max_diff:.2e})");

    // 3. Micro-timings: eval_ply and play_ply.
    let positions: Vec<(u64, u64)> = (0..64)
        .map(|s| {
            let (b, blk) = random_opening(12 + (s % 36) as u32, s);
            if blk { (b.black, b.white) } else { (b.white, b.black) }
        })
        .collect();
    let mut stacks: Vec<_> = positions
        .iter()
        .map(|&(me, opp)| {
            let mut s = net.new_stack(2);
            net.refresh_ply(&mut s, 0, me, opp);
            s
        })
        .collect();
    let sample_moves: Vec<(u32, u64)> = positions
        .iter()
        .map(|&(me, opp)| {
            let m = moves(me, opp);
            let sq = if m != 0 { m.trailing_zeros() } else { 0 };
            (sq, flips(me, opp, sq))
        })
        .collect();

    let n = 500_000usize;
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for i in 0..n {
        sink += net.eval_ply(&stacks[i & 63], 0);
    }
    let dt_eval = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    for i in 0..n {
        let (sq, f) = sample_moves[i & 63];
        net.play_ply(&mut stacks[i & 63], 0, sq, f);
        sink += net.eval_ply(&stacks[i & 63], 1);
    }
    let dt_both = t0.elapsed().as_secs_f64();

    println!(
        "micro: eval {:.0} ns ({:.2} M/s) | play+eval {:.0} ns ({:.2} M/s) | sink={:.1}",
        dt_eval / n as f64 * 1e9,
        n as f64 / dt_eval / 1e6,
        dt_both / n as f64 * 1e9,
        n as f64 / dt_both / 1e6,
        sink,
    );

    // 4. Depth 8 search speed (24 positions).
    let tt = Tt::new(32);
    let t0 = Instant::now();
    let mut nodes = 0u64;
    for seed in 0..24u64 {
        let (b, blk) = random_opening(10 + (seed % 26) as u32, seed + 100);
        let (me, opp) = if blk { (b.black, b.white) } else { (b.white, b.black) };
        tt.clear();
        nodes += search_depth(&net, &tt, me, opp, 8).nodes;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "depth 8 (24 pos): {:.3} s, {} nodes ({:.0} nodes/pos, {:.0} k nps)",
        dt,
        nodes,
        nodes as f64 / 24.,
        nodes as f64 / dt / 1000.,
    );
}
