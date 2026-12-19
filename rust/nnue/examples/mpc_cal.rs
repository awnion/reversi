//! Unbiased empirical calibration for Multi-ProbCut (MPC) and selective
//! endgame WLD: measures linear regression `y = a * x + b` and residual std
//! `sigma` between shallow search depth `d1` and deeper search depth `d2`
//! with **MPC disabled and isolated TTs**, split by game-phase bins, plus
//! exact endgame WLD accuracy vs shallow search score.
//!
//! Run: `cargo run --release -p reversi_nnue --example mpc_cal -- [weights.bin] [n_pos] [threads]`

use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;

use reversi_mcts::random_opening;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::search::WIN;
use reversi_nnue::search::search_depth;
use reversi_nnue::search::search_depth_raw;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().cloned().unwrap_or_else(|| "weights/nnue/champion.bin".to_string());
    let n_pos: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);

    let net = Nnue::load(&std::fs::read(&path).unwrap()).unwrap();

    // Collect realistic midgame positions by playing a few depth-4 moves after
    // a random opening so all four phase bins (10..52 discs) are covered evenly.
    let mut positions: Vec<(u64, u64, u32)> = Vec::with_capacity(n_pos);
    let tt_gen = Tt::new(8);
    for seed in 0..(n_pos as u64 * 6) {
        let plies = 4 + (seed % 43) as u32;
        let (board, black) = random_opening(plies, seed + 54321);
        let (mut me, mut opp) =
            if black { (board.black, board.white) } else { (board.white, board.black) };
        // Advance 2 realistic moves so the position is not a random opening blunder.
        for _ in 0..2 {
            let mv = moves(me, opp);
            if mv == 0 || (!(me | opp)).count_ones() <= 12 {
                break;
            }
            let r = search_depth(&net, &tt_gen, me, opp, 4);
            if let Some(sq) = r.best {
                (me, opp) = play(me, opp, sq, flips(me, opp, sq));
            }
        }
        let empties = (!(me | opp)).count_ones();
        if (12..=54).contains(&empties) && moves(me, opp) != 0 {
            let discs = 64 - empties;
            positions.push((me, opp, discs));
            if positions.len() >= n_pos {
                break;
            }
        }
    }

    let max_d = 8usize;
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<(u32, [i32; 9])>> = Mutex::new(Vec::with_capacity(positions.len()));
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (net, positions, next, rows) = (&net, &positions, &next, &rows);
            scope.spawn(move || {
                let tt = Tt::new(16);
                let mut stack = net.new_stack(2);
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= positions.len() {
                        break;
                    }
                    let (me, opp, discs) = positions[i];
                    let mut sc = [0i32; 9];
                    net.refresh_ply(&mut stack, 0, me, opp);
                    sc[0] = ((net.eval_ply(&stack, 0) * 1000.).round() as i32)
                        .clamp(-(WIN - 1), WIN - 1);
                    for (d, slot) in sc.iter_mut().enumerate().skip(1).take(max_d) {
                        // Isolated TT per depth + MPC OFF for unbiased fit.
                        tt.clear();
                        *slot = search_depth_raw(net, &tt, me, opp, d as i32).score;
                    }
                    local.push((discs, sc));
                }
                rows.lock().unwrap().extend(local);
            });
        }
    });
    let rows = rows.into_inner().unwrap();

    println!(
        "Unbiased MPC calibration (MPC OFF, isolated TTs) on {} positions ({}):",
        rows.len(),
        path
    );
    let pairs = [
        (0, 4),
        (1, 3),
        (2, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (4, 8),
        (2, 8),
        (3, 5),
        (4, 6),
        (5, 7),
        (6, 8),
    ];
    let print_table = |label: &str, subset: &[(u32, [i32; 9])]| {
        println!("\n--- {label} (n={}) ---", subset.len());
        println!("{:<8} {:>6} {:>8} {:>8} {:>8} {:>8}", "pair", "n", "a", "b", "sigma", "corr");
        for &(d1, d2) in &pairs {
            let data: Vec<(f64, f64)> = subset
                .iter()
                .filter(|(_, s)| s[d1].abs() < WIN && s[d2].abs() < WIN)
                .map(|(_, s)| (f64::from(s[d1]), f64::from(s[d2])))
                .collect();
            if data.len() < 10 {
                continue;
            }
            let n = data.len() as f64;
            let mx = data.iter().map(|p| p.0).sum::<f64>() / n;
            let my = data.iter().map(|p| p.1).sum::<f64>() / n;
            let vx = data.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
            let vy = data.iter().map(|p| (p.1 - my).powi(2)).sum::<f64>();
            let cov = data.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
            let a = cov / vx.max(1e-9);
            let b = my - a * mx;
            let sigma =
                (data.iter().map(|p| (p.1 - (a * p.0 + b)).powi(2)).sum::<f64>() / n).sqrt();
            let corr = cov / (vx * vy).sqrt().max(1e-9);
            println!(
                "({d1},{d2})    {:>6.0} {:>8.3} {:>8.1} {:>8.1} {:>8.4}",
                n, a, b, sigma, corr
            );
        }
    };

    // Print eval scale diagnostics (static eval std, quantiles, extreme share).
    let mut abs_ev: Vec<i32> = rows.iter().map(|(_, s)| s[0].abs()).collect();
    abs_ev.sort_unstable();
    let ev_mean = rows.iter().map(|(_, s)| f64::from(s[0])).sum::<f64>() / rows.len().max(1) as f64;
    let ev_std = (rows.iter().map(|(_, s)| (f64::from(s[0]) - ev_mean).powi(2)).sum::<f64>()
        / rows.len().max(1) as f64)
        .sqrt();
    let p90 = abs_ev.get(abs_ev.len() * 90 / 100).copied().unwrap_or(0);
    let p99 = abs_ev.get(abs_ev.len() * 99 / 100).copied().unwrap_or(0);
    let ge8800 = abs_ev.iter().filter(|&&v| v >= WIN - 1200).count();
    println!(
        "Static eval scale: std={ev_std:.1}, |s| p90={p90}, p99={p99}, max={}, |s|>=8800: {ge8800}/{}",
        abs_ev.last().copied().unwrap_or(0),
        abs_ev.len()
    );

    print_table("ALL", &rows);
    for (label, lo, hi) in [
        ("phase 0 (discs 10..23)", 10u32, 23u32),
        ("phase 1 (discs 24..35)", 24, 35),
        ("phase 2 (discs 36..45)", 36, 45),
        ("phase 3 (discs 46..52)", 46, 52),
    ] {
        let sub: Vec<_> = rows.iter().copied().filter(|(d, _)| *d >= lo && *d <= hi).collect();
        print_table(label, &sub);
    }

    // Endgame WLD calibration: shallow d1 in {2, 4} vs exact WLD at 10..15 empties.
    let mut eg_pos = Vec::new();
    for seed in 0..6000u64 {
        let plies = 44 + (seed % 6) as u32;
        let (b, blk) = random_opening(plies, seed + 99999);
        let (mut me, mut opp) = if blk { (b.black, b.white) } else { (b.white, b.black) };
        if moves(me, opp) != 0 {
            let r = search_depth(&net, &tt_gen, me, opp, 4);
            if let Some(sq) = r.best {
                (me, opp) = play(me, opp, sq, flips(me, opp, sq));
            }
        }
        let emp = (!(me | opp)).count_ones();
        if (10..=15).contains(&emp) && moves(me, opp) != 0 {
            eg_pos.push((me, opp, emp));
            if eg_pos.len() >= 600 {
                break;
            }
        }
    }
    let next_eg = AtomicUsize::new(0);
    let eg_rows: Mutex<Vec<(u32, i32, i32, i32)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (net, eg_pos, next_eg, eg_rows) = (&net, &eg_pos, &next_eg, &eg_rows);
            scope.spawn(move || {
                let tt = Tt::new(16);
                let mut local = Vec::new();
                loop {
                    let i = next_eg.fetch_add(1, Relaxed);
                    if i >= eg_pos.len() {
                        break;
                    }
                    let (me, opp, emp) = eg_pos[i];
                    tt.clear();
                    let s2 = search_depth_raw(net, &tt, me, opp, 2).score;
                    tt.clear();
                    let s4 = search_depth_raw(net, &tt, me, opp, 4).score;
                    tt.clear();
                    let ex = search_depth(net, &tt, me, opp, 64).score;
                    local.push((emp, s2, s4, ex.signum()));
                }
                eg_rows.lock().unwrap().extend(local);
            });
        }
    });
    let eg_rows = eg_rows.into_inner().unwrap();
    println!("\n=== Endgame WLD calibration (empties 10..15, n={}) ===", eg_rows.len());
    for (name, idx) in [("d=2", 0), ("d=4", 1)] {
        println!("{name}: threshold -> precision (coverage)");
        for &thr in &[400, 600, 800, 1000, 1200, 1500, 1800, 2200, 2600, 3000] {
            let mut hits = 0usize;
            let mut ok = 0usize;
            for &(_, s2, s4, wld) in &eg_rows {
                let s = if idx == 0 { s2 } else { s4 };
                if s.abs() >= thr {
                    hits += 1;
                    if (s > 0 && wld > 0) || (s < 0 && wld < 0) {
                        ok += 1;
                    }
                }
            }
            if hits > 0 {
                println!(
                    "  |s| >= {:>4}: {:>5.2}% correct ({ok}/{hits}, {:.1}% coverage)",
                    thr,
                    100.0 * ok as f64 / hits as f64,
                    100.0 * hits as f64 / eg_rows.len() as f64,
                );
            }
        }
    }
}
