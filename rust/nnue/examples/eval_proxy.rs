//! Fast exact-solved proxy benchmark for ranking quantized NNUE networks in
//! seconds before spending match cores.
//!
//! ```text
//! # Build a held-out exact-solved benchmark set from multiple network sources:
//! eval_proxy build --out proxy.bin --nets a.bin,b.bin [--count 100000]
//!                  [--empties 14..18] [--threads 16] [--seed 900000000]
//!
//! # Score any number of candidate networks with exact Rust quantized inference:
//! eval_proxy score --data proxy.bin net1.bin net2.bin ...
//! ```
//!
//! Records are 20 bytes little-endian: `me: u64, opp: u64, exact_diff: i8,
//! empties: u8, source: u8, pad: u8`.

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::search::WIN;
use reversi_nnue::search::search_depth;

struct Rng(u64);

impl Rng {
    fn from_seed(seed: u64, idx: u64) -> Self {
        let mut z = seed
            .wrapping_add(idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Rng(if z == 0 { 1 } else { z })
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn exact_diff_from_score(score: i32) -> i8 {
    if score == 0 {
        0
    } else if score > WIN {
        ((score - WIN) / 100) as i8
    } else if score < -WIN {
        ((score + WIN) / 100) as i8
    } else {
        score.signum() as i8
    }
}

fn cmd_build(args: &[String]) {
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let num = |name: &str, default: usize| -> usize {
        get(name).map(|v| v.parse().unwrap_or_else(|_| panic!("{name} {v}"))).unwrap_or(default)
    };
    let out = get("--out").expect("--out proxy.bin");
    let net_paths: Vec<String> =
        get("--nets").expect("--nets a.bin,b.bin").split(',').map(String::from).collect();
    let count = num("--count", 100_000);
    let threads = num("--threads", 16);
    let seed = num("--seed", 900_000_000) as u64;
    let (emp_lo, emp_hi) = get("--empties")
        .and_then(|v| v.split_once(".."))
        .map(|(a, b)| (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap()))
        .unwrap_or((14, 18));
    assert!(emp_lo <= emp_hi && emp_hi <= 60, "--empties {emp_lo}..{emp_hi}");
    let extra_boards: Vec<(u64, u64)> = match get("--extra-boards") {
        Some(path) => {
            let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_eq!(raw.len() % 16, 0, "extra-boards must be 16-byte (me, opp) pairs");
            raw.chunks_exact(16)
                .map(|c| {
                    (
                        u64::from_le_bytes(c[0..8].try_into().unwrap()),
                        u64::from_le_bytes(c[8..16].try_into().unwrap()),
                    )
                })
                .collect()
        }
        None => Vec::new(),
    };

    let nets: Vec<Nnue> = net_paths
        .iter()
        .map(|p| Nnue::load(&std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap())
        .collect();
    let file = Mutex::new(std::io::BufWriter::new(std::fs::File::create(out).expect("create out")));
    let written = AtomicUsize::new(0);
    let game_idx = AtomicUsize::new(0);
    let extra_idx = AtomicUsize::new(0);
    let started = Instant::now();

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (nets, extra_boards, file, written, game_idx, extra_idx) =
                (&nets, &extra_boards, &file, &written, &game_idx, &extra_idx);
            scope.spawn(move || {
                let tt = Tt::new(16);
                // First solve any externally supplied boards (e.g. held-out ZeroRev games).
                loop {
                    let i = extra_idx.fetch_add(1, Relaxed);
                    if i >= extra_boards.len() || written.load(Relaxed) >= count {
                        break;
                    }
                    let (pme, popp) = extra_boards[i];
                    let emp = (!(pme | popp)).count_ones();
                    if emp < emp_lo || emp > emp_hi || moves(pme, popp) == 0 {
                        continue;
                    }
                    tt.clear();
                    let r = search_depth(&nets[0], &tt, pme, popp, 64);
                    if !r.exact {
                        continue;
                    }
                    let diff = exact_diff_from_score(r.score);
                    let mut rec = [0u8; 20];
                    rec[0..8].copy_from_slice(&pme.to_le_bytes());
                    rec[8..16].copy_from_slice(&popp.to_le_bytes());
                    rec[16] = diff as u8;
                    rec[17] = emp as u8;
                    rec[18] = 255;
                    let cur = written.fetch_add(1, Relaxed) + 1;
                    if cur <= count {
                        file.lock().unwrap().write_all(&rec).unwrap();
                        if cur % 5000 == 0 {
                            let s = started.elapsed().as_secs_f64();
                            eprintln!("{cur}/{count} solved ({:.0} pos/s)", cur as f64 / s);
                        }
                    }
                }
                while written.load(Relaxed) < count {
                    let g = game_idx.fetch_add(1, Relaxed);
                    let mut rng = Rng::from_seed(seed, g as u64);
                    let src = g % nets.len();
                    let net = &nets[src];
                    // Play a diverse game with random opening (6..22 plies) and
                    // depth-4 midgame moves, then sample 1 position at target empties.
                    let (mut me, mut opp) =
                        ((1u64 << 28) | (1u64 << 35), (1u64 << 27) | (1u64 << 36));
                    let rand_plies = 6 + rng.below(17);
                    let target_emp = emp_lo + rng.below(u64::from(emp_hi - emp_lo + 1)) as u32;
                    let mut ply = 0u64;
                    let mut picked = None;
                    loop {
                        let legal = moves(me, opp);
                        if legal == 0 {
                            if moves(opp, me) == 0 {
                                break;
                            }
                            (me, opp) = (opp, me);
                            continue;
                        }
                        let emp = (!(me | opp)).count_ones();
                        if emp == target_emp {
                            picked = Some((me, opp, emp));
                            break;
                        }
                        if emp < emp_lo {
                            break;
                        }
                        let sq = if ply < rand_plies || rng.below(100) < 6 {
                            let mut p = legal;
                            for _ in 0..rng.below(u64::from(legal.count_ones())) {
                                p &= p - 1;
                            }
                            p.trailing_zeros()
                        } else {
                            search_depth(net, &tt, me, opp, 4).best.unwrap()
                        };
                        (me, opp) = play(me, opp, sq, flips(me, opp, sq));
                        ply += 1;
                    }
                    let Some((pme, popp, emp)) = picked else {
                        continue;
                    };
                    tt.clear();
                    let r = search_depth(net, &tt, pme, popp, 64);
                    if !r.exact {
                        continue;
                    }
                    let diff = exact_diff_from_score(r.score);
                    let mut rec = [0u8; 20];
                    rec[0..8].copy_from_slice(&pme.to_le_bytes());
                    rec[8..16].copy_from_slice(&popp.to_le_bytes());
                    rec[16] = diff as u8;
                    rec[17] = emp as u8;
                    rec[18] = src as u8;
                    let cur = written.fetch_add(1, Relaxed) + 1;
                    if cur <= count {
                        file.lock().unwrap().write_all(&rec).unwrap();
                        if cur % 5000 == 0 {
                            let s = started.elapsed().as_secs_f64();
                            eprintln!("{cur}/{count} solved ({:.0} pos/s)", cur as f64 / s);
                        }
                    }
                }
            });
        }
    });
    file.lock().unwrap().flush().unwrap();
    let s = started.elapsed().as_secs_f64();
    println!("wrote {count} exact-solved proxy positions to {out} in {s:.1}s");
}

fn cmd_score(args: &[String]) {
    let data_pos = args.iter().position(|a| a == "--data").expect("--data proxy.bin");
    let data_path = &args[data_pos + 1];
    let raw = std::fs::read(data_path).expect("read proxy data");
    assert_eq!(raw.len() % 20, 0);
    let n = raw.len() / 20;
    assert!(n > 0, "{data_path}: no positions");
    let mut positions = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(20) {
        let me = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let opp = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let diff = chunk[16] as i8;
        positions.push((me, opp, diff));
    }

    let mut nets = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--data" {
            i += 2;
        } else {
            nets.push(&args[i]);
            i += 1;
        }
    }

    println!(
        "Exact-solved proxy ({n} positions, {data_path}):\n{:<42} {:>7} {:>8} {:>8} {:>8} {:>7}",
        "network", "WLD%", "MSE", "corr_D", "RMSE_D", "ns/ev"
    );
    for path in nets {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let net = Nnue::load(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut stack = net.new_stack(2);
        let t0 = Instant::now();
        let mut preds = Vec::with_capacity(n);
        for &(me, opp, _) in &positions {
            net.refresh_ply(&mut stack, 0, me, opp);
            preds.push(net.eval_ply(&stack, 0));
        }
        let dt = t0.elapsed().as_secs_f64();

        let (mut decisive, mut correct) = (0usize, 0usize);
        let mut mse = 0.0f64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        for (&v, &(_, _, diff)) in preds.iter().zip(&positions) {
            let vf = f64::from(v);
            let df = f64::from(diff);
            let y = f64::from(diff.signum());
            if diff != 0 {
                decisive += 1;
                if (vf > 0. && diff > 0) || (vf < 0. && diff < 0) {
                    correct += 1;
                }
            }
            let e = vf.tanh() - y;
            mse += e * e;
            sum_x += vf;
            sum_y += df;
        }
        let nf = n as f64;
        let mx = sum_x / nf;
        let my = sum_y / nf;
        let (mut vx, mut vy, mut cov) = (0.0, 0.0, 0.0);
        for (&v, &(_, _, diff)) in preds.iter().zip(&positions) {
            let dx = f64::from(v) - mx;
            let dy = f64::from(diff) - my;
            vx += dx * dx;
            vy += dy * dy;
            cov += dx * dy;
        }
        let corr = cov / (vx * vy).sqrt().max(1e-12);
        let slope = cov / vx.max(1e-12);
        let intercept = my - slope * mx;
        let rmse_d = (preds
            .iter()
            .zip(&positions)
            .map(|(&v, &(_, _, diff))| {
                (f64::from(diff) - (slope * f64::from(v) + intercept)).powi(2)
            })
            .sum::<f64>()
            / nf)
            .sqrt();
        // Also time pure eval_ply without refresh on 200k calls.
        let mut stacks: Vec<_> = positions
            .iter()
            .cycle()
            .take(64)
            .map(|&(me, opp, _)| {
                let mut s = net.new_stack(2);
                net.refresh_ply(&mut s, 0, me, opp);
                s
            })
            .collect();
        let m = 200_000usize;
        let t1 = Instant::now();
        let mut sink = 0.0f32;
        for k in 0..m {
            sink += net.eval_ply(&stacks[k & 63], 0);
        }
        let ns_ev = t1.elapsed().as_secs_f64() / m as f64 * 1e9;
        let _ = (&mut stacks, sink, dt);

        let short = path.trim_start_matches("weights/");
        println!(
            "{:<42} {:>6.2}% {:>8.5} {:>8.5} {:>8.3} {:>6.0}",
            short,
            100.0 * correct as f64 / decisive.max(1) as f64,
            mse / nf,
            corr,
            rmse_d,
            ns_ev,
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("build") => cmd_build(&args[1..]),
        Some("score") => cmd_score(&args[1..]),
        _ => {
            eprintln!("usage: eval_proxy <build|score> ...");
            std::process::exit(2);
        }
    }
}
