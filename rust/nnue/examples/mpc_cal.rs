//! Empirical calibration for Multi-ProbCut (MPC): measures linear regression
//! `y = a * x + b` and residual std `sigma` between shallow search depth `d1`
//! and deeper search depth `d2` (same parity: `d2 - d1` even) on midgame
//! positions.
//!
//! Run: `cargo run --release -p reversi_nnue --example mpc_cal`

use reversi_mcts::random_opening;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::moves;
use reversi_nnue::search::WIN;
use reversi_nnue::search::search_depth;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "weights/nnue/champion.bin".to_string());
    let net = Nnue::load(&std::fs::read(&path).unwrap()).unwrap();
    let tt = Tt::new(32);

    // Collect 200 diverse midgame positions (plies 6..40).
    let mut positions = Vec::new();
    for seed in 0..400u64 {
        let (board, black) = random_opening(6 + (seed % 34) as u32, seed + 12345);
        let (me, opp) = if black { (board.black, board.white) } else { (board.white, board.black) };
        let empties = (!(me | opp)).count_ones();
        if empties >= 16 && moves(me, opp) != 0 {
            positions.push((me, opp));
            if positions.len() >= 180 {
                break;
            }
        }
    }

    // Evaluate each position at depths 0, 1, 2, 3, 4, 5, 6, 7, 8.
    let max_d = 8usize;
    let mut scores = vec![vec![0i32; max_d + 1]; positions.len()];
    for (i, &(me, opp)) in positions.iter().enumerate() {
        tt.clear();
        // Depth 0: static eval
        let mut stack = net.new_stack(2);
        net.refresh_ply(&mut stack, 0, me, opp);
        scores[i][0] =
            ((net.eval_ply(&stack, 0) * 1000.).round() as i32).clamp(-(WIN - 1), WIN - 1);
        for d in 1..=max_d {
            let r = search_depth(&net, &tt, me, opp, d as i32);
            scores[i][d] = r.score;
        }
    }

    println!("MPC calibration on {} positions ({}):", positions.len(), path);
    println!("{:<8} {:>6} {:>8} {:>8} {:>8} {:>8}", "pair", "n", "a", "b", "sigma", "corr");
    for &(d1, d2) in &[
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 4),
        (2, 6),
        (3, 5),
        (3, 7),
        (4, 6),
        (4, 8),
        (2, 8),
        (5, 7),
        (6, 8),
    ] {
        let pairs: Vec<(f64, f64)> = scores
            .iter()
            .filter(|s| s[d1].abs() < WIN && s[d2].abs() < WIN)
            .map(|s| (f64::from(s[d1]), f64::from(s[d2])))
            .collect();
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|p| p.0).sum::<f64>() / n;
        let my = pairs.iter().map(|p| p.1).sum::<f64>() / n;
        let vx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
        let vy = pairs.iter().map(|p| (p.1 - my).powi(2)).sum::<f64>();
        let cov = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
        let a = cov / vx.max(1e-9);
        let b = my - a * mx;
        let sigma = (pairs.iter().map(|p| (p.1 - (a * p.0 + b)).powi(2)).sum::<f64>() / n).sqrt();
        let corr = cov / (vx * vy).sqrt().max(1e-9);
        println!("({d1},{d2})    {:>6.0} {:>8.3} {:>8.1} {:>8.1} {:>8.4}", n, a, b, sigma, corr);
    }
}
