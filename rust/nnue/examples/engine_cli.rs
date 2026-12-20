//! Minimal line-oriented stdio wrapper around `reversi_nnue` for head-to-head
//! engine-vs-engine matches across different builds/commits.
//!
//! Protocol (one command per line on stdin):
//! - `clear` -> clears the transposition table, replies `ok`
//! - `go <me_hex> <opp_hex> <ms> <threads>` -> searches and replies
//!   `<sq> <depth> <nodes>` (or `-1 0 0` if no legal move)
//! - `quit` -> exits

use std::io::BufRead;
use std::io::Write;
use std::sync::OnceLock;
use std::time::Instant;

use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::search_position;

fn clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let weights_path = args.first().expect("usage: engine_cli <weights.bin> [tt_mb]");
    let tt_mb: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let net =
        Nnue::load(&std::fs::read(weights_path).expect("read weights")).expect("load weights");
    let tt = Tt::new(tt_mb);

    let stdin = std::io::stdin();
    let mut stdout = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["clear"] => {
                tt.clear();
                writeln!(stdout, "ok").unwrap();
                stdout.flush().unwrap();
            }
            ["go", me_s, opp_s, ms_s, thr_s] => {
                let me = u64::from_str_radix(me_s, 16).unwrap();
                let opp = u64::from_str_radix(opp_s, 16).unwrap();
                let ms: f64 = ms_s.parse().unwrap();
                let threads: usize = thr_s.parse().unwrap();
                let r = search_position(&net, &tt, me, opp, ms, threads, clock);
                let sq = r.best.map_or(-1i32, |s| s as i32);
                writeln!(stdout, "{sq} {} {}", r.depth, r.nodes).unwrap();
                stdout.flush().unwrap();
            }
            ["quit"] => break,
            _ => {}
        }
    }
}
