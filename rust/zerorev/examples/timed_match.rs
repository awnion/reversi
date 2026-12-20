//! Matches at a fixed time per move between the alpha-beta NNUE engine and
//! the MCTS bots, natively (the browser's engines with `Instant` as clock).
//!
//! ```text
//! timed_match <a> <b> [--ms 100] [--threads 1] [--pairs 50] [--parallel 8]
//!             [--plies 8] [--seed 0]
//! ```
//!
//! A player is `ab` (NueRev weights, alpha-beta), `ab:<weights.bin>`, or
//! `mcts:<network>` (`champion`, `zerorev6x48`, `nuerev`, ...). Each pair is a
//! random opening of `--plies` moves played once with each player as black.
//! Pairs run `--parallel` at a time, each player searching on `--threads`.
//! The last line is a JSON summary.

use std::io::BufRead;
use std::io::BufReader;
use std::io::Write;
use std::process::Child;
use std::process::ChildStdin;
use std::process::ChildStdout;
use std::process::Command;
use std::process::Stdio;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use reversi_mcts::EvalFn;
use reversi_mcts::SharedSearch;
use reversi_mcts::batch::ENDGAME_SOLVE_EMPTIES;
use reversi_mcts::endgame::solve;
use reversi_mcts::random_opening;
use reversi_minimax::board::Board;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::search_position;
use reversi_zerorev::make_eval;

fn clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.
}

enum Engine {
    AlphaBeta(Nnue),
    Mcts(Box<dyn EvalFn + Sync>),
    /// External `engine_cli` process: `(binary_path, weights_path)`.
    Proc(String, String),
}

struct ProcHandle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl ProcHandle {
    fn spawn(bin: &str, weights: &str, tt_mb: usize) -> Self {
        let mut child = Command::new(bin)
            .arg(weights)
            .arg(tt_mb.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {bin} {weights}: {e}"));
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        ProcHandle { child, stdin, stdout }
    }

    fn go(&mut self, me: u64, opp: u64, ms: f64, threads: usize) -> (u32, u64, u64) {
        writeln!(self.stdin, "go {me:x} {opp:x} {ms} {threads}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        let mut it = line.split_whitespace();
        let sq: i32 = it.next().expect("sq").parse().unwrap();
        let depth: u64 = it.next().expect("depth").parse().unwrap();
        let nodes: u64 = it.next().expect("nodes").parse().unwrap();
        (sq as u32, depth, nodes)
    }
}

impl Drop for ProcHandle {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

struct Player {
    name: String,
    engine: Engine,
}

/// Per player, over the moves it searched.
#[derive(Default, Clone, Copy)]
struct Stats {
    moves: u64,
    ms: f64,
    depth: u64,
    nodes: u64,
}

impl Stats {
    fn add(&mut self, o: Stats) {
        self.moves += o.moves;
        self.ms += o.ms;
        self.depth += o.depth;
        self.nodes += o.nodes;
    }
}

impl Player {
    fn parse(spec: &str) -> Player {
        let engine = if spec == "ab" {
            Engine::AlphaBeta(
                Nnue::load(include_bytes!("../../../weights/nuerev/champion.bin")).unwrap(),
            )
        } else if let Some(path) = spec.strip_prefix("ab:") {
            let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
            Engine::AlphaBeta(Nnue::load(&bytes).unwrap())
        } else if let Some(net) = spec.strip_prefix("mcts:") {
            Engine::Mcts(make_eval(net))
        } else if let Some(rest) = spec.strip_prefix("proc:") {
            let (bin, weights) = rest.split_once(',').expect("proc:<binary>,<weights.bin>");
            Engine::Proc(bin.to_string(), weights.to_string())
        } else {
            panic!(
                "unknown player {spec}: ab, ab:<weights.bin>, mcts:<network> or proc:<bin>,<weights>"
            );
        };
        Player { name: spec.to_string(), engine }
    }

    fn spawn_proc(&self, tt_mb: usize) -> Option<ProcHandle> {
        match &self.engine {
            Engine::Proc(bin, weights) => Some(ProcHandle::spawn(bin, weights, tt_mb)),
            _ => None,
        }
    }

    /// A move for the side to move and what finding it cost.
    fn choose(
        &self,
        tt: &Tt,
        proc_h: &mut Option<ProcHandle>,
        board: Board,
        black: bool,
        ms: f64,
        threads: usize,
    ) -> (u64, Stats) {
        let legal = board.legal_moves(black);
        if legal.count_ones() == 1 {
            return (legal, Stats::default());
        }
        let start = clock();
        let (m, depth, nodes) = match &self.engine {
            Engine::AlphaBeta(net) => {
                let (me, opp) =
                    if black { (board.black, board.white) } else { (board.white, board.black) };
                let r = search_position(net, tt, me, opp, ms, threads, clock);
                (1u64 << r.best.expect("a legal move"), r.depth as u64, r.nodes)
            }
            Engine::Mcts(eval) => mcts(eval.as_ref(), board, black, ms, threads),
            Engine::Proc(..) => {
                let (me, opp) =
                    if black { (board.black, board.white) } else { (board.white, board.black) };
                let (sq, d, n) = proc_h.as_mut().unwrap().go(me, opp, ms, threads);
                (1u64 << sq, d, n)
            }
        };
        (m, Stats { moves: 1, ms: clock() - start, depth, nodes })
    }
}

/// The browser's ZeroRev move: exact below the solver threshold, else a
/// shared-tree search until the time is up or the move is settled.
fn mcts(
    eval: &(dyn EvalFn + Sync),
    board: Board,
    black: bool,
    ms: f64,
    threads: usize,
) -> (u64, u64, u64) {
    if (!(board.black | board.white)).count_ones() <= ENDGAME_SOLVE_EMPTIES
        && let (Some(best), _) = solve(board, black)
    {
        return (best, 0, 0);
    }
    let search = SharedSearch::new(board, black);
    let start = clock();
    let deadline = start + ms;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    for _ in 0..4 {
                        search.simulate(eval);
                    }
                    let now = clock();
                    if now >= deadline || search.settled(now - start, deadline - now) {
                        break;
                    }
                }
            });
        }
    });
    let tree = search.into_inner();
    (tree.best_move().expect("a legal move"), 0, u64::from(tree.visits()))
}

/// Discs of `players[0]` minus `players[1]`, `players[0]` playing black.
fn game(
    players: [&Player; 2],
    tts: [&Tt; 2],
    procs: [&mut Option<ProcHandle>; 2],
    (mut board, mut black): (Board, bool),
    ms: [f64; 2],
    threads: usize,
    stats: &mut [Stats; 2],
) -> i32 {
    let mut passes = 0;
    while passes < 2 {
        if board.legal_moves(black) == 0 {
            passes += 1;
            black = !black;
            continue;
        }
        passes = 0;
        let i = usize::from(!black);
        let (m, s) = players[i].choose(tts[i], procs[i], board, black, ms[i], threads);
        stats[i].add(s);
        board = board.apply_move(black, m);
        black = !black;
    }
    board.black.count_ones() as i32 - board.white.count_ones() as i32
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str, default: f64| -> f64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(|v| v.parse().unwrap_or_else(|_| panic!("{name} {v}")))
            .unwrap_or(default)
    };
    let ms = opt("--ms", 100.);
    let ms_a = opt("--ms-a", ms);
    let ms_b = opt("--ms-b", ms);
    let threads = opt("--threads", 1.) as usize;
    let default_tt_mb = if threads > 1 { 64. } else { 16. };
    let tt_mb = opt("--tt-mb", default_tt_mb) as usize;
    let tt_mb_a = opt("--tt-mb-a", tt_mb as f64) as usize;
    let tt_mb_b = opt("--tt-mb-b", tt_mb as f64) as usize;
    let pairs = opt("--pairs", 50.) as usize;
    let parallel = opt("--parallel", 8.) as usize;
    let plies = opt("--plies", 8.) as u32;
    let seed = opt("--seed", 0.) as u64;
    assert!(
        ms_a.is_finite() && ms_a > 0. && ms_b.is_finite() && ms_b > 0.,
        "--ms, --ms-a, --ms-b: more than 0"
    );
    assert!(
        threads > 0 && pairs > 0 && parallel > 0 && tt_mb_a > 0 && tt_mb_b > 0,
        "--threads, --pairs, --parallel, --tt-mb[-a|-b]: at least 1"
    );
    let names: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let names: Vec<&String> = names.into_iter().filter(|a| a.parse::<f64>().is_err()).collect();
    let [a, b] = names[..] else {
        eprintln!(
            "usage: timed_match <a> <b> [--ms 100] [--ms-a MS] [--ms-b MS] [--tt-mb MB] [--tt-mb-a MB] [--tt-mb-b MB] [--threads 1] [--pairs 50] ..."
        );
        std::process::exit(2);
    };
    let players = [Player::parse(a), Player::parse(b)];
    let t_wall = Instant::now();

    let next = AtomicUsize::new(0);
    // Points of `a` per pair (0..=2), and both players' stats.
    let results: Vec<(Vec<f64>, [Stats; 2])> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..parallel.max(1))
            .map(|_| {
                scope.spawn(|| {
                    let tts = [Tt::new(tt_mb_a), Tt::new(tt_mb_b)];
                    let mut p0 = players[0].spawn_proc(tt_mb_a);
                    let mut p1 = players[1].spawn_proc(tt_mb_b);
                    let mut points = Vec::new();
                    let mut stats = [Stats::default(); 2];
                    loop {
                        let p = next.fetch_add(1, Relaxed);
                        if p >= pairs {
                            break;
                        }
                        let opening = random_opening(plies, seed + p as u64);
                        let (pa, pb) = (&players[0], &players[1]);
                        let mut s = [Stats::default(); 2];
                        let d1 = game(
                            [pa, pb],
                            [&tts[0], &tts[1]],
                            [&mut p0, &mut p1],
                            opening,
                            [ms_a, ms_b],
                            threads,
                            &mut s,
                        );
                        let mut t = [Stats::default(); 2];
                        let d2 = game(
                            [pb, pa],
                            [&tts[1], &tts[0]],
                            [&mut p1, &mut p0],
                            opening,
                            [ms_b, ms_a],
                            threads,
                            &mut t,
                        );
                        let score = |d: i32| f64::from(d.signum() + 1) / 2.;
                        points.push(score(d1) + score(-d2));
                        stats[0].add(s[0]);
                        stats[1].add(s[1]);
                        stats[0].add(t[1]);
                        stats[1].add(t[0]);
                        eprintln!("pair {p}: {} {}", d1, -d2);
                    }
                    (points, stats)
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let wall_s = t_wall.elapsed().as_secs_f64();

    let points: Vec<f64> = results.iter().flat_map(|r| r.0.iter().copied()).collect();
    let mut stats = [Stats::default(); 2];
    for r in &results {
        stats[0].add(r.1[0]);
        stats[1].add(r.1[1]);
    }
    let n = points.len() as f64;
    let mean = points.iter().sum::<f64>() / n / 2.;
    let var = points.iter().map(|p| (p / 2. - mean).powi(2)).sum::<f64>() / (n - 1.).max(1.);
    let se = (var / n).sqrt();
    let elo = |m: f64| -400. * (1. / m.clamp(1e-3, 1. - 1e-3) - 1.).log10();
    let per = |s: &Stats| {
        let m = s.moves.max(1) as f64;
        (s.ms / m, s.depth as f64 / m, s.nodes as f64 / m, s.nodes as f64 / s.ms.max(1e-9) * 1000.)
    };
    for (p, s) in players.iter().zip(&stats) {
        let (t, d, nodes, nps) = per(s);
        println!(
            "{:<20} {:>6.1} ms/move  depth {:>5.2}  {:>9.0} nodes/move  {:>9.0} nodes/s",
            p.name, t, d, nodes, nps
        );
    }
    println!(
        "{} vs {}: {:.1}/{} = {:.1} %  Elo {:+.0} [{:+.0}, {:+.0}]  (wall {wall_s:.1}s)",
        a,
        b,
        mean * 2. * n,
        2. * n,
        100. * mean,
        elo(mean),
        elo(mean - 1.96 * se),
        elo(mean + 1.96 * se)
    );
    let (ta, da, na, npsa) = per(&stats[0]);
    let (tb, db, nb, npsb) = per(&stats[1]);
    let ms_field = if (ms_a - ms_b).abs() > 1e-6 {
        format!("\"ms_a\":{ms_a},\"ms_b\":{ms_b}")
    } else {
        format!("\"ms\":{ms_a}")
    };
    let tt_field = if tt_mb_a != tt_mb_b {
        format!("\"tt_mb_a\":{tt_mb_a},\"tt_mb_b\":{tt_mb_b}")
    } else {
        format!("\"tt_mb\":{tt_mb_a}")
    };
    println!(
        "{{\"a\":\"{a}\",\"b\":\"{b}\",{ms_field},{tt_field},\"threads\":{threads},\"games\":{},\"score\":{:.4},\"elo\":{:.1},\"elo_lo\":{:.1},\"elo_hi\":{:.1},\"a_ms\":{ta:.1},\"a_depth\":{da:.2},\"a_nodes\":{na:.0},\"a_nps\":{npsa:.0},\"b_ms\":{tb:.1},\"b_depth\":{db:.2},\"b_nodes\":{nb:.0},\"b_nps\":{npsb:.0},\"wall_s\":{wall_s:.1}}}",
        2. * n,
        mean,
        elo(mean),
        elo(mean - 1.96 * se),
        elo(mean + 1.96 * se)
    );
}
