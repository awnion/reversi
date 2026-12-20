//! Own-engine skill measurement & deep-label distillation tool.
//!
//! Subcommands:
//! 1. `gen-exact <weights.bin> --out <ref.jsonl> --empties 22,24 --per-empty 50 --seed 12345 --threads 20`
//!    Generates real-game positions and solves every legal move exactly with
//!    `solve_exact_diff` (MTD-bi).
//! 2. `gen-deep <weights.bin> --out <ref.jsonl> --per-phase 100 --ref-nodes 4000000 --seed 54321 --threads 20`
//!    Generates opening/midgame positions across 4 phases (up to 50 empties)
//!    and evaluates every legal move with a deep fixed-node (or `--ref-depth`)
//!    search of our own engine.
//! 3. `eval <weights.bin> --ref <ref.jsonl> --out <eval.jsonl> --ms 2000 --threads 1 --parallel 20`
//!    Evaluates our engine (or `--proc <engine_cli>`) on any reference JSONL
//!    and writes game-agnostic JSONL for `tools/skill_report.py`.
//! 4. `relabel <weights.bin> --in <in.bin> --out <out.bin> --count 1000 --nodes 5000000 --threads 40 --seed 0`
//!    Samples positions from an existing 20-byte selfplay `.bin` shard (keeping
//!    exact-solved endgame positions intact and re-searching non-exact positions
//!    with a fixed node budget), writing the relabelled 20-byte `.bin` (value +
//!    best move) and reporting throughput (positions/s).

use std::collections::HashSet;
use std::fs::File;
use std::io::BufRead;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::process::Child;
use std::process::ChildStdin;
use std::process::ChildStdout;
use std::process::Command;
use std::process::Stdio;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use reversi_mcts::random_opening;
use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::hash;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::search::WIN;
use reversi_nnue::search::search_depth;
use reversi_nnue::search::search_nodes;
use reversi_nnue::search::search_nodes_with_checkpoint;
use reversi_nnue::search::search_position;
use reversi_nnue::search::solve_exact_diff;

fn clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.
}

/// Convert an engine score into a smooth, monotonic estimated disc value in
/// `[-24, +24]` via `24.0 * tanh(score / 1000.0)`. Proven exact/WLD wins
/// (`|score| >= WIN`) saturate cleanly to `±24.0` so partial WLD bounds
/// (`±10100`) never rank below unsolved heuristic scores.
fn score_to_est_discs(score: i32) -> f64 {
    if score >= WIN {
        24.0
    } else if score <= -WIN {
        -24.0
    } else {
        24.0 * (f64::from(score) / 1000.0).tanh()
    }
}

/// Approximate WLD class from estimated discs (`±2.0` disc draw band for
/// non-exact midgame scores; exact sign for exact scores).
fn est_wld(val: f64, exact: bool) -> i32 {
    if exact {
        if val > 0.5 {
            1
        } else if val < -0.5 {
            -1
        } else {
            0
        }
    } else if val > 2.0 {
        1
    } else if val < -2.0 {
        -1
    } else {
        0
    }
}

struct RefMove {
    mv: u32,
    val: f64,
    wld: i32,
}

struct RefPos {
    id: usize,
    phase: String,
    phase_order: i32,
    exact: bool,
    unit: String,
    me: u64,
    opp: u64,
    moves: Vec<RefMove>,
}

fn write_ref_line<W: Write>(w: &mut W, r: &RefPos) {
    write!(
        w,
        "{{\"id\":{},\"phase\":\"{}\",\"phase_order\":{},\"exact\":{},\"unit\":\"{}\",\"me\":\"{:016x}\",\"opp\":\"{:016x}\",\"moves\":[",
        r.id, r.phase, r.phase_order, r.exact, r.unit, r.me, r.opp
    )
    .unwrap();
    for (i, m) in r.moves.iter().enumerate() {
        if i > 0 {
            write!(w, ",").unwrap();
        }
        write!(w, "{{\"mv\":{},\"val\":{:.4},\"wld\":{}}}", m.mv, m.val, m.wld).unwrap();
    }
    writeln!(w, "]}}").unwrap();
}

/// Minimal parser for JSONL lines emitted by `write_ref_line`.
fn parse_ref_line(line: &str) -> RefPos {
    let get_str = |key: &str| -> String {
        let pat = format!("\"{key}\":\"");
        let start = line.find(&pat).unwrap_or_else(|| panic!("missing {key}")) + pat.len();
        let end = line[start..].find('"').unwrap() + start;
        line[start..end].to_string()
    };
    let get_raw = |key: &str| -> &str {
        let pat = format!("\"{key}\":");
        let start = line.find(&pat).unwrap_or_else(|| panic!("missing {key}")) + pat.len();
        let rest = &line[start..];
        let end = rest.find([',', '}']).unwrap_or(rest.len());
        rest[..end].trim()
    };
    let id: usize = get_raw("id").parse().unwrap();
    let phase = get_str("phase");
    let phase_order: i32 = get_raw("phase_order").parse().unwrap();
    let exact = get_raw("exact") == "true";
    let unit = get_str("unit");
    let me = u64::from_str_radix(&get_str("me"), 16).unwrap();
    let opp = u64::from_str_radix(&get_str("opp"), 16).unwrap();
    let m_start = line.find("\"moves\":[").unwrap() + "\"moves\":[".len();
    let m_end = line[m_start..].find(']').unwrap() + m_start;
    let mut mvs = Vec::new();
    for chunk in line[m_start..m_end].split("},{") {
        let c = chunk.trim_matches(|ch| ch == '{' || ch == '}');
        if c.is_empty() {
            continue;
        }
        let mut mv = 0u32;
        let mut val = 0.0f64;
        let mut wld = 0i32;
        for kv in c.split(',') {
            let (k, v) = kv.split_once(':').unwrap();
            match k.trim_matches('"') {
                "mv" => mv = v.parse().unwrap(),
                "val" => val = v.parse().unwrap(),
                "wld" => wld = v.parse().unwrap(),
                _ => {}
            }
        }
        mvs.push(RefMove { mv, val, wld });
    }
    RefPos { id, phase, phase_order, exact, unit, me, opp, moves: mvs }
}

/// Generate deduplicated real-game positions by playing depth-6 games from
/// random openings (4..10 plies) and collecting positions matching `want`.
fn sample_positions(
    net: &Nnue,
    buckets: &[(String, i32, u32, u32, usize)],
    seed: u64,
) -> Vec<(String, i32, u64, u64)> {
    let mut counts = vec![0usize; buckets.len()];
    let mut seen: HashSet<u64> = HashSet::new();
    let mut out = Vec::new();
    let tt = Tt::new(16);
    for g in 0..100_000u64 {
        if counts.iter().zip(buckets).all(|(&c, b)| c >= b.4) {
            break;
        }
        let open_plies = 4 + (g % 7) as u32;
        let (b, blk) = random_opening(open_plies, seed.wrapping_add(g.wrapping_mul(17)));
        let (mut me, mut opp) = if blk { (b.black, b.white) } else { (b.white, b.black) };
        let mut passes = 0;
        while passes < 2 {
            let mv = moves(me, opp);
            if mv == 0 {
                passes += 1;
                (me, opp) = (opp, me);
                continue;
            }
            passes = 0;
            let emp = (!(me | opp)).count_ones();
            // Only collect non-forced positions (>= 2 legal moves).
            if mv.count_ones() >= 2 {
                let h = hash(me, opp);
                for (bi, (name, order, lo, hi, target)) in buckets.iter().enumerate() {
                    if emp >= *lo && emp <= *hi && counts[bi] < *target && seen.insert(h) {
                        out.push((name.clone(), *order, me, opp));
                        counts[bi] += 1;
                        break;
                    }
                }
            }
            let min_lo = buckets.iter().map(|b| b.2).min().unwrap_or(0);
            if emp < min_lo {
                break;
            }
            let r = search_depth(net, &tt, me, opp, 6);
            let Some(sq) = r.best else { break };
            (me, opp) = play(me, opp, sq, flips(me, opp, sq));
        }
    }
    out
}

fn cmd_gen_exact(args: &[String]) {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let weights = &args[0];
    let out_path = get("--out").expect("--out <ref.jsonl>");
    let empties_str = get("--empties").map(String::as_str).unwrap_or("22,24");
    let per_empty: usize = get("--per-empty").and_then(|s| s.parse().ok()).unwrap_or(40);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(12345);
    let threads: usize = get("--threads").and_then(|s| s.parse().ok()).unwrap_or(8);

    let net = Nnue::load(&std::fs::read(weights).expect("read weights")).unwrap();
    let emp_list: Vec<u32> =
        empties_str.split(',').map(|s| s.trim().parse().expect("empty count")).collect();
    let buckets: Vec<(String, i32, u32, u32, usize)> =
        emp_list.iter().map(|&e| (format!("exact_{e}"), e as i32, e, e, per_empty)).collect();

    eprintln!("Sampling {} positions per empty count {:?}...", per_empty, emp_list);
    let positions = sample_positions(&net, &buckets, seed);
    eprintln!(
        "Sampled {} positions; solving every legal move exactly on {threads} threads...",
        positions.len()
    );

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, RefPos, f64)>> = Mutex::new(Vec::with_capacity(positions.len()));
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (net, positions, next, done, results) = (&net, &positions, &next, &done, &results);
            scope.spawn(move || {
                let tt = Tt::new(64);
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= positions.len() {
                        break;
                    }
                    let (ref phase, phase_order, me, opp) = positions[i];
                    tt.clear();
                    let tp = Instant::now();
                    let mut mv = moves(me, opp);
                    let mut ref_moves = Vec::new();
                    while mv != 0 {
                        let sq = mv.trailing_zeros();
                        mv &= mv - 1;
                        let f = flips(me, opp, sq);
                        let (nme, nopp) = play(me, opp, sq, f);
                        let diff = if nme == 0 {
                            nopp.count_ones() as i32
                        } else {
                            -solve_exact_diff(net, &tt, nme, nopp).0
                        };
                        ref_moves.push(RefMove {
                            mv: sq,
                            val: f64::from(diff),
                            wld: diff.signum(),
                        });
                    }
                    let dt = tp.elapsed().as_secs_f64();
                    let c = done.fetch_add(1, Relaxed) + 1;
                    if c.is_multiple_of(5) || c == positions.len() {
                        eprintln!("  solved {c}/{} ({phase}, {dt:.2}s)", positions.len());
                    }
                    results.lock().unwrap().push((
                        i,
                        RefPos {
                            id: i,
                            phase: phase.clone(),
                            phase_order,
                            exact: true,
                            unit: "discs".to_string(),
                            me,
                            opp,
                            moves: ref_moves,
                        },
                        dt,
                    ));
                }
            });
        }
    });
    let mut rows = results.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);

    let mut w = BufWriter::new(File::create(out_path).expect("create out"));
    for (_, r, _) in &rows {
        write_ref_line(&mut w, r);
    }
    w.flush().unwrap();
    let total_s = t0.elapsed().as_secs_f64();
    for &e in &emp_list {
        let ph = format!("exact_{e}");
        let ts: Vec<f64> = rows.iter().filter(|(_, r, _)| r.phase == ph).map(|x| x.2).collect();
        if !ts.is_empty() {
            let avg = ts.iter().sum::<f64>() / ts.len() as f64;
            let max = ts.iter().copied().fold(0.0f64, f64::max);
            eprintln!("Summary {ph}: n={} avg={avg:.2}s/pos max={max:.2}s/pos", ts.len());
        }
    }
    eprintln!("Wrote {} exact reference positions to {out_path} in {total_s:.1}s.", rows.len());
}

fn cmd_gen_deep(args: &[String]) {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let weights = &args[0];
    let out_path = get("--out").expect("--out <ref.jsonl>");
    let per_phase: usize = get("--per-phase").and_then(|s| s.parse().ok()).unwrap_or(80);
    let ref_nodes: u64 = get("--ref-nodes").and_then(|s| s.parse().ok()).unwrap_or(4_000_000);
    let ref_depth: i32 = get("--ref-depth").and_then(|s| s.parse().ok()).unwrap_or(0);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(54321);
    let threads: usize = get("--threads").and_then(|s| s.parse().ok()).unwrap_or(8);

    let net = Nnue::load(&std::fs::read(weights).expect("read weights")).unwrap();
    let buckets = vec![
        ("open_45_50".to_string(), 0, 45u32, 50u32, per_phase),
        ("early_38_44".to_string(), 1, 38, 44, per_phase),
        ("mid_32_37".to_string(), 2, 32, 37, per_phase),
        ("late_25_31".to_string(), 3, 25, 31, per_phase),
    ];
    eprintln!("Sampling {} positions per phase (4 phases up to 50 empties)...", per_phase);
    let positions = sample_positions(&net, &buckets, seed);
    eprintln!(
        "Sampled {} positions; evaluating every legal move (ref_nodes={}, ref_depth={}) on {threads} threads...",
        positions.len(),
        ref_nodes,
        ref_depth
    );

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, RefPos)>> = Mutex::new(Vec::with_capacity(positions.len()));
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (net, positions, next, done, results) = (&net, &positions, &next, &done, &results);
            scope.spawn(move || {
                let tt = Tt::new(64);
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= positions.len() {
                        break;
                    }
                    let (ref phase, phase_order, me, opp) = positions[i];
                    tt.clear();
                    let mut mv = moves(me, opp);
                    let mut ref_moves = Vec::new();
                    while mv != 0 {
                        let sq = mv.trailing_zeros();
                        mv &= mv - 1;
                        let f = flips(me, opp, sq);
                        let (nme, nopp) = play(me, opp, sq, f);
                        let (val, wld) = if moves(nme, nopp) != 0 {
                            let r = if ref_depth > 0 {
                                search_depth(net, &tt, nme, nopp, ref_depth)
                            } else {
                                search_nodes(net, &tt, nme, nopp, ref_nodes)
                            };
                            let sc = -r.score;
                            let v = score_to_est_discs(sc);
                            let ex = r.exact || sc.abs() >= WIN;
                            (v, est_wld(v, ex))
                        } else if moves(nopp, nme) != 0 {
                            let r = if ref_depth > 0 {
                                search_depth(net, &tt, nopp, nme, ref_depth)
                            } else {
                                search_nodes(net, &tt, nopp, nme, ref_nodes)
                            };
                            let sc = r.score;
                            let v = score_to_est_discs(sc);
                            let ex = r.exact || sc.abs() >= WIN;
                            (v, est_wld(v, ex))
                        } else {
                            let d = f64::from(nopp.count_ones() as i32 - nme.count_ones() as i32);
                            (d, d.signum() as i32)
                        };
                        ref_moves.push(RefMove { mv: sq, val, wld });
                    }
                    let c = done.fetch_add(1, Relaxed) + 1;
                    if c.is_multiple_of(20) || c == positions.len() {
                        eprintln!(
                            "  labelled {c}/{} ({:.1}s elapsed)",
                            positions.len(),
                            t0.elapsed().as_secs_f64()
                        );
                    }
                    results.lock().unwrap().push((
                        i,
                        RefPos {
                            id: i,
                            phase: phase.clone(),
                            phase_order,
                            exact: false,
                            unit: "est_discs".to_string(),
                            me,
                            opp,
                            moves: ref_moves,
                        },
                    ));
                }
            });
        }
    });
    let mut rows = results.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let mut w = BufWriter::new(File::create(out_path).expect("create out"));
    for (_, r) in &rows {
        write_ref_line(&mut w, r);
    }
    w.flush().unwrap();
    eprintln!(
        "Wrote {} deep reference positions to {out_path} in {:.1}s.",
        rows.len(),
        t0.elapsed().as_secs_f64()
    );
}

struct ProcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl ProcClient {
    fn spawn(bin: &str, weights: &str, tt_mb: usize) -> Self {
        let mut child = Command::new(bin)
            .arg(weights)
            .arg(tt_mb.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {bin}: {e}"));
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        ProcClient { child, stdin, stdout }
    }

    fn clear(&mut self) {
        writeln!(self.stdin, "clear").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
    }

    fn go(&mut self, me: u64, opp: u64, ms: f64, threads: usize) -> (u32, i32, u64) {
        writeln!(self.stdin, "go {me:x} {opp:x} {ms} {threads}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        let mut it = line.split_whitespace();
        let sq: i32 = it.next().unwrap().parse().unwrap();
        let depth: i32 = it.next().unwrap().parse().unwrap();
        let nodes: u64 = it.next().unwrap().parse().unwrap();
        (sq as u32, depth, nodes)
    }
}

impl Drop for ProcClient {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn cmd_eval(args: &[String]) {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let weights = &args[0];
    let ref_path = get("--ref").expect("--ref <ref.jsonl>");
    let out_path = get("--out").expect("--out <eval.jsonl>");
    let ms: f64 = get("--ms").and_then(|s| s.parse().ok()).unwrap_or(500.0);
    let threads: usize = get("--threads").and_then(|s| s.parse().ok()).unwrap_or(1);
    let parallel: usize = get("--parallel").and_then(|s| s.parse().ok()).unwrap_or(8);
    let proc_bin = get("--proc").cloned();

    let net = Nnue::load(&std::fs::read(weights).expect("read weights")).unwrap();
    let refs: Vec<RefPos> = BufReader::new(File::open(ref_path).expect("open ref"))
        .lines()
        .map(|l| l.expect("read ref"))
        .filter(|l| !l.trim().is_empty())
        .map(|l| parse_ref_line(&l))
        .collect();

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let out_lines: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::with_capacity(refs.len()));
    std::thread::scope(|scope| {
        for _ in 0..parallel.max(1) {
            let (net, refs, next, out_lines, proc_bin) =
                (&net, &refs, &next, &out_lines, &proc_bin);
            scope.spawn(move || {
                let tt_mb = if threads > 1 { 64 } else { 16 };
                let tt = Tt::new(tt_mb);
                let mut pc = proc_bin.as_deref().map(|b| ProcClient::spawn(b, weights, tt_mb));
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= refs.len() {
                        break;
                    }
                    let r = &refs[i];
                    let empties = (!(r.me | r.opp)).count_ones() as i32;
                    let ts = clock();
                    let (chosen_mv, depth, exact_flag) = if let Some(p) = pc.as_mut() {
                        p.clear();
                        let (sq, d, _n) = p.go(r.me, r.opp, ms, threads);
                        (sq, d, d >= empties)
                    } else {
                        tt.clear();
                        let res = search_position(net, &tt, r.me, r.opp, ms, threads, clock);
                        (res.best.expect("legal move"), res.depth, res.exact)
                    };
                    let dt = clock() - ts;

                    let best_val = r
                        .moves
                        .iter()
                        .map(|m| m.val)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let best_wld = r.moves.iter().map(|m| m.wld).max().unwrap_or(0);
                    let chosen = r
                        .moves
                        .iter()
                        .find(|m| m.mv == chosen_mv)
                        .unwrap_or_else(|| panic!("move {chosen_mv} not in ref id={}", r.id));
                    let loss = (best_val - chosen.val).max(0.0);
                    let is_best = loss <= 1e-6;
                    let wld_blunder = chosen.wld < best_wld;
                    let line = format!(
                        "{{\"id\":{},\"phase\":\"{}\",\"phase_order\":{},\"exact_ref\":{},\"unit\":\"{}\",\"engine_mv\":{},\"engine_exact\":{},\"engine_depth\":{},\"engine_ms\":{:.1},\"best_val\":{:.4},\"chosen_val\":{:.4},\"loss\":{:.4},\"is_best\":{},\"best_wld\":{},\"chosen_wld\":{},\"wld_blunder\":{}}}",
                        r.id,
                        r.phase,
                        r.phase_order,
                        r.exact,
                        r.unit,
                        chosen_mv,
                        exact_flag,
                        depth,
                        dt,
                        best_val,
                        chosen.val,
                        loss,
                        is_best,
                        best_wld,
                        chosen.wld,
                        wld_blunder,
                    );
                    out_lines.lock().unwrap().push((i, line));
                }
            });
        }
    });
    let mut lines = out_lines.into_inner().unwrap();
    lines.sort_by_key(|x| x.0);
    let mut w = BufWriter::new(File::create(out_path).expect("create out"));
    for (_, l) in lines {
        writeln!(w, "{l}").unwrap();
    }
    w.flush().unwrap();
    eprintln!(
        "Evaluated {} positions at {ms}ms ({threads}t) -> {out_path} in {:.1}s.",
        refs.len(),
        t0.elapsed().as_secs_f64()
    );
}

/// Read 20-byte selfplay records and relabel non-exact positions with a fixed
/// node budget (`search_nodes`), keeping exact-solved endgame positions intact.
fn cmd_relabel(args: &[String]) {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let weights = &args[0];
    let in_path = get("--in").expect("--in <data.bin>");
    let out_path = get("--out");
    let count: usize = get("--count").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let max_nodes: u64 = get("--nodes").and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
    let threads: usize = get("--threads").and_then(|s| s.parse().ok()).unwrap_or(8);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(0);
    let keep_exact_empties: u32 =
        get("--keep-exact-empties").and_then(|s| s.parse().ok()).unwrap_or(18);
    let only_midgame = args.iter().any(|a| a == "--only-midgame");

    let net = Nnue::load(&std::fs::read(weights).expect("read weights")).unwrap();
    let mut buf = Vec::new();
    File::open(in_path).expect("open in").read_to_end(&mut buf).unwrap();
    assert_eq!(buf.len() % 20, 0, "input must be 20-byte selfplay records");
    let total_recs = buf.len() / 20;

    // Deterministically stride-sample `count` records from the shard.
    let mut selected: Vec<[u8; 20]> = Vec::with_capacity(count);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    for _ in 0..(count * 4).min(total_recs * 2) {
        if selected.len() >= count {
            break;
        }
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let idx = (state as usize) % total_recs;
        let rec: [u8; 20] = buf[idx * 20..(idx + 1) * 20].try_into().unwrap();
        let me = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let opp = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        if moves(me, opp) == 0 {
            continue;
        }
        let emp = (!(me | opp)).count_ones();
        if only_midgame && emp <= keep_exact_empties {
            continue;
        }
        selected.push(rec);
    }

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let kept_exact = AtomicUsize::new(0);
    let searched = AtomicUsize::new(0);
    let sum_depth = AtomicUsize::new(0);
    let sum_nodes = Mutex::new(0u64);
    let out_recs: Mutex<Vec<(usize, [u8; 20])>> = Mutex::new(Vec::with_capacity(selected.len()));

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (net, selected, next, kept_exact, searched, sum_depth, sum_nodes, out_recs) =
                (&net, &selected, &next, &kept_exact, &searched, &sum_depth, &sum_nodes, &out_recs);
            scope.spawn(move || {
                let tt = Tt::new(32);
                let mut local_nodes = 0u64;
                let mut local_out = Vec::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= selected.len() {
                        break;
                    }
                    let mut rec = selected[i];
                    let me = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                    let opp = u64::from_le_bytes(rec[8..16].try_into().unwrap());
                    let old_score = i16::from_le_bytes(rec[16..18].try_into().unwrap());
                    let emp = (!(me | opp)).count_ones();
                    if emp <= keep_exact_empties && i32::from(old_score).abs() >= WIN {
                        kept_exact.fetch_add(1, Relaxed);
                        local_out.push((i, rec));
                        continue;
                    }
                    tt.clear();
                    let r = search_nodes(net, &tt, me, opp, max_nodes);
                    let new_score = r.score.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                    let new_mv = r.best.map_or(64u8, |m| m as u8);
                    rec[16..18].copy_from_slice(&new_score.to_le_bytes());
                    rec[19] = new_mv;
                    local_nodes += r.nodes;
                    searched.fetch_add(1, Relaxed);
                    sum_depth.fetch_add(r.depth.max(0) as usize, Relaxed);
                    local_out.push((i, rec));
                }
                *sum_nodes.lock().unwrap() += local_nodes;
                out_recs.lock().unwrap().extend(local_out);
            });
        }
    });
    let wall_s = t0.elapsed().as_secs_f64();
    let n_searched = searched.load(Relaxed);
    let n_kept = kept_exact.load(Relaxed);
    let tot_nodes = *sum_nodes.lock().unwrap();
    let avg_d =
        if n_searched > 0 { sum_depth.load(Relaxed) as f64 / n_searched as f64 } else { 0.0 };
    let avg_nodes = if n_searched > 0 { tot_nodes as f64 / n_searched as f64 } else { 0.0 };
    let pos_per_s = selected.len() as f64 / wall_s;
    let searched_per_s = n_searched as f64 / wall_s;
    let core_s_per_pos =
        if n_searched > 0 { wall_s * threads as f64 / n_searched as f64 } else { 0.0 };
    println!(
        "{{\"nodes_budget\":{max_nodes},\"threads\":{threads},\"total\":{},\"searched\":{n_searched},\"kept_exact\":{n_kept},\"wall_s\":{wall_s:.2},\"pos_per_s\":{pos_per_s:.2},\"searched_per_s\":{searched_per_s:.2},\"core_s_per_searched\":{core_s_per_pos:.3},\"avg_depth\":{avg_d:.2},\"avg_nodes\":{avg_nodes:.0}}}",
        selected.len()
    );
    if let Some(p) = out_path {
        let mut recs = out_recs.into_inner().unwrap();
        recs.sort_by_key(|x| x.0);
        let mut w = BufWriter::new(File::create(p).expect("create out"));
        for (_, r) in recs {
            w.write_all(&r).unwrap();
        }
        w.flush().unwrap();
    }
}

fn flip_v(x: u64) -> u64 {
    x.swap_bytes()
}

fn transpose_bb(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

fn rot90_bb(x: u64) -> u64 {
    flip_v(transpose_bb(x))
}

/// Canonical `(me, opp)` under all 8 dihedral symmetries of the 8×8 board.
fn d4_canonical(me: u64, opp: u64) -> (u64, u64) {
    let mut best = (me, opp);
    for tr in [false, true] {
        let (mut a, mut b) = if tr { (transpose_bb(me), transpose_bb(opp)) } else { (me, opp) };
        for _ in 0..4 {
            if (a, b) < best {
                best = (a, b);
            }
            a = rot90_bb(a);
            b = rot90_bb(b);
        }
    }
    best
}

fn write_records(path: &std::path::Path, recs: &[[u8; 20]]) {
    let mut w = BufWriter::new(File::create(path).expect("create bin"));
    for r in recs {
        w.write_all(r).unwrap();
    }
    w.flush().unwrap();
}

/// One labelling pass that produces three aligned label sets on identical
/// D4-deduplicated positions split 95/5 by canonical hash:
/// - `s8`: original shallow label from the input selfplay shards
/// - `s15`: free mid-search checkpoint when nodes first pass `--ckpt-nodes`
/// - `s17`: full `--nodes` label (with exact-solved `<= 18` kept intact)
fn cmd_relabel_triple(args: &[String]) {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let weights = &args[0];
    let in_spec = get("--in").expect("--in shard0.bin,shard1.bin,...");
    let out_dir = std::path::PathBuf::from(get("--out-dir").expect("--out-dir <dir>"));
    let count: usize = get("--count").and_then(|s| s.parse().ok()).unwrap_or(570_000);
    let ckpt_nodes: u64 = get("--ckpt-nodes").and_then(|s| s.parse().ok()).unwrap_or(350_000);
    let max_nodes: u64 = get("--nodes").and_then(|s| s.parse().ok()).unwrap_or(1_400_000);
    let tt_mb: usize = get("--tt-mb").and_then(|s| s.parse().ok()).unwrap_or(64);
    let threads: usize = get("--threads").and_then(|s| s.parse().ok()).unwrap_or(40);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(2026);
    let keep_exact_empties: u32 =
        get("--keep-exact-empties").and_then(|s| s.parse().ok()).unwrap_or(18);

    std::fs::create_dir_all(&out_dir).expect("create out-dir");
    let net = Nnue::load(&std::fs::read(weights).expect("read weights")).unwrap();

    // Load all input shards into one contiguous buffer.
    let mut all_buf = Vec::new();
    for p in in_spec.split(',') {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        File::open(p)
            .unwrap_or_else(|e| panic!("open {p}: {e}"))
            .read_to_end(&mut all_buf)
            .unwrap();
    }
    assert_eq!(all_buf.len() % 20, 0, "inputs must be 20-byte selfplay records");
    let total_recs = all_buf.len() / 20;
    eprintln!("Loaded {total_recs} source records; sampling {count} D4-unique positions...");

    let mut seen: HashSet<(u64, u64)> = HashSet::with_capacity(count);
    let mut selected: Vec<([u8; 20], bool)> = Vec::with_capacity(count);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut tries = 0usize;
    let max_tries = total_recs.saturating_mul(4);
    while selected.len() < count && tries < max_tries {
        tries += 1;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let idx = (state as usize) % total_recs;
        let rec: [u8; 20] = all_buf[idx * 20..(idx + 1) * 20].try_into().unwrap();
        let me = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let opp = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        if moves(me, opp) == 0 {
            continue;
        }
        let canon = d4_canonical(me, opp);
        if !seen.insert(canon) {
            continue;
        }
        let is_holdout = hash(canon.0, canon.1).is_multiple_of(20);
        selected.push((rec, is_holdout));
    }
    drop(seen);
    drop(all_buf);

    let n_total = selected.len();
    let n_holdout = selected.iter().filter(|x| x.1).count();
    let n_train = n_total - n_holdout;
    let mut ph_bins = [0usize; 4]; // [45..60, 30..44, 19..29, 0..18]
    for &(rec, _) in &selected {
        let me = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let opp = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        let emp = (!(me | opp)).count_ones();
        let b = if emp >= 45 {
            0
        } else if emp >= 30 {
            1
        } else if emp >= 19 {
            2
        } else {
            3
        };
        ph_bins[b] += 1;
    }
    eprintln!(
        "Selected {n_total} D4-unique positions (train={n_train}, holdout={n_holdout}, emp[45+={},30-44={},19-29={},<=18={}]); relabelling on {threads} threads (ckpt={ckpt_nodes}, max={max_nodes}, tt={tt_mb}MB)...",
        ph_bins[0], ph_bins[1], ph_bins[2], ph_bins[3]
    );

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let kept_exact = AtomicUsize::new(0);
    let searched = AtomicUsize::new(0);
    let sum_d15 = AtomicUsize::new(0);
    let sum_d17 = AtomicUsize::new(0);
    let sum_n15 = Mutex::new(0u64);
    let sum_n17 = Mutex::new(0u64);
    // Store `(index, is_holdout, rec_s8, rec_s15, rec_s17)`.
    let out_all: Mutex<Vec<(usize, bool, [u8; 20], [u8; 20], [u8; 20])>> =
        Mutex::new(Vec::with_capacity(n_total));

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (
                net,
                selected,
                next,
                done,
                kept_exact,
                searched,
                sum_d15,
                sum_d17,
                sum_n15,
                sum_n17,
                out_all,
            ) = (
                &net,
                &selected,
                &next,
                &done,
                &kept_exact,
                &searched,
                &sum_d15,
                &sum_d17,
                &sum_n15,
                &sum_n17,
                &out_all,
            );
            scope.spawn(move || {
                let tt = Tt::new(tt_mb);
                let mut ln15 = 0u64;
                let mut ln17 = 0u64;
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= selected.len() {
                        break;
                    }
                    let (rec8, is_holdout) = selected[i];
                    let me = u64::from_le_bytes(rec8[0..8].try_into().unwrap());
                    let opp = u64::from_le_bytes(rec8[8..16].try_into().unwrap());
                    let old_score = i16::from_le_bytes(rec8[16..18].try_into().unwrap());
                    let emp = (!(me | opp)).count_ones();
                    let (mut rec15, mut rec17) = (rec8, rec8);
                    if emp <= keep_exact_empties && i32::from(old_score).abs() >= WIN {
                        kept_exact.fetch_add(1, Relaxed);
                    } else {
                        tt.clear();
                        let (r15, r17) =
                            search_nodes_with_checkpoint(net, &tt, me, opp, ckpt_nodes, max_nodes);
                        let sc15 = r15.score.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                        let mv15 = r15.best.map_or(64u8, |m| m as u8);
                        rec15[16..18].copy_from_slice(&sc15.to_le_bytes());
                        rec15[19] = mv15;

                        let sc17 = r17.score.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                        let mv17 = r17.best.map_or(64u8, |m| m as u8);
                        rec17[16..18].copy_from_slice(&sc17.to_le_bytes());
                        rec17[19] = mv17;

                        ln15 += r15.nodes;
                        ln17 += r17.nodes;
                        searched.fetch_add(1, Relaxed);
                        sum_d15.fetch_add(r15.depth.max(0) as usize, Relaxed);
                        sum_d17.fetch_add(r17.depth.max(0) as usize, Relaxed);
                    }
                    local.push((i, is_holdout, rec8, rec15, rec17));
                    let c = done.fetch_add(1, Relaxed) + 1;
                    if c.is_multiple_of(10_000) || c == selected.len() {
                        let dt = t0.elapsed().as_secs_f64();
                        eprintln!(
                            "  relabel-triple {c}/{n_total} ({:.1}%, {:.1} pos/s, {:.1}s elapsed)",
                            100.0 * c as f64 / n_total as f64,
                            c as f64 / dt.max(1e-6),
                            dt
                        );
                    }
                }
                *sum_n15.lock().unwrap() += ln15;
                *sum_n17.lock().unwrap() += ln17;
                out_all.lock().unwrap().extend(local);
            });
        }
    });

    let mut rows = out_all.into_inner().unwrap();
    rows.sort_by_key(|x| x.0);
    let mut tr8 = Vec::with_capacity(n_train);
    let mut tr15 = Vec::with_capacity(n_train);
    let mut tr17 = Vec::with_capacity(n_train);
    let mut ho8 = Vec::with_capacity(n_holdout);
    let mut ho15 = Vec::with_capacity(n_holdout);
    let mut ho17 = Vec::with_capacity(n_holdout);
    for (_, is_ho, r8, r15, r17) in rows {
        if is_ho {
            ho8.push(r8);
            ho15.push(r15);
            ho17.push(r17);
        } else {
            tr8.push(r8);
            tr15.push(r15);
            tr17.push(r17);
        }
    }
    write_records(&out_dir.join("train_s8.bin"), &tr8);
    write_records(&out_dir.join("train_s15.bin"), &tr15);
    write_records(&out_dir.join("train_s17.bin"), &tr17);
    write_records(&out_dir.join("holdout_s8.bin"), &ho8);
    write_records(&out_dir.join("holdout_s15.bin"), &ho15);
    write_records(&out_dir.join("holdout_s17.bin"), &ho17);

    let wall_s = t0.elapsed().as_secs_f64();
    let ns = searched.load(Relaxed);
    let nk = kept_exact.load(Relaxed);
    let d15 = if ns > 0 { sum_d15.load(Relaxed) as f64 / ns as f64 } else { 0.0 };
    let d17 = if ns > 0 { sum_d17.load(Relaxed) as f64 / ns as f64 } else { 0.0 };
    let n15 = if ns > 0 { *sum_n15.lock().unwrap() as f64 / ns as f64 } else { 0.0 };
    let n17 = if ns > 0 { *sum_n17.lock().unwrap() as f64 / ns as f64 } else { 0.0 };
    println!(
        "{{\"total\":{n_total},\"train\":{n_train},\"holdout\":{n_holdout},\"searched\":{ns},\"kept_exact\":{nk},\"tt_mb\":{tt_mb},\"ckpt_nodes\":{ckpt_nodes},\"max_nodes\":{max_nodes},\"s15_avg_depth\":{d15:.2},\"s15_avg_nodes\":{n15:.0},\"s17_avg_depth\":{d17:.2},\"s17_avg_nodes\":{n17:.0},\"wall_s\":{wall_s:.1},\"pos_per_s\":{:.2}}}",
        n_total as f64 / wall_s.max(1e-6)
    );
}

/// Evaluate a student (or champion baseline) against `holdout_s17.bin`:
/// 1) Static quantized value error (MSE, MAE, WLD%) against 1.4M-node labels
///    over ALL holdout positions (and non-exact subset).
/// 2) At `--ms 2000 --tt-mb 64`: move agreement % with the teacher's logged
///    best move and mean value loss in the teacher's `1.4M`-node evaluation on
///    `--move-count` non-exact holdout positions.
fn cmd_eval_distill(args: &[String]) {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let student_path = &args[0];
    let holdout_path = get("--holdout").expect("--holdout holdout_s17.bin");
    let teacher_path = get("--teacher").expect("--teacher champion.bin");
    let ms: f64 = get("--ms").and_then(|s| s.parse().ok()).unwrap_or(2000.0);
    let tt_mb: usize = get("--tt-mb").and_then(|s| s.parse().ok()).unwrap_or(64);
    let parallel: usize = get("--parallel").and_then(|s| s.parse().ok()).unwrap_or(20);
    let move_count: usize = get("--move-count").and_then(|s| s.parse().ok()).unwrap_or(400);
    let teacher_nodes: u64 =
        get("--teacher-nodes").and_then(|s| s.parse().ok()).unwrap_or(1_400_000);
    let seed: u64 = get("--seed").and_then(|s| s.parse().ok()).unwrap_or(77);

    let student = Nnue::load(&std::fs::read(student_path).expect("read student")).unwrap();
    let teacher = Nnue::load(&std::fs::read(teacher_path).expect("read teacher")).unwrap();

    let mut buf = Vec::new();
    File::open(holdout_path).expect("open holdout").read_to_end(&mut buf).unwrap();
    assert_eq!(buf.len() % 20, 0);
    let n_ho = buf.len() / 20;

    // 1. Static value error on ALL holdout positions (parallel).
    let mut recs: Vec<(u64, u64, i32, u8)> = Vec::with_capacity(n_ho);
    for i in 0..n_ho {
        let r = &buf[i * 20..(i + 1) * 20];
        let me = u64::from_le_bytes(r[0..8].try_into().unwrap());
        let opp = u64::from_le_bytes(r[8..16].try_into().unwrap());
        let sc = i32::from(i16::from_le_bytes(r[16..18].try_into().unwrap()));
        let mv = r[19];
        recs.push((me, opp, sc, mv));
    }

    let mut stack = student.new_stack(2);
    let (mut mse_all, mut mae_all, mut n_all) = (0.0f64, 0.0f64, 0usize);
    let (mut mse_mid, mut mae_mid, mut n_mid) = (0.0f64, 0.0f64, 0usize);
    let (mut ex_ok, mut ex_dec) = (0usize, 0usize);
    for &(me, opp, sc, _) in &recs {
        student.refresh_ply(&mut stack, 0, me, opp);
        let raw = f64::from(student.eval_ply(&stack, 0));
        let pred = raw.tanh();
        let target =
            if sc.abs() >= WIN { f64::from(sc.signum()) } else { (f64::from(sc) / 1000.0).tanh() };
        let err = pred - target;
        mse_all += err * err;
        mae_all += err.abs();
        n_all += 1;
        if sc.abs() >= WIN {
            ex_dec += 1;
            if (raw > 0.0 && sc > 0) || (raw < 0.0 && sc < 0) {
                ex_ok += 1;
            }
        }
        let emp = (!(me | opp)).count_ones();
        if emp > 18 && sc.abs() < WIN {
            mse_mid += err * err;
            mae_mid += err.abs();
            n_mid += 1;
        }
    }
    mse_all /= n_all.max(1) as f64;
    mae_all /= n_all.max(1) as f64;
    mse_mid /= n_mid.max(1) as f64;
    mae_mid /= n_mid.max(1) as f64;
    let wld_ex = 100.0 * ex_ok as f64 / ex_dec.max(1) as f64;

    // 2. Select deterministic non-exact subset with >= 2 legal moves for 2000ms move test.
    let mut cand: Vec<(u64, u64, i32, u8)> = recs
        .into_iter()
        .filter(|&(me, opp, sc, mv)| {
            let emp = (!(me | opp)).count_ones();
            emp > 18 && sc.abs() < WIN && mv < 64 && moves(me, opp).count_ones() >= 2
        })
        .collect();
    // Deterministic Fisher-Yates partial shuffle for `move_count`.
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let m_take = move_count.min(cand.len());
    for i in 0..m_take {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = i + (rng as usize) % (cand.len() - i);
        cand.swap(i, j);
    }
    cand.truncate(m_take);

    let next = AtomicUsize::new(0);
    let stats: Mutex<Vec<(bool, f64, f64, i32)>> = Mutex::new(Vec::with_capacity(m_take));
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..parallel.max(1) {
            let (student, teacher, cand, next, stats) = (&student, &teacher, &cand, &next, &stats);
            scope.spawn(move || {
                let tt_s = Tt::new(tt_mb);
                let tt_t = Tt::new(tt_mb);
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= cand.len() {
                        break;
                    }
                    let (me, opp, t_sc, t_mv) = cand[i];
                    tt_s.clear();
                    let r = search_position(student, &tt_s, me, opp, ms, 1, clock);
                    let chosen = r.best.expect("legal move") as u8;
                    if chosen == t_mv {
                        local.push((true, 0.0, 0.0, r.depth));
                    } else {
                        let f = flips(me, opp, u32::from(chosen));
                        let (nme, nopp) = play(me, opp, u32::from(chosen), f);
                        let chosen_t_sc = if moves(nme, nopp) != 0 {
                            tt_t.clear();
                            -search_nodes(teacher, &tt_t, nme, nopp, teacher_nodes).score
                        } else if moves(nopp, nme) != 0 {
                            tt_t.clear();
                            search_nodes(teacher, &tt_t, nopp, nme, teacher_nodes).score
                        } else {
                            let diff = nopp.count_ones() as i32 - nme.count_ones() as i32;
                            reversi_nnue::search::final_score(diff)
                        };
                        let t_val = score_to_est_discs(t_sc);
                        let c_val = score_to_est_discs(chosen_t_sc);
                        let loss_clamped = (t_val - c_val).max(0.0);
                        let loss_signed = t_val - c_val;
                        local.push((false, loss_clamped, loss_signed, r.depth));
                    }
                }
                stats.lock().unwrap().extend(local);
            });
        }
    });
    let rows = stats.into_inner().unwrap();
    let n = rows.len().max(1) as f64;
    let agree_pct = 100.0 * rows.iter().filter(|x| x.0).count() as f64 / n;
    let mean_loss = rows.iter().map(|x| x.1).sum::<f64>() / n;
    let mean_signed = rows.iter().map(|x| x.2).sum::<f64>() / n;
    let var = rows.iter().map(|x| (x.1 - mean_loss).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let se_loss = (var / n).sqrt();
    let avg_depth = rows.iter().map(|x| f64::from(x.3)).sum::<f64>() / n;
    let wall_s = t0.elapsed().as_secs_f64();
    println!(
        "{{\"student\":\"{student_path}\",\"ms\":{ms},\"tt_mb\":{tt_mb},\"n_ho\":{n_all},\"static_mse_all\":{mse_all:.6},\"static_mae_all\":{mae_all:.5},\"wld_exact_pct\":{wld_ex:.2},\"n_ho_mid\":{n_mid},\"static_mse_mid\":{mse_mid:.6},\"static_mae_mid\":{mae_mid:.5},\"move_n\":{},\"move_agree_pct\":{agree_pct:.2},\"mean_loss_est_discs\":{mean_loss:.4},\"se_loss\":{se_loss:.4},\"signed_loss_est_discs\":{mean_signed:.4},\"avg_depth\":{avg_depth:.2},\"wall_s\":{wall_s:.1}}}",
        rows.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        eprintln!(
            "usage: move_loss <gen-exact|gen-deep|eval|relabel|relabel-triple|eval-distill> ..."
        );
        std::process::exit(2);
    };
    match cmd.as_str() {
        "gen-exact" => cmd_gen_exact(rest),
        "gen-deep" => cmd_gen_deep(rest),
        "eval" => cmd_eval(rest),
        "relabel" => cmd_relabel(rest),
        "relabel-triple" => cmd_relabel_triple(rest),
        "eval-distill" => cmd_eval_distill(rest),
        _ => {
            eprintln!(
                "unknown subcommand {cmd}: expected gen-exact, gen-deep, eval, relabel, relabel-triple, or eval-distill"
            );
            std::process::exit(2);
        }
    }
}
