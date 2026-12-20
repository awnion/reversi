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
                        let (val, wld) = if nme == 0 {
                            let d = f64::from(nopp.count_ones() as i32);
                            (d, 1)
                        } else {
                            let r = if ref_depth > 0 {
                                search_depth(net, &tt, nme, nopp, ref_depth)
                            } else {
                                search_nodes(net, &tt, nme, nopp, ref_nodes)
                            };
                            let sc = -r.score;
                            let v = score_to_est_discs(sc);
                            let ex = r.exact || sc.abs() >= WIN;
                            (v, est_wld(v, ex))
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
        .map_while(Result::ok)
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        eprintln!("usage: move_loss <gen-exact|gen-deep|eval|relabel> ...");
        std::process::exit(2);
    };
    match cmd.as_str() {
        "gen-exact" => cmd_gen_exact(rest),
        "gen-deep" => cmd_gen_deep(rest),
        "eval" => cmd_eval(rest),
        "relabel" => cmd_relabel(rest),
        _ => {
            eprintln!("unknown subcommand {cmd}: expected gen-exact, gen-deep, eval, or relabel");
            std::process::exit(2);
        }
    }
}
