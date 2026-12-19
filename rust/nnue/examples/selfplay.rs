//! Self-play data for the alpha-beta NNUE: games searched to a fixed depth,
//! every searched position written with its search score, best move and the
//! game's final result.
//!
//! ```text
//! selfplay --weights net.bin --out data.bin [--games 10000] [--depth 6]
//!          [--threads 8] [--seed 0] [--random-plies 6..14]
//!          [--standard-frac 0.0] [--midgame-rand 0.0]
//!          [--solve-empties 14] [--keep-solved 0.25]
//! ```
//!
//! Records are 20 bytes, little-endian (numpy dtype in
//! `python/train/nnue.py`): `me: u64, opp: u64` (side to move first),
//! `score: i16` (search score, see `search::final_score`), `result: i8`
//! (final disc difference for the side to move, or `-128` if a later random
//! exploratory move invalidated the game outcome), `move: u8` (best move,
//! 64 if none). The first `--random-plies` moves of a game are uniformly
//! random and not recorded; `--standard-frac` of games instead start with
//! 0..=3 random plies so standard opening lines are covered; `--midgame-rand`
//! plays occasional random midgame moves (invalidating `result` for earlier
//! positions) for richer position diversity. From `--solve-empties` empty
//! squares on the game is played exactly, and a `--keep-solved` share of
//! those positions is written.

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;

use reversi_nnue::Nnue;
use reversi_nnue::Tt;
use reversi_nnue::board::flips;
use reversi_nnue::board::moves;
use reversi_nnue::board::play;
use reversi_nnue::search::search_depth;

struct Rng(u64);

impl Rng {
    fn from_seed(seed: u64, game: u64) -> Self {
        let mut z = seed
            .wrapping_add(game.wrapping_mul(0x9E37_79B9_7F4A_7C15))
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

    fn chance(&mut self, p: f64) -> bool {
        ((self.next() >> 11) as f64 / ((1u64 << 53) as f64)) < p
    }
}

struct Record {
    me: u64,
    opp: u64,
    score: i16,
    mv: u8,
    /// The side to move is the game's first player (for the result's sign).
    first: bool,
    /// False if a random exploratory move happened after this position.
    outcome_valid: bool,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let num = |name: &str, default: f64| -> f64 {
        get(name).map(|v| v.parse().unwrap_or_else(|_| panic!("{name} {v}"))).unwrap_or(default)
    };
    let weights = get("--weights").expect("--weights net.bin");
    let out = get("--out").expect("--out data.bin");
    let games = num("--games", 10_000.) as usize;
    let depth = num("--depth", 6.) as i32;
    let threads = num("--threads", 8.) as usize;
    let seed = num("--seed", 0.) as u64;
    let solve_empties = num("--solve-empties", 14.) as u32;
    let keep_solved = num("--keep-solved", 0.25);
    let standard_frac = num("--standard-frac", 0.0);
    let midgame_rand = num("--midgame-rand", 0.0);
    let (lo, hi) = get("--random-plies")
        .and_then(|v| v.split_once(".."))
        .map(|(a, b)| (a.parse::<u64>().unwrap(), b.parse::<u64>().unwrap()))
        .unwrap_or((6, 14));

    let net = Nnue::load(&std::fs::read(weights).expect("weights")).expect("weights");
    let file = Mutex::new(std::io::BufWriter::new(std::fs::File::create(out).expect("out")));
    let next = AtomicUsize::new(0);
    let positions = AtomicUsize::new(0);
    let started = std::time::Instant::now();

    std::thread::scope(|scope| {
        for t in 0..threads.max(1) {
            let (net, file, next, positions) = (&net, &file, &next, &positions);
            scope.spawn(move || {
                let tt = Tt::new(8);
                loop {
                    let g = next.fetch_add(1, Relaxed);
                    if g >= games {
                        break;
                    }
                    let mut rng = Rng::from_seed(seed, g as u64);
                    let _ = t;
                    let records = play_game(
                        net,
                        &tt,
                        &mut rng,
                        depth,
                        lo,
                        hi,
                        standard_frac,
                        midgame_rand,
                        solve_empties,
                        keep_solved,
                    );
                    let mut bytes = Vec::with_capacity(records.0.len() * 20);
                    for r in &records.0 {
                        let result: i8 = if r.outcome_valid {
                            (if r.first { records.1 } else { -records.1 }) as i8
                        } else {
                            i8::MIN
                        };
                        bytes.extend_from_slice(&r.me.to_le_bytes());
                        bytes.extend_from_slice(&r.opp.to_le_bytes());
                        bytes.extend_from_slice(&r.score.to_le_bytes());
                        bytes.push(result as u8);
                        bytes.push(r.mv);
                    }
                    positions.fetch_add(records.0.len(), Relaxed);
                    file.lock().unwrap().write_all(&bytes).unwrap();
                    if (g + 1) % 1000 == 0 {
                        let s = started.elapsed().as_secs_f64();
                        eprintln!(
                            "{} games, {} positions, {:.0} positions/s",
                            g + 1,
                            positions.load(Relaxed),
                            positions.load(Relaxed) as f64 / s
                        );
                    }
                }
            });
        }
    });
    file.lock().unwrap().flush().unwrap();
    let s = started.elapsed().as_secs_f64();
    let n = positions.load(Relaxed);
    println!(
        "{{\"games\":{games},\"positions\":{n},\"seconds\":{s:.1},\"positions_per_s\":{:.0}}}",
        n as f64 / s
    );
}

/// One game; returns its records and the final disc difference for the
/// first player.
#[allow(clippy::too_many_arguments)]
fn play_game(
    net: &Nnue,
    tt: &Tt,
    rng: &mut Rng,
    depth: i32,
    lo: u64,
    hi: u64,
    standard_frac: f64,
    midgame_rand: f64,
    solve_empties: u32,
    keep_solved: f64,
) -> (Vec<Record>, i32) {
    // Standard start, black (the first player) to move.
    let (mut me, mut opp) = ((1u64 << 28) | (1u64 << 35), (1u64 << 27) | (1u64 << 36));
    let mut first = true;
    let random = if standard_frac > 0.0 && rng.chance(standard_frac) {
        rng.below(4) // 0..=3 random plies: covers standard opening lines
    } else {
        lo + rng.below(hi - lo + 1)
    };
    let mut ply = 0;
    let mut records: Vec<Record> = Vec::new();
    loop {
        let legal = moves(me, opp);
        if legal == 0 {
            if moves(opp, me) == 0 {
                break;
            }
            (me, opp, first) = (opp, me, !first);
            continue;
        }
        let empties = (!(me | opp)).count_ones();
        let do_rand = ply < random
            || (midgame_rand > 0.0
                && empties > solve_empties + 4
                && legal.count_ones() > 1
                && rng.chance(midgame_rand));
        let sq = if do_rand {
            // Invalidate game-outcome target for any earlier recorded positions.
            if ply >= random {
                for r in &mut records {
                    r.outcome_valid = false;
                }
            }
            let mut pick = legal;
            for _ in 0..rng.below(u64::from(legal.count_ones())) {
                pick &= pick - 1;
            }
            pick.trailing_zeros()
        } else {
            let solved = empties <= solve_empties;
            let r = search_depth(net, tt, me, opp, if solved { 64 } else { depth });
            let sq = r.best.expect("a legal move");
            if !solved || rng.chance(keep_solved) {
                records.push(Record {
                    me,
                    opp,
                    score: r.score.clamp(-32_000, 32_000) as i16,
                    mv: sq as u8,
                    first,
                    outcome_valid: true,
                });
            }
            sq
        };
        (me, opp) = play(me, opp, sq, flips(me, opp, sq));
        first = !first;
        ply += 1;
    }
    let diff = me.count_ones() as i32 - opp.count_ones() as i32;
    (records, if first { diff } else { -diff })
}
