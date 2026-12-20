//! Iterative deepening principal variation search over the NNUE network.
//!
//! Scores are integers from the side to move's view: the network's value
//! (before `tanh`) × 1 000, kept inside ±[`WIN`]; a finished game scores
//! ±[`WIN`] + 100 × the disc difference, so any win beats any evaluation
//! and a bigger win beats a smaller one.
//!
//! Key search features:
//! - Lazy accumulator updates (accumulators are materialized only when a leaf
//!   or move-ordering node is actually evaluated, skipping TT cutoffs and
//!   shallow exact endgames).
//! - Staged move ordering: transposition-table move first, Enhanced
//!   Transposition Cutoffs (ETC) on child probes, killer moves, history
//!   heuristic with malus, and 1-ply eval / policy ordering.
//! - Calibrated Multi-ProbCut (MPC) with static-eval pruning at shallow depths,
//!   aspiration windows at the root, Internal Iterative Reductions (IIR), and
//!   Late Move Reductions (LMR) on non-exact interior nodes.
//! - Fast exact endgame solver: disc-count-guarded stability cutoffs, wipeout
//!   detection, ETC, parity + fastest-first + corner-mobility ordering with TT
//!   down to 6 empty squares, and specialized `last1`..`last5` routines.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

use crate::board::CORNERS;
use crate::board::flips;
use crate::board::hash;
use crate::board::moves;
use crate::board::play;
use crate::board::stable_discs;
use crate::net::AccStack;
use crate::net::Nnue;
use crate::tt::Bound;
use crate::tt::SEL_EXACT;
use crate::tt::Tt;

pub const WIN: i32 = 10_000;
const INF: i32 = 30_000;
/// Deepest line: 60 moves and as many passes.
const MAX_PLY: usize = 128;
/// Below this many empties we hand exact nodes straight to the specialized
/// no-TT solver (`last1`..`last5` and 6-empty parity search).
const SOLVER_EMPTIES: i32 = 6;
/// Above this many empties in exact search, keep lazy accumulators updated so
/// 1-ply static eval can guide exact endgame move ordering.
const EXACT_EVAL_EMPTIES: i32 = 14;
/// From this depth up (when the TT move does not cut off), moves are ordered
/// by the policy head (square network).
const POLICY_DEPTH: i32 = 2;
const NO_MOVE: u8 = 64;
/// The clock is read every this many nodes.
const CHECK_EVERY: u64 = 512;

/// The four 4×4 quadrants, for odd-region parity in exact endgames.
const QUADS: [u64; 4] =
    [0x0000_0000_0F0F_0F0F, 0x0000_0000_F0F0_F0F0, 0x0F0F_0F0F_0000_0000, 0xF0F0_F0F0_0000_0000];

/// Cheap static square priority for shallow fallback ordering (corners best,
/// X-squares worst).
#[rustfmt::skip]
const SQ_ORDER: [i32; 64] = [
    30, -12, 10,  6,  6, 10, -12, 30,
   -12, -20, -2, -2, -2, -2, -20, -12,
    10,  -2,  4,  2,  2,  4,  -2, 10,
     6,  -2,  2,  0,  0,  2,  -2,  6,
     6,  -2,  2,  0,  0,  2,  -2,  6,
    10,  -2,  4,  2,  2,  4,  -2, 10,
   -12, -20, -2, -2, -2, -2, -20, -12,
    30, -12, 10,  6,  6, 10, -12, 30,
];

/// Score of a finished game won by `diff` discs (negative: lost).
pub fn final_score(diff: i32) -> i32 {
    diff * 100 + diff.signum() * WIN
}

/// Largest disc difference whose [`final_score`] is at most `s`.
fn disc_floor(s: i32) -> i32 {
    let d = if s >= WIN + 100 {
        (s - WIN).div_euclid(100)
    } else if s >= 0 {
        0
    } else if s >= -(WIN + 100) {
        -1
    } else {
        (s + WIN).div_euclid(100)
    };
    d.clamp(-65, 64)
}

/// Smallest disc difference whose [`final_score`] is at least `s`.
fn disc_ceil(s: i32) -> i32 {
    -disc_floor(-s)
}

#[inline(always)]
fn disc_diff(me: u64, opp: u64) -> i32 {
    me.count_ones() as i32 - opp.count_ones() as i32
}

/// Bitmask of empty squares lying in a quadrant with an odd number of empty
/// squares.
#[inline(always)]
fn odd_quadrants(empty: u64) -> u64 {
    let mut mask = 0u64;
    for &q in &QUADS {
        if (empty & q).count_ones() & 1 != 0 {
            mask |= q;
        }
    }
    mask
}

/// What every thread of one search shares.
#[derive(Clone, Copy)]
pub struct Shared<'a> {
    pub net: &'a Nnue,
    pub tt: &'a Tt,
    /// Set once the search is over; every thread then returns.
    pub stop: &'a AtomicBool,
    /// Milliseconds, any origin.
    pub clock: fn() -> f64,
    /// `clock()` at which every thread gives up.
    pub deadline: f64,
}

/// Share of the budget after which no new depth is started when the best move
/// is stable; extends up to [`UNSTABLE_SHARE`] if the best move just changed.
pub const SOFT_SHARE: f64 = 0.55;
pub const UNSTABLE_SHARE: f64 = 0.78;

/// Choose the strongest result among Lazy SMP threads and sum all node counts.
pub fn pick_best_result(results: &[SearchResult]) -> SearchResult {
    let total_nodes: u64 = results.iter().map(|r| r.nodes).sum();
    // Any thread that proved the exact score wins immediately.
    if let Some(&exact) = results.iter().find(|r| r.exact && r.best.is_some()) {
        return SearchResult { nodes: total_nodes, ..exact };
    }
    // Otherwise pick the deepest completed search; break ties by main thread
    // (index 0) if tied, or vote count among threads at the max depth.
    let max_depth = results.iter().filter(|r| r.best.is_some()).map(|r| r.depth).max().unwrap_or(0);
    let mut best = results[0];
    let mut best_votes = 0usize;
    for (idx, &r) in results.iter().enumerate() {
        if r.best.is_none() || r.depth < max_depth {
            continue;
        }
        let votes = results.iter().filter(|o| o.best == r.best && o.depth >= max_depth - 1).count();
        if best.depth < max_depth || votes > best_votes || (votes == best_votes && idx == 0) {
            best = r;
            best_votes = votes;
        }
    }
    SearchResult { nodes: total_nodes, ..best }
}

/// Search `(me, opp)` for `budget_ms` on `threads` OS threads (Lazy SMP:
/// every thread deepens on its own, sharing the table). Native only; the
/// browser drives [`Searcher`] from its own thread pool.
#[cfg(not(target_arch = "wasm32"))]
pub fn search_position(
    net: &Nnue,
    tt: &Tt,
    me: u64,
    opp: u64,
    budget_ms: f64,
    threads: usize,
    clock: fn() -> f64,
) -> SearchResult {
    tt.new_search();
    let stop = AtomicBool::new(false);
    let start = clock();
    let sh = Shared { net, tt, stop: &stop, clock, deadline: start + budget_ms };
    let limits = Limits {
        max_depth: 64,
        soft_deadline: start + budget_ms * SOFT_SHARE,
        unstable_deadline: start + budget_ms * UNSTABLE_SHARE,
    };
    let n_threads = threads.max(1);
    if n_threads == 1 {
        return Searcher::new(sh).think(me, opp, limits, 0);
    }
    std::thread::scope(|scope| {
        let helpers: Vec<_> = (1..n_threads)
            .map(|h| scope.spawn(move || Searcher::new(sh).think(me, opp, limits, h)))
            .collect();
        let main_res = Searcher::new(sh).think(me, opp, limits, 0);
        stop.store(true, Relaxed);
        let mut all = Vec::with_capacity(n_threads);
        all.push(main_res);
        for h in helpers {
            if let Ok(r) = h.join() {
                all.push(r);
            }
        }
        pick_best_result(&all)
    })
}

/// Search `(me, opp)` to `depth` on this thread, without a time limit (data
/// generation, tests).
pub fn search_depth(net: &Nnue, tt: &Tt, me: u64, opp: u64, depth: i32) -> SearchResult {
    search_depth_cfg(net, tt, me, opp, depth, true)
}

/// Search `(me, opp)` to `depth` without Multi-ProbCut (for unbiased MPC
/// calibration).
pub fn search_depth_raw(net: &Nnue, tt: &Tt, me: u64, opp: u64, depth: i32) -> SearchResult {
    search_depth_cfg(net, tt, me, opp, depth, false)
}

/// Solve `(me, opp)` for its exact final disc difference (`me - opp`, in
/// `[-64, 64]`) using WLD followed by zero-window binary search (MTD-bi).
/// Preserves existing `SEL_EXACT` entries in `tt` so sibling moves of one root
/// position share transpositions. Returns `(exact_diff, nodes)`.
pub fn solve_exact_diff(net: &Nnue, tt: &Tt, me: u64, opp: u64) -> (i32, u64) {
    let empties = (!(me | opp)).count_ones() as i32;
    if empties == 0 {
        return (disc_diff(me, opp), 1);
    }
    if moves(me, opp) == 0 {
        if moves(opp, me) == 0 {
            return (disc_diff(me, opp), 1);
        }
        let (d, n) = solve_exact_diff(net, tt, opp, me);
        return (-d, n);
    }
    if empties <= 10 {
        let r = search_depth(net, tt, me, opp, 64);
        let d = if r.score == 0 { 0 } else { disc_floor(r.score) };
        return (d, r.nodes);
    }
    tt.new_search();
    let stop = AtomicBool::new(false);
    let sh = Shared { net, tt, stop: &stop, clock: || 0., deadline: f64::INFINITY };
    let mut s = Searcher::new(sh);
    // Warm TT move ordering with a fast midgame pass and get a disc estimate.
    let seed_d = (empties - 8).clamp(4, 10);
    let seed = s.think(
        me,
        opp,
        Limits {
            max_depth: seed_d,
            soft_deadline: f64::INFINITY,
            unstable_deadline: f64::INFINITY,
        },
        0,
    );
    let est_d = ((f64::from(seed.score) / 1000.).tanh() * 24.).round() as i32;

    s.sh.net.refresh_ply(&mut s.acc, 0, me, opp);
    s.valid_ply = 0;
    let wld = s.search(me, opp, 0, empties, -1, 1);
    if wld == 0 {
        return (0, s.nodes);
    }
    let (mut lo, mut hi) =
        if wld > 0 { (disc_ceil(wld).max(1), 64) } else { (-64, disc_floor(wld).min(-1)) };
    let mut first = true;
    while lo < hi {
        let mid = if first && est_d > lo && est_d <= hi {
            first = false;
            est_d
        } else {
            first = false;
            lo + (hi - lo + 1) / 2
        };
        let beta = final_score(mid);
        let sc = s.search(me, opp, 0, empties, beta - 1, beta);
        if sc >= beta {
            lo = disc_ceil(sc).max(mid);
        } else {
            hi = disc_floor(sc).min(mid - 1);
        }
    }
    (lo, s.nodes)
}

/// Search `(me, opp)` up to a deterministic node budget (load-independent
/// fixed-compute search for distillation labelling and deep references).
pub fn search_nodes(net: &Nnue, tt: &Tt, me: u64, opp: u64, max_nodes: u64) -> SearchResult {
    search_nodes_with_checkpoint(net, tt, me, opp, u64::MAX, max_nodes).1
}

/// Like [`search_nodes`], and also captures a snapshot at the first completed
/// iteration where `nodes >= ckpt_nodes` (returns `(checkpoint, final)`).
pub fn search_nodes_with_checkpoint(
    net: &Nnue,
    tt: &Tt,
    me: u64,
    opp: u64,
    ckpt_nodes: u64,
    max_nodes: u64,
) -> (SearchResult, SearchResult) {
    tt.new_search();
    let stop = AtomicBool::new(false);
    let sh = Shared { net, tt, stop: &stop, clock: || 0., deadline: f64::INFINITY };
    let mut s = Searcher::new(sh);
    s.ckpt_nodes = ckpt_nodes;
    s.max_nodes = max_nodes.max(1);
    let final_res = s.think(
        me,
        opp,
        Limits { max_depth: 64, soft_deadline: f64::INFINITY, unstable_deadline: f64::INFINITY },
        0,
    );
    (s.ckpt_res.unwrap_or(final_res), final_res)
}

fn search_depth_cfg(
    net: &Nnue,
    tt: &Tt,
    me: u64,
    opp: u64,
    depth: i32,
    use_mpc: bool,
) -> SearchResult {
    tt.new_search();
    let stop = AtomicBool::new(false);
    let sh = Shared { net, tt, stop: &stop, clock: || 0., deadline: f64::INFINITY };
    let mut s = Searcher::new(sh);
    s.use_mpc = use_mpc;
    s.think(
        me,
        opp,
        Limits { max_depth: depth, soft_deadline: f64::INFINITY, unstable_deadline: f64::INFINITY },
        0,
    )
}

/// Limits of one thread's iterative deepening.
#[derive(Clone, Copy)]
pub struct Limits {
    pub max_depth: i32,
    /// `clock()` after which no new depth is started if the best move is stable.
    pub soft_deadline: f64,
    /// `clock()` after which no new depth is started even if the best move changed.
    pub unstable_deadline: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SearchResult {
    /// Best move (square).
    pub best: Option<u32>,
    pub score: i32,
    /// Deepest depth finished.
    pub depth: i32,
    pub nodes: u64,
    /// The score is the exact final disc difference (see [`final_score`]).
    pub exact: bool,
}

#[derive(Clone, Copy)]
enum AccOp {
    Pass,
    Play(u8, u64),
}

enum OrderOutcome {
    Moves(usize),
    Cutoff(i32, u8),
}

/// One thread's search state.
pub struct Searcher<'a> {
    sh: Shared<'a>,
    /// Accumulators by ply (square or pattern network).
    acc: AccStack,
    /// Pending move from `ply - 1` to `ply` for lazy accumulator updates.
    ops: [AccOp; MAX_PLY + 1],
    /// Highest ply whose accumulator in `acc` is up to date.
    valid_ply: usize,
    /// History heuristic by `(side_parity, square)`.
    history: [[i32; 64]; 2],
    /// Two killer moves per ply for non-exact interior nodes.
    killers: [[u8; 2]; MAX_PLY + 2],
    /// Helper thread index (0 = main thread), used for Lazy SMP diversity.
    helper: usize,
    use_mpc: bool,
    pub nodes: u64,
    max_nodes: u64,
    ckpt_nodes: u64,
    ckpt_res: Option<SearchResult>,
    next_check: u64,
    aborted: bool,
}

impl<'a> Searcher<'a> {
    pub fn new(sh: Shared<'a>) -> Self {
        Searcher {
            sh,
            acc: sh.net.new_stack(MAX_PLY + 2),
            ops: [AccOp::Pass; MAX_PLY + 1],
            valid_ply: 0,
            history: [[0; 64]; 2],
            killers: [[NO_MOVE; 2]; MAX_PLY + 2],
            helper: 0,
            use_mpc: true,
            nodes: 0,
            max_nodes: u64::MAX,
            ckpt_nodes: u64::MAX,
            ckpt_res: None,
            next_check: CHECK_EVERY,
            aborted: false,
        }
    }

    #[inline(always)]
    fn tick(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes >= self.next_check {
            self.next_check = self.nodes + CHECK_EVERY;
            if self.nodes >= self.max_nodes
                || self.sh.stop.load(Relaxed)
                || (self.sh.clock)() >= self.sh.deadline
            {
                self.sh.stop.store(true, Relaxed);
                self.aborted = true;
            }
        }
        self.aborted
    }

    /// Materialize accumulators up to `ply` on demand.
    #[inline]
    fn ensure_acc(&mut self, ply: usize) {
        while self.valid_ply < ply {
            let p = self.valid_ply;
            match self.ops[p + 1] {
                AccOp::Pass => self.sh.net.pass_ply(&mut self.acc, p),
                AccOp::Play(sq, f) => self.sh.net.play_ply(&mut self.acc, p, u32::from(sq), f),
            }
            self.valid_ply = p + 1;
        }
    }

    #[inline(always)]
    fn push_play(&mut self, ply: usize, sq: u8, f: u64) {
        self.ops[ply + 1] = AccOp::Play(sq, f);
        self.valid_ply = self.valid_ply.min(ply);
    }

    #[inline(always)]
    fn push_pass(&mut self, ply: usize) {
        self.ops[ply + 1] = AccOp::Pass;
        self.valid_ply = self.valid_ply.min(ply);
    }

    #[inline(always)]
    fn scaled(v: f32) -> i32 {
        ((v * 1000.).round() as i32).clamp(-(WIN - 1), WIN - 1)
    }

    #[inline]
    fn evaluate(&mut self, ply: usize) -> i32 {
        self.ensure_acc(ply);
        Self::scaled(self.sh.net.eval_ply(&self.acc, ply))
    }

    /// Order the remaining legal moves `mv` (TT move already excluded), checking
    /// for wipeouts and Enhanced Transposition Cutoffs (ETC) when `do_etc`.
    #[allow(clippy::too_many_arguments)]
    fn order_rest(
        &mut self,
        me: u64,
        opp: u64,
        mut mv: u64,
        ply: usize,
        depth: i32,
        beta: i32,
        exact: bool,
        use_net: bool,
        do_etc: bool,
        list: &mut [(i32, u8, u64); 32],
    ) -> OrderOutcome {
        let use_policy = use_net && self.sh.net.has_policy();
        let use_1ply = use_net && !self.sh.net.has_policy();
        let mut logits = [0.; 64];
        if use_policy {
            self.ensure_acc(ply);
            self.sh.net.policy_ply(&self.acc, ply, &mut logits);
        } else if use_1ply {
            self.ensure_acc(ply);
        }
        let empties = (!(me | opp)).count_ones() as i32;
        let odd = if exact { odd_quadrants(!(me | opp)) } else { 0 };
        let req_sel = if exact { SEL_EXACT } else { 0 };
        let k0 = self.killers[ply][0];
        let k1 = self.killers[ply][1];

        let mut n = 0;
        while mv != 0 {
            let sq = mv.trailing_zeros();
            mv &= mv - 1;
            let sq8 = sq as u8;
            let f = flips(me, opp, sq);
            let (nme, nopp) = play(me, opp, sq, f);
            let mut tt_bonus = 0i32;

            if nme == 0 {
                let s = final_score(nopp.count_ones() as i32);
                if s >= beta {
                    return OrderOutcome::Cutoff(s, sq8);
                }
                list[n] = (1_000_000 + s, sq8, f);
                n += 1;
                continue;
            }

            if do_etc && let Some(e) = self.sh.tt.probe(hash(nme, nopp)) {
                let child_d = depth - 1;
                let sufficient = e.depth > child_d || (e.depth == child_d && e.sel >= req_sel);
                if sufficient
                    && (e.bound == Bound::Exact || e.bound == Bound::Upper)
                    && -e.score >= beta
                {
                    return OrderOutcome::Cutoff(-e.score, sq8);
                }
                if e.depth >= child_d - 2 {
                    tt_bonus = match e.bound {
                        Bound::Exact => 4000,
                        Bound::Upper => 2000,
                        Bound::Lower => -4000,
                    };
                }
            }

            let key = if use_policy {
                (logits[sq as usize] * 1000.) as i32 + tt_bonus / 4
            } else if use_1ply && !exact {
                // Score each child by 1-ply incremental static evaluation
                // (scratch ply+1; `valid_ply` stays at `ply`).
                self.sh.net.play_ply(&mut self.acc, ply, sq, f);
                let s = -Self::scaled(self.sh.net.eval_ply(&self.acc, ply + 1));
                let killer_b = if sq8 == k0 {
                    240
                } else if sq8 == k1 {
                    140
                } else {
                    0
                };
                s * 4 + killer_b + self.history[ply & 1][sq as usize] / 64 + tt_bonus
            } else if exact {
                let mob = moves(nme, nopp).count_ones() as i32;
                let bit = 1u64 << sq;
                let mut score = -mob * 32
                    + if bit & odd != 0 { 24 } else { 0 }
                    + if bit & CORNERS != 0 { 16 } else { 0 }
                    + tt_bonus;
                if use_1ply && empties >= EXACT_EVAL_EMPTIES {
                    self.sh.net.play_ply(&mut self.acc, ply, sq, f);
                    let ev = -Self::scaled(self.sh.net.eval_ply(&self.acc, ply + 1));
                    score += ev / 32;
                }
                score
            } else {
                let killer_b = if sq8 == k0 {
                    40_000
                } else if sq8 == k1 {
                    30_000
                } else {
                    0
                };
                killer_b
                    + SQ_ORDER[sq as usize] * 16
                    + self.history[ply & 1][sq as usize]
                    + tt_bonus
            };
            list[n] = (key, sq8, f);
            n += 1;
        }
        if use_1ply {
            self.valid_ply = self.valid_ply.min(ply);
        }
        list[..n].sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
        OrderOutcome::Moves(n)
    }

    #[inline(always)]
    fn record_cutoff(&mut self, ply: usize, sq: u8, depth: i32, failed: &[u8]) {
        if self.killers[ply][0] != sq {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = sq;
        }
        let bonus = (depth * depth).min(400);
        let side = ply & 1;
        let h = &mut self.history[side][sq as usize];
        *h = (*h + bonus).min(16_384);
        for &fsq in failed {
            let fh = &mut self.history[side][fsq as usize];
            *fh = (*fh - bonus / 2).max(-16_384);
        }
        if self.history[side][sq as usize] >= 16_000 {
            for x in &mut self.history[side] {
                *x >>= 1;
            }
        }
    }

    /// Fail-soft negamax PVS. `ply` indexes the lazy accumulator stack.
    fn search(
        &mut self,
        me: u64,
        opp: u64,
        ply: usize,
        depth: i32,
        mut alpha: i32,
        beta: i32,
    ) -> i32 {
        if self.tick() {
            return 0;
        }
        let empties = (!(me | opp)).count_ones() as i32;
        if empties == 0 {
            return final_score(disc_diff(me, opp));
        }
        let exact = depth >= empties;
        let depth = depth.min(empties);
        if exact && empties <= SOLVER_EMPTIES {
            let d = self.solve(me, opp, empties, disc_floor(alpha), disc_ceil(beta), false);
            return final_score(d);
        }
        if depth <= 0 {
            let mv = moves(me, opp);
            if mv == 0 {
                if moves(opp, me) == 0 {
                    return final_score(disc_diff(me, opp));
                }
                self.push_pass(ply);
                return -self.evaluate(ply + 1);
            }
            return self.evaluate(ply);
        }

        let keep_acc = !exact || empties >= EXACT_EVAL_EMPTIES;
        let mv = moves(me, opp);
        if mv == 0 {
            if moves(opp, me) == 0 {
                return final_score(disc_diff(me, opp));
            }
            if keep_acc {
                self.push_pass(ply);
            }
            return -self.search(opp, me, ply + 1, depth, -beta, -alpha);
        }

        let key = hash(me, opp);
        let req_sel = if exact { SEL_EXACT } else { 0 };
        let mut tt_move = NO_MOVE;
        if let Some(e) = self.sh.tt.probe(key) {
            tt_move = e.mv;
            if e.depth > depth || (e.depth == depth && e.sel >= req_sel) {
                match e.bound {
                    Bound::Exact => return e.score,
                    Bound::Lower if e.score >= beta => return e.score,
                    Bound::Upper if e.score <= alpha => return e.score,
                    _ => {}
                }
            }
        }

        // Conservative stability cutoff in exact endgames (guaranteed exact),
        // guarded by disc count so `stable_discs` is skipped when impossible.
        if exact && empties >= 7 {
            let need_opp = (65 - disc_floor(alpha)) / 2;
            if opp.count_ones() as i32 >= need_opp {
                let opp_s = stable_discs(opp, me).count_ones() as i32;
                let upper = final_score(64 - 2 * opp_s);
                if upper <= alpha {
                    return upper;
                }
            }
            let need_me = (65 + disc_ceil(beta)) / 2;
            if me.count_ones() as i32 >= need_me {
                let my_s = stable_discs(me, opp).count_ones() as i32;
                let lower = final_score(2 * my_s - 64);
                if lower >= beta {
                    return lower;
                }
            }
        }

        let pv = beta - alpha > 1;

        // Multi-ProbCut (MPC) on zero-window non-exact nodes, calibrated on
        // same-parity depth pairs.
        if self.use_mpc && !pv && !exact && depth >= 3 && alpha.abs() < WIN - 1200 {
            if let Some(cut) = self.probcut(me, opp, ply, depth, alpha, beta) {
                return cut;
            }
            if self.aborted {
                return 0;
            }
        }

        let alpha0 = alpha;
        let mut best = -INF;
        let mut best_move = NO_MOVE;
        let mut searched = 0usize;
        let mut failed_moves = [0u8; 32];
        let mut n_failed = 0usize;

        // Stage 1: search the TT move first, avoiding move ordering on cut nodes.
        let mut rest_mv = mv;
        if tt_move < 64 && (mv >> tt_move) & 1 != 0 {
            rest_mv &= !(1u64 << tt_move);
            let f = flips(me, opp, u32::from(tt_move));
            let (nme, nopp) = play(me, opp, u32::from(tt_move), f);
            let score = if nme == 0 {
                final_score(nopp.count_ones() as i32)
            } else {
                if keep_acc {
                    self.push_play(ply, tt_move, f);
                }
                -self.search(nme, nopp, ply + 1, depth - 1, -beta, -alpha)
            };
            if self.aborted {
                return 0;
            }
            best = score;
            best_move = tt_move;
            searched = 1;
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    if !exact {
                        self.record_cutoff(ply, tt_move, depth, &[]);
                    }
                    self.sh.tt.store_sel(key, best, depth, Bound::Lower, best_move, req_sel);
                    return best;
                }
            } else {
                failed_moves[0] = tt_move;
                n_failed = 1;
            }
        }

        // Stage 2: order and search the remaining legal moves (with ETC).
        if rest_mv != 0 {
            let use_net = if exact {
                empties >= EXACT_EVAL_EMPTIES && !self.sh.net.has_policy()
            } else {
                let min_net_depth = if self.sh.net.has_policy() { POLICY_DEPTH } else { 3 };
                depth >= min_net_depth
            };
            let do_etc = if exact { empties >= 12 } else { depth >= 4 };
            let mut list = [(0, 0, 0); 32];
            let n = match self
                .order_rest(me, opp, rest_mv, ply, depth, beta, exact, use_net, do_etc, &mut list)
            {
                OrderOutcome::Cutoff(score, sq) => {
                    if !exact {
                        self.record_cutoff(ply, sq, depth, &failed_moves[..n_failed]);
                    }
                    self.sh.tt.store_sel(key, score, depth, Bound::Lower, sq, req_sel);
                    return score;
                }
                OrderOutcome::Moves(n) => n,
            };
            for &(_, sq, f) in &list[..n] {
                let (nme, nopp) = play(me, opp, u32::from(sq), f);
                let score = if nme == 0 {
                    final_score(nopp.count_ones() as i32)
                } else {
                    if keep_acc {
                        self.push_play(ply, sq, f);
                    }
                    if searched == 0 {
                        -self.search(nme, nopp, ply + 1, depth - 1, -beta, -alpha)
                    } else {
                        // Late Move Reduction on non-exact interior nodes.
                        let lmr_start = if pv { 3 } else { 2 } + (self.helper & 1);
                        let reduce = if !exact && depth >= 3 && searched >= lmr_start {
                            (1 + i32::from(depth >= 6 && searched >= 6)).min(depth - 2)
                        } else {
                            0
                        };
                        let mut s = -self.search(
                            nme,
                            nopp,
                            ply + 1,
                            depth - 1 - reduce,
                            -alpha - 1,
                            -alpha,
                        );
                        if reduce > 0 && s > alpha && !self.aborted {
                            s = -self.search(nme, nopp, ply + 1, depth - 1, -alpha - 1, -alpha);
                        }
                        if s > alpha && s < beta && !self.aborted {
                            s = -self.search(nme, nopp, ply + 1, depth - 1, -beta, -alpha);
                        }
                        s
                    }
                };
                if self.aborted {
                    return 0;
                }
                searched += 1;
                if score > best {
                    best = score;
                    best_move = sq;
                    if score > alpha {
                        alpha = score;
                        if alpha >= beta {
                            if !exact {
                                self.record_cutoff(ply, sq, depth, &failed_moves[..n_failed]);
                            }
                            break;
                        }
                    }
                }
                if n_failed < 32 {
                    failed_moves[n_failed] = sq;
                    n_failed += 1;
                }
            }
        }

        let bound = if best >= beta {
            Bound::Lower
        } else if best > alpha0 {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.sh.tt.store_sel(key, best, depth, bound, best_move, req_sel);
        best
    }

    /// Multi-ProbCut test for a zero-window non-exact node `(alpha, beta)`.
    /// Uses empirically calibrated `(d1, bias, margin)` pairs (`t ≈ 1.75 σ`).
    fn probcut(
        &mut self,
        me: u64,
        opp: u64,
        ply: usize,
        depth: i32,
        alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        let eval0 = self.evaluate(ply);
        // Pattern-NNUE logits have ~1.25× wider scale than the square network.
        let scale_num = if self.sh.net.has_policy() { 4 } else { 5 };
        let scale = |m: i32| m * scale_num / 4;
        // Depth 4: static eval vs depth 4 (sigma ≈ 375 / 515, b ≈ +109).
        if depth == 4 {
            let m = scale(660);
            let hi = (beta - 109 + m).min(WIN - 1);
            if eval0 >= hi {
                return Some(beta);
            }
            let lo = (alpha - 109 - m).max(-(WIN - 1));
            if eval0 <= lo {
                return Some(alpha);
            }
            return None;
        }

        // Shallow pairs (d1, bias, margin) in increasing cost order.
        let stages: &[(i32, i32, i32)] = match depth {
            3 => &[(1, -29, 400)],
            5 => &[(1, -93, 515)],
            6 => &[(2, 72, 420)],
            7 => &[(3, -96, 435)],
            8 => &[(2, 81, 520), (4, 54, 410)],
            9 => &[(3, -85, 520), (5, -75, 410)],
            _ => {
                let d_coarse = depth - 6;
                let d_fine = depth - 4;
                let b_coarse = if depth & 1 == 0 { 70 } else { -80 };
                let b_fine = if depth & 1 == 0 { 50 } else { -70 };
                for &(d1, bias, margin) in &[(d_coarse, b_coarse, 520), (d_fine, b_fine, 410)] {
                    if let Some(c) = self.probcut_stage(
                        me,
                        opp,
                        ply,
                        d1,
                        bias,
                        scale(margin),
                        eval0,
                        alpha,
                        beta,
                    ) {
                        return Some(c);
                    }
                    if self.aborted {
                        return None;
                    }
                }
                return None;
            }
        };
        for &(d1, bias, margin) in stages {
            if let Some(c) =
                self.probcut_stage(me, opp, ply, d1, bias, scale(margin), eval0, alpha, beta)
            {
                return Some(c);
            }
            if self.aborted {
                return None;
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn probcut_stage(
        &mut self,
        me: u64,
        opp: u64,
        ply: usize,
        d1: i32,
        bias: i32,
        margin: i32,
        eval0: i32,
        alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        // Use the cheap static eval to decide which bound is plausible.
        if eval0 >= beta - 250 {
            let hi = (beta - bias + margin).min(WIN - 1);
            if self.search(me, opp, ply, d1, hi - 1, hi) >= hi {
                return Some(beta);
            }
            if self.aborted {
                return None;
            }
        }
        if eval0 <= alpha + 250 {
            let lo = (alpha - bias - margin).max(-(WIN - 1));
            if self.search(me, opp, ply, d1, lo, lo + 1) <= lo {
                return Some(alpha);
            }
        }
        None
    }

    /// Exact final disc difference with 1 empty square left (`sq`).
    #[inline(always)]
    fn last1(&mut self, me: u64, opp: u64, sq: u32) -> i32 {
        self.nodes += 1;
        let diff = disc_diff(me, opp);
        let f = flips(me, opp, sq);
        if f != 0 {
            return diff + 1 + 2 * f.count_ones() as i32;
        }
        let fo = flips(opp, me, sq);
        if fo != 0 {
            return diff - 1 - 2 * fo.count_ones() as i32;
        }
        diff
    }

    /// Exact final disc difference with 2 empty squares left (`s0`, `s1`).
    #[inline]
    fn last2(&mut self, me: u64, opp: u64, mut alpha: i32, beta: i32, s0: u32, s1: u32) -> i32 {
        self.nodes += 1;
        let mut best = -65;
        let f0 = flips(me, opp, s0);
        if f0 != 0 {
            let (nme, nopp) = play(me, opp, s0, f0);
            let s = if nme == 0 { nopp.count_ones() as i32 } else { -self.last1(nme, nopp, s1) };
            if s >= beta {
                return s;
            }
            best = s;
            alpha = alpha.max(s);
        }
        let f1 = flips(me, opp, s1);
        if f1 != 0 {
            let (nme, nopp) = play(me, opp, s1, f1);
            let s = if nme == 0 { nopp.count_ones() as i32 } else { -self.last1(nme, nopp, s0) };
            if s > best {
                return s;
            }
            return best;
        }
        if best > -65 {
            return best;
        }
        // Pass: try opponent on s0 and s1.
        let mut opp_best = -65;
        let o0 = flips(opp, me, s0);
        if o0 != 0 {
            let (nme, nopp) = play(opp, me, s0, o0);
            let s = if nme == 0 { nopp.count_ones() as i32 } else { -self.last1(nme, nopp, s1) };
            if s >= -alpha {
                return -s;
            }
            opp_best = s;
        }
        let o1 = flips(opp, me, s1);
        if o1 != 0 {
            let (nme, nopp) = play(opp, me, s1, o1);
            let s = if nme == 0 { nopp.count_ones() as i32 } else { -self.last1(nme, nopp, s0) };
            if s > opp_best {
                opp_best = s;
            }
        }
        if opp_best > -65 { -opp_best } else { disc_diff(me, opp) }
    }

    /// Exact final disc difference with 3 empty squares left.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn last3(
        &mut self,
        me: u64,
        opp: u64,
        mut alpha: i32,
        beta: i32,
        s0: u32,
        s1: u32,
        s2: u32,
        passed: bool,
    ) -> i32 {
        self.nodes += 1;
        let mut best = -65;
        for (sq, a, b) in [(s0, s1, s2), (s1, s0, s2), (s2, s0, s1)] {
            let f = flips(me, opp, sq);
            if f != 0 {
                let (nme, nopp) = play(me, opp, sq, f);
                let s = if nme == 0 {
                    nopp.count_ones() as i32
                } else {
                    -self.last2(nme, nopp, -beta, -alpha, a, b)
                };
                if s > best {
                    best = s;
                    if s >= beta {
                        return s;
                    }
                    alpha = alpha.max(s);
                }
            }
        }
        if best > -65 {
            return best;
        }
        if passed {
            disc_diff(me, opp)
        } else {
            -self.last3(opp, me, -beta, -alpha, s0, s1, s2, true)
        }
    }

    /// Exact final disc difference with 4 empty squares left (parity ordered).
    #[inline]
    fn last4(&mut self, me: u64, opp: u64, mut alpha: i32, beta: i32, passed: bool) -> i32 {
        self.nodes += 1;
        let empty = !(me | opp);
        let odd = odd_quadrants(empty);
        let mut sqs = [0u32; 4];
        let mut n = 0;
        let mut hi = empty & odd;
        while hi != 0 {
            sqs[n] = hi.trailing_zeros();
            hi &= hi - 1;
            n += 1;
        }
        let mut lo = empty & !odd;
        while lo != 0 {
            sqs[n] = lo.trailing_zeros();
            lo &= lo - 1;
            n += 1;
        }
        let [s0, s1, s2, s3] = sqs;
        let mut best = -65;
        for (sq, a, b, c) in
            [(s0, s1, s2, s3), (s1, s0, s2, s3), (s2, s0, s1, s3), (s3, s0, s1, s2)]
        {
            let f = flips(me, opp, sq);
            if f != 0 {
                let (nme, nopp) = play(me, opp, sq, f);
                let s = if nme == 0 {
                    nopp.count_ones() as i32
                } else {
                    -self.last3(nme, nopp, -beta, -alpha, a, b, c, false)
                };
                if s > best {
                    best = s;
                    if s >= beta {
                        return s;
                    }
                    alpha = alpha.max(s);
                }
            }
        }
        if best > -65 {
            return best;
        }
        if passed { disc_diff(me, opp) } else { -self.last4(opp, me, -beta, -alpha, true) }
    }

    /// Exact final disc difference, fail-soft in `(alpha, beta)`, for
    /// `empties <= SOLVER_EMPTIES`.
    fn solve(
        &mut self,
        me: u64,
        opp: u64,
        empties: i32,
        mut alpha: i32,
        beta: i32,
        passed: bool,
    ) -> i32 {
        match empties {
            0 => return disc_diff(me, opp),
            1 => return self.last1(me, opp, (!(me | opp)).trailing_zeros()),
            2 => {
                let mut e = !(me | opp);
                let s0 = e.trailing_zeros();
                e &= e - 1;
                let s1 = e.trailing_zeros();
                return self.last2(me, opp, alpha, beta, s0, s1);
            }
            3 => {
                let mut e = !(me | opp);
                let s0 = e.trailing_zeros();
                e &= e - 1;
                let s1 = e.trailing_zeros();
                e &= e - 1;
                let s2 = e.trailing_zeros();
                return self.last3(me, opp, alpha, beta, s0, s1, s2, passed);
            }
            4 => return self.last4(me, opp, alpha, beta, passed),
            _ => {}
        }
        self.nodes += 1;
        let mv = moves(me, opp);
        if mv == 0 {
            if passed {
                return disc_diff(me, opp);
            }
            return -self.solve(opp, me, empties, -beta, -alpha, true);
        }
        // Parity order: try legal moves in odd-sized quadrants first.
        let odd = odd_quadrants(!(me | opp));
        let mut best = -65;
        for mut group in [mv & odd, mv & !odd] {
            while group != 0 {
                let sq = group.trailing_zeros();
                group &= group - 1;
                let (nme, nopp) = play(me, opp, sq, flips(me, opp, sq));
                let score = if nme == 0 {
                    nopp.count_ones() as i32
                } else {
                    -self.solve(nme, nopp, empties - 1, -beta, -alpha, false)
                };
                if score > best {
                    best = score;
                    if score >= beta {
                        return score;
                    }
                    alpha = alpha.max(score);
                }
            }
        }
        best
    }

    /// One root pass at `depth` in window `(alpha, beta)`. Moves the best move
    /// found to the front of `root`.
    fn root_window(
        &mut self,
        me: u64,
        opp: u64,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        root: &mut [(u8, u64)],
    ) -> (Option<(i32, u8)>, bool) {
        let empties = (!(me | opp)).count_ones() as i32;
        let exact = depth >= empties;
        let depth = depth.min(empties);
        let req_sel = if exact { SEL_EXACT } else { 0 };
        let keep_acc = !exact || empties >= EXACT_EVAL_EMPTIES;
        let alpha0 = alpha;
        let mut best: Option<(i32, u8, usize)> = None;
        for (i, &(sq, f)) in root.iter().enumerate() {
            let (nme, nopp) = play(me, opp, u32::from(sq), f);
            let score = if nme == 0 {
                final_score(nopp.count_ones() as i32)
            } else {
                if keep_acc {
                    self.push_play(0, sq, f);
                }
                if i == 0 {
                    -self.search(nme, nopp, 1, depth - 1, -beta, -alpha)
                } else {
                    let s = -self.search(nme, nopp, 1, depth - 1, -alpha - 1, -alpha);
                    if s > alpha && s < beta && !self.aborted {
                        -self.search(nme, nopp, 1, depth - 1, -beta, -alpha)
                    } else {
                        s
                    }
                }
            };
            if self.aborted {
                break;
            }
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, sq, i));
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        if let Some((score, sq, i)) = best {
            root[..=i].rotate_right(1);
            if !self.aborted && score > alpha0 && score < beta {
                self.sh.tt.store_sel(hash(me, opp), score, depth, Bound::Exact, sq, req_sel);
            }
        }
        // On abort, only report a move if we beat move 0 (i > 0) or no move
        // has been completed yet at an earlier depth.
        let report = if self.aborted {
            best.filter(|&(_, _, i)| i > 0).map(|(s, m, _)| (s, m))
        } else {
            best.map(|(s, m, _)| (s, m))
        };
        (report, !self.aborted)
    }

    /// One depth at the root using aspiration windows around `prev`.
    fn root(
        &mut self,
        me: u64,
        opp: u64,
        depth: i32,
        prev: Option<i32>,
        root: &mut [(u8, u64)],
    ) -> (Option<(i32, u8)>, bool) {
        let empties = (!(me | opp)).count_ones() as i32;
        let exact = depth >= empties;

        // Exact endgame: solve WLD (-1, +1) first so a timed search gets a
        // proven winning/drawing move quickly, then widen with narrow windows
        // for the exact margin.
        if exact && empties >= 10 {
            let (wld, ok) = self.root_window(me, opp, depth, -1, 1, root);
            if !ok {
                return (wld, false);
            }
            if let Some((s, m)) = wld {
                let (lo, hi) = if s > 0 {
                    (WIN, INF)
                } else if s < 0 {
                    (-INF, -WIN)
                } else {
                    return (Some((0, m)), true);
                };
                let (full, ok2) = self.root_window(me, opp, depth, lo, hi, root);
                return if ok2 { (full, true) } else { (Some((s, m)), false) };
            }
        }

        let (mut alpha, mut beta, mut delta) = match prev {
            Some(s) if !exact && depth >= 4 && s.abs() < WIN => {
                let d = 220;
                ((s - d).max(-INF), (s + d).min(INF), d)
            }
            _ => (-INF, INF, INF),
        };
        let mut last = None;
        loop {
            let (best, ok) = self.root_window(me, opp, depth, alpha, beta, root);
            if !ok {
                return (best.or(last), false);
            }
            let Some((score, sq)) = best else {
                return (None, true);
            };
            if score <= alpha && alpha > -INF {
                // Fail-low: `sq` is only an upper bound; do not overwrite `last`.
                delta = (delta * 3).min(INF);
                alpha = (score - delta).max(-INF);
            } else if score >= beta && beta < INF {
                // Fail-high: `sq` proved a genuine lower bound above `beta`.
                last = Some((score, sq));
                delta = (delta * 3).min(INF);
                beta = (score + delta).min(INF);
            } else {
                let req_sel = if exact { SEL_EXACT } else { 0 };
                self.sh.tt.store_sel(
                    hash(me, opp),
                    score,
                    depth.min(empties),
                    Bound::Exact,
                    sq,
                    req_sel,
                );
                return (Some((score, sq)), true);
            }
        }
    }

    /// Iterative deepening from the position; `helper` > 0 for the extra
    /// threads of a Lazy SMP search.
    pub fn think(&mut self, me: u64, opp: u64, limits: Limits, helper: usize) -> SearchResult {
        self.helper = helper;
        let mut result = SearchResult::default();
        let mv = moves(me, opp);
        if mv == 0 {
            return result;
        }
        self.sh.net.refresh_ply(&mut self.acc, 0, me, opp);
        self.valid_ply = 0;
        let empties = (!(me | opp)).count_ones() as i32;
        let mut root_list = [(0, 0, 0); 32];
        let mut root: Vec<(u8, u64)> =
            match self.order_rest(me, opp, mv, 0, 1, INF, false, true, false, &mut root_list) {
                OrderOutcome::Moves(n) => {
                    root_list[..n].iter().map(|&(_, sq, f)| (sq, f)).collect()
                }
                OrderOutcome::Cutoff(_, sq) => vec![(sq, flips(me, opp, u32::from(sq)))],
            };
        // Seed TT move at the front of `root` if available from the previous turn.
        if let Some(e) = self.sh.tt.probe(hash(me, opp))
            && let Some(pos) = root.iter().position(|&(sq, _)| sq == e.mv)
        {
            root[..=pos].rotate_right(1);
        }
        // Diversify helper threads' non-PV root ordering so Lazy SMP explores
        // distinct subtrees instead of duplicating the main thread.
        if helper > 0 && root.len() > 2 {
            let rot = helper % (root.len() - 1);
            root[1..].rotate_left(rot);
        }
        result.best = Some(u32::from(root[0].0));
        let max_depth = limits.max_depth.min(empties);

        // Near the end of the game, skip intermediate heuristic depths once we
        // have a shallow ordering pass and jump straight to exact solving.
        let mut depth =
            if empties <= 10 && max_depth >= empties { empties } else { 1 + (helper % 3) as i32 };
        let mut prev_score = None;
        let mut prev_best = result.best;
        while depth <= max_depth {
            // Helper threads skip selected depths (Stockfish Lazy SMP pattern)
            // to spread work across depths in the shared TT.
            if helper > 0
                && depth >= 3
                && depth < empties
                && (depth + helper as i32) % (2 + (helper as i32 % 3)) == 0
            {
                depth += 1;
                continue;
            }
            let (best, complete) = self.root(me, opp, depth, prev_score, &mut root);
            let mut changed = false;
            if let Some((score, sq)) = best {
                changed = prev_best != Some(u32::from(sq));
                result.best = Some(u32::from(sq));
                result.score = score;
                prev_score = Some(score);
                prev_best = result.best;
            }
            if !complete {
                break;
            }
            result.depth = depth;
            result.exact = depth >= empties;
            if self.ckpt_res.is_none() && self.nodes >= self.ckpt_nodes {
                self.ckpt_res = Some(SearchResult { nodes: self.nodes, ..result });
            }
            if result.exact {
                // Once any thread solves the position exactly, stop all helpers.
                self.sh.stop.store(true, Relaxed);
                break;
            }
            let next_depth = if max_depth >= empties && empties <= 22 && depth >= empties - 5 {
                empties
            } else {
                depth + 1
            };
            let stop_at = if changed || next_depth >= empties {
                limits.unstable_deadline
            } else {
                limits.soft_deadline
            };
            if helper == 0 && (self.sh.clock)() >= stop_at {
                break;
            }
            if helper == 0 && self.max_nodes < u64::MAX {
                let share =
                    if changed || next_depth >= empties { UNSTABLE_SHARE } else { SOFT_SHARE };
                if self.nodes as f64 >= self.max_nodes as f64 * share {
                    break;
                }
            }
            depth = next_depth;
        }
        result.nodes = self.nodes;
        result
    }
}
