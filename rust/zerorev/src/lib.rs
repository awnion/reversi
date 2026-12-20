use reversi_mcts::EvalFn;
use reversi_mcts::MctsSearch;
use reversi_mcts::SharedSearch;
use reversi_mcts::batch::ENDGAME_SOLVE_EMPTIES;
use reversi_mcts::endgame::solve;
use reversi_minimax::board::Board;
use reversi_nn::AlphaZeroNet;
use reversi_nn::net::Int8Rev;
use reversi_nn::net::NueRev;
use reversi_nnue::Limits as NnueLimits;
use reversi_nnue::Nnue;
use reversi_nnue::SearchResult as NnueResult;
use reversi_nnue::Searcher as NnueSearcher;
use reversi_nnue::Shared as NnueShared;
use reversi_nnue::Tt as NnueTt;
use wasm_bindgen::prelude::*;

static CHAMPION_WEIGHTS: &[u8] = include_bytes!("../../../weights/zerorev/champion.bin");

/// Facts about the embedded champion, written by the trainer next to
/// `champion.bin` (run, date, loss, tournament win rate).
static CHAMPION_META: &str = include_str!("../../../weights/zerorev/champion.json");

/// Gladiator0: a selected earlier champion of the same architecture, kept as
/// an opponent of its own.
static GLADIATOR0_WEIGHTS: &[u8] = include_bytes!("../../../weights/gladiator0/gladiator0.bin");
static GLADIATOR0_META: &str = include_str!("../../../weights/gladiator0/gladiator0.json");

/// Ramo0: the same architecture, trained on another machine (run `ramo0`).
static RAMO0_WEIGHTS: &[u8] = include_bytes!("../../../weights/ramo0/champion.bin");
static RAMO0_META: &str = include_str!("../../../weights/ramo0/champion.json");

/// ZeroRev6x48: a 6-block, 48-channel network trained with supervision on
/// Ramo0's self-play positions (`python -m train.supervised`).
static ZEROREV6X48_WEIGHTS: &[u8] = include_bytes!("../../../weights/zerorev6x48/champion.bin");
static ZEROREV6X48_META: &str = include_str!("../../../weights/zerorev6x48/champion.json");

/// The embedded network called `network`: `"gladiator0"`, `"ramo0"`,
/// `"nuerev"` (alpha-beta NNUE weights), `"int8rev"`, `"zerorev6x48"`, or the
/// champion for any other name. Returns its weights and the facts about them.
fn network(network: &str) -> (&'static [u8], &'static str) {
    match network {
        "nuerev" => (
            include_bytes!("../../../weights/nnue/champion.bin"),
            include_str!("../../../weights/nnue/champion.json"),
        ),
        "int8rev" => (
            include_bytes!("../../../weights/int8rev/champion.bin"),
            include_str!("../../../weights/int8rev/champion.json"),
        ),
        "gladiator0" => (GLADIATOR0_WEIGHTS, GLADIATOR0_META),
        "ramo0" => (RAMO0_WEIGHTS, RAMO0_META),
        "zerorev6x48" => (ZEROREV6X48_WEIGHTS, ZEROREV6X48_META),
        _ => (CHAMPION_WEIGHTS, CHAMPION_META),
    }
}

/// JSON describing this build and the network called `network` (see
/// `ZeroRevBot::new`): `{"build_date": "...", "champion": {...}}`.
#[wasm_bindgen]
pub fn meta(network: &str) -> String {
    let build_date = option_env!("BUILD_DATE").unwrap_or("dev");
    let (_, meta) = self::network(network);
    format!(r#"{{"build_date":"{build_date}","champion":{}}}"#, meta.trim())
}

enum NnEval {
    Residual(AlphaZeroNet),
    Int8(Int8Rev),
    Nue(NueRev),
}

impl EvalFn for NnEval {
    fn evaluate(&self, board: Board, is_black: bool, legal: u64) -> ([f32; 64], f32) {
        let planes = || {
            let mut input = [0.; reversi_mcts::PLANES_LEN];
            reversi_mcts::write_position_planes(board, is_black, legal, &mut input);
            input
        };
        let (mut policy, value) = match self {
            Self::Residual(net) => return net.forward(&planes()),
            Self::Int8(net) => net.forward(&planes()),
            Self::Nue(net) if is_black => net.forward(board.black, board.white),
            Self::Nue(net) => net.forward(board.white, board.black),
        };
        // The students were trained with the illegal moves masked out of the
        // softmax and put most of the mass there; renormalise over the legal
        // moves, or the search would see priors summing to a few percent.
        mask_policy(&mut policy, legal);
        (policy, value)
    }
}

/// Zero the illegal moves and rescale the rest to sum to one (uniform if
/// nothing is left).
fn mask_policy(policy: &mut [f32; 64], legal: u64) {
    let mut sum = 0.;
    for (i, p) in policy.iter_mut().enumerate() {
        if (legal >> i) & 1 == 0 {
            *p = 0.;
        }
        sum += *p;
    }
    let n = legal.count_ones() as f32;
    for (i, p) in policy.iter_mut().enumerate() {
        if (legal >> i) & 1 != 0 {
            *p = if sum > 0. { *p / sum } else { 1. / n };
        }
    }
}

/// Use the same embedded MCTS evaluator in the native arena and browser.
pub fn make_eval(name: &str) -> Box<dyn EvalFn + Sync> {
    let net = match name {
        // Keep the distilled MCTS student weights for native MCTS benchmarks.
        "nuerev" => {
            NueRev::load(include_bytes!("../../../weights/nuerev/champion.bin")).map(NnEval::Nue)
        }
        "int8rev" => Int8Rev::load(network(name).0).map(NnEval::Int8),
        _ => AlphaZeroNet::load(network(name).0).map(NnEval::Residual),
    }
    .unwrap_or_else(|err| panic!("failed to load {name}: {err}"));
    Box::new(net)
}

/// When to stop a timed search.
#[derive(Clone, Copy)]
struct Limit {
    /// `Date.now()` milliseconds.
    started: f64,
    deadline: f64,
    /// Stop before the deadline once the move can no longer change.
    stop_when_settled: bool,
}

impl Limit {
    fn new(time_ms: f64, stop_when_settled: bool) -> Self {
        let started = js_sys::Date::now();
        Limit { started, deadline: started + time_ms, stop_when_settled }
    }
}

/// Simulate on this thread until the limit.
fn simulate_until(search: &SharedSearch, eval: &dyn EvalFn, limit: Limit) {
    loop {
        for _ in 0..4 {
            search.simulate(eval);
        }
        let now = js_sys::Date::now();
        if now >= limit.deadline {
            break;
        }
        if limit.stop_when_settled && search.settled(now - limit.started, limit.deadline - now) {
            break;
        }
    }
}

/// Search up to the limit on every thread of the pool, all working on the
/// same tree.
#[cfg(feature = "threads")]
fn run_mcts_timed(search: &SharedSearch, eval: &(dyn EvalFn + Sync), limit: Limit) {
    rayon::scope(|scope| {
        for _ in 0..rayon::current_num_threads() {
            scope.spawn(|_| simulate_until(search, eval, limit));
        }
    });
}

/// Search up to the limit on the calling thread.
#[cfg(not(feature = "threads"))]
fn run_mcts_timed(search: &SharedSearch, eval: &(dyn EvalFn + Sync), limit: Limit) {
    simulate_until(search, eval, limit);
}

/// Run the NNUE alpha-beta search up to `think_ms`, using Lazy SMP across all
/// pool threads when built with `threads`.
#[cfg(feature = "threads")]
fn run_nnue_timed(net: &Nnue, tt: &NnueTt, me: u64, opp: u64, think_ms: f64) -> NnueResult {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering::Relaxed;
    tt.new_search();
    let stop = AtomicBool::new(false);
    let start = js_sys::Date::now();
    let sh =
        NnueShared { net, tt, stop: &stop, clock: js_sys::Date::now, deadline: start + think_ms };
    let limits = NnueLimits {
        max_depth: 64,
        soft_deadline: start + think_ms * reversi_nnue::search::SOFT_SHARE,
        unstable_deadline: start + think_ms * reversi_nnue::search::UNSTABLE_SHARE,
    };
    let threads = rayon::current_num_threads().max(1);
    if threads == 1 {
        return NnueSearcher::new(sh).think(me, opp, limits, 0);
    }
    let results = Mutex::new(vec![NnueResult::default(); threads]);
    rayon::scope(|scope| {
        for h in 1..threads {
            let results = &results;
            scope.spawn(move |_| {
                let r = NnueSearcher::new(sh).think(me, opp, limits, h);
                results.lock().unwrap()[h] = r;
            });
        }
        let main_res = NnueSearcher::new(sh).think(me, opp, limits, 0);
        stop.store(true, Relaxed);
        results.lock().unwrap()[0] = main_res;
    });
    let all = results.into_inner().unwrap();
    reversi_nnue::search::pick_best_result(&all)
}

/// Single-threaded NNUE alpha-beta search up to `think_ms`.
#[cfg(not(feature = "threads"))]
fn run_nnue_timed(net: &Nnue, tt: &NnueTt, me: u64, opp: u64, think_ms: f64) -> NnueResult {
    use std::sync::atomic::AtomicBool;
    tt.new_search();
    let stop = AtomicBool::new(false);
    let start = js_sys::Date::now();
    let sh =
        NnueShared { net, tt, stop: &stop, clock: js_sys::Date::now, deadline: start + think_ms };
    let limits = NnueLimits {
        max_depth: 64,
        soft_deadline: start + think_ms * reversi_nnue::search::SOFT_SHARE,
        unstable_deadline: start + think_ms * reversi_nnue::search::UNSTABLE_SHARE,
    };
    NnueSearcher::new(sh).think(me, opp, limits, 0)
}

/// What the NNUE analysis knows about one legal move.
#[derive(Clone, Copy)]
struct MoveNote {
    sq: u8,
    /// For the side to move: a search score, or a `final_score` if `exact`.
    score: i32,
    /// The search reached the end of the game: the score is the result.
    exact: bool,
}

impl MoveNote {
    /// The final disc difference of an exact note.
    fn discs(self) -> i32 {
        (self.score - self.score.signum() * reversi_nnue::search::WIN) / 100
    }

    /// The expected result for the side to move, from −1 to +1.
    fn value(self) -> f32 {
        if self.exact { self.score.signum() as f32 } else { (self.score as f32 / 1000.0).tanh() }
    }

    /// Orders the moves: a won game first, a lost game last, a larger
    /// margin before a smaller one.
    fn rank(self) -> f32 {
        if self.exact { self.value() * 2.0 + self.discs() as f32 / 100.0 } else { self.value() }
    }
}

/// The NNUE analysis of one position, kept between calls. Every legal move
/// is searched to the same depth, one ply deeper in each round.
struct NnueAnalysis {
    me: u64,
    opp: u64,
    /// Depth of the last complete round (0: none yet).
    depth: i32,
    /// The moves after that round.
    notes: Vec<MoveNote>,
    /// The moves of the round in progress that are done.
    next: Vec<Option<MoveNote>>,
    nodes: u64,
}

impl NnueAnalysis {
    fn new(me: u64, opp: u64) -> Self {
        let mut legal = reversi_nnue::board::moves(me, opp);
        let mut notes = Vec::new();
        while legal != 0 {
            notes.push(MoveNote { sq: legal.trailing_zeros() as u8, score: 0, exact: false });
            legal &= legal - 1;
        }
        let next = vec![None; notes.len()];
        NnueAnalysis { me, opp, depth: 0, notes, next, nodes: 0 }
    }

    /// Every move is played out to the end of the game: nothing to add.
    fn complete(&self) -> bool {
        self.depth > 0 && self.notes.iter().all(|n| n.exact)
    }

    /// Search for up to `think_ms` more milliseconds. The first round has no
    /// time limit (it is one ply), so there is always a result.
    fn extend(&mut self, net: &Nnue, tt: &NnueTt, think_ms: f64) {
        let deadline = js_sys::Date::now() + think_ms;
        tt.new_search();
        while !self.complete() {
            let depth = (self.depth + 1).max(2);
            let limit = if self.depth == 0 { f64::INFINITY } else { deadline };
            // A move that is played out keeps its result.
            let mut todo = Vec::new();
            for (i, note) in self.notes.iter().enumerate() {
                if self.next[i].is_none() {
                    if note.exact { self.next[i] = Some(*note) } else { todo.push((i, note.sq)) }
                }
            }
            for (i, note, nodes) in nnue_round(net, tt, self.me, self.opp, &todo, depth, limit) {
                self.next[i] = note;
                self.nodes += nodes;
            }
            if self.next.iter().any(Option::is_none) {
                break;
            }
            self.notes = self.next.iter().flatten().copied().collect();
            self.next.fill(None);
            self.depth = depth;
            if js_sys::Date::now() >= deadline {
                break;
            }
        }
    }

    fn best(&self) -> Option<MoveNote> {
        self.notes.iter().copied().max_by(|a, b| a.rank().total_cmp(&b.rank()))
    }
}

/// The score of the move `sq` from a search `depth` plies deep, the move
/// included, and the nodes it took. `None`: the time ran out first.
fn nnue_move_note(
    net: &Nnue,
    tt: &NnueTt,
    me: u64,
    opp: u64,
    sq: u8,
    depth: i32,
    deadline: f64,
) -> (Option<MoveNote>, u64) {
    use reversi_nnue::board::flips;
    use reversi_nnue::board::moves;
    use reversi_nnue::board::play;
    let (nme, nopp) = play(me, opp, u32::from(sq), flips(me, opp, u32::from(sq)));
    // The side that moves next, and whether its score is the opponent's.
    let (side, other, sign) = if moves(nme, nopp) != 0 {
        (nme, nopp, -1)
    } else if moves(nopp, nme) != 0 {
        (nopp, nme, 1)
    } else {
        let diff = nopp.count_ones() as i32 - nme.count_ones() as i32;
        let score = reversi_nnue::search::final_score(diff);
        return (Some(MoveNote { sq, score, exact: true }), 1);
    };
    let empties = (!(side | other)).count_ones() as i32;
    let want = (depth - 1).clamp(1, empties);
    // Each search has its own flag: a search that solves its position sets it.
    let stop = std::sync::atomic::AtomicBool::new(false);
    let sh = NnueShared { net, tt, stop: &stop, clock: js_sys::Date::now, deadline };
    let limits = NnueLimits {
        max_depth: want,
        soft_deadline: f64::INFINITY,
        unstable_deadline: f64::INFINITY,
    };
    let result = NnueSearcher::new(sh).think(side, other, limits, 0);
    let note = (result.exact || result.depth >= want).then_some(MoveNote {
        sq,
        score: sign * result.score,
        exact: result.exact,
    });
    (note, result.nodes)
}

/// One round of the analysis: the moves `todo` (index, square), each on a
/// thread of the pool.
#[cfg(feature = "threads")]
fn nnue_round(
    net: &Nnue,
    tt: &NnueTt,
    me: u64,
    opp: u64,
    todo: &[(usize, u8)],
    depth: i32,
    deadline: f64,
) -> Vec<(usize, Option<MoveNote>, u64)> {
    let done = std::sync::Mutex::new(Vec::with_capacity(todo.len()));
    rayon::scope(|scope| {
        for &(i, sq) in todo {
            let done = &done;
            scope.spawn(move |_| {
                let (note, nodes) = nnue_move_note(net, tt, me, opp, sq, depth, deadline);
                if let Ok(mut done) = done.lock() {
                    done.push((i, note, nodes));
                }
            });
        }
    });
    done.into_inner().unwrap_or_default()
}

/// One round of the analysis: the moves `todo` (index, square) in turn.
#[cfg(not(feature = "threads"))]
fn nnue_round(
    net: &Nnue,
    tt: &NnueTt,
    me: u64,
    opp: u64,
    todo: &[(usize, u8)],
    depth: i32,
    deadline: f64,
) -> Vec<(usize, Option<MoveNote>, u64)> {
    let mut done = Vec::with_capacity(todo.len());
    for &(i, sq) in todo {
        if js_sys::Date::now() >= deadline {
            break;
        }
        let (note, nodes) = nnue_move_note(net, tt, me, opp, sq, depth, deadline);
        done.push((i, note, nodes));
    }
    done
}

/// Start the worker threads of the search; resolves once they are running.
#[cfg(feature = "threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

/// Number of threads the search runs on (1 in the single-threaded build).
#[wasm_bindgen]
pub fn search_threads() -> usize {
    #[cfg(feature = "threads")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "threads"))]
    {
        1
    }
}

/// An analysis stops growing its tree at this many nodes (a few hundred MB).
const ANALYSIS_MAX_NODES: usize = 4_000_000;
/// ... or at this many simulations. Near the end of a game most simulations
/// reach a finished position and add no node, so the tree would never reach
/// its node limit and the search would run forever learning nothing new.
const ANALYSIS_MAX_SIMULATIONS: u32 = 50_000_000;

/// The position under analysis and its search tree, kept between calls so
/// that each call carries on where the last one stopped.
struct Analysis {
    board: Board,
    is_black: bool,
    search: SharedSearch,
}

// One engine for each bot: boxing the large variant would only add an
// indirection.
#[allow(clippy::large_enum_variant)]
enum BotEngine {
    Mcts(Box<dyn EvalFn + Sync>),
    Nnue { net: Nnue, tt: NnueTt },
}

#[wasm_bindgen]
pub struct ZeroRevBot {
    engine: BotEngine,
    /// Simulations (or NNUE nodes) made by the most recent search.
    last_simulations: std::cell::Cell<u32>,
    last_value: std::cell::Cell<f32>,
    analysis: std::cell::RefCell<Option<Analysis>>,
    nnue_analysis: std::cell::RefCell<Option<NnueAnalysis>>,
    analysis_complete: std::cell::Cell<bool>,
}

#[wasm_bindgen]
impl ZeroRevBot {
    /// A bot playing with the embedded network called `network`:
    /// `"nuerev"` (alpha-beta NNUE), `"int8rev"`, `"gladiator0"`, `"ramo0"`,
    /// `"zerorev6x48"`, or the champion for any other name.
    #[wasm_bindgen(constructor)]
    pub fn new(network: &str) -> ZeroRevBot {
        let engine = if network == "nuerev" {
            let (weights, _) = self::network("nuerev");
            let net = Nnue::load(weights)
                .unwrap_or_else(|err| panic!("failed to load nuerev NNUE: {err}"));
            BotEngine::Nnue { net, tt: NnueTt::new(64) }
        } else {
            BotEngine::Mcts(make_eval(network))
        };
        ZeroRevBot {
            engine,
            last_simulations: std::cell::Cell::new(0),
            last_value: std::cell::Cell::new(0.0),
            analysis: std::cell::RefCell::new(None),
            nnue_analysis: std::cell::RefCell::new(None),
            analysis_complete: std::cell::Cell::new(false),
        }
    }

    /// Choose best move within `think_ms` milliseconds.
    /// Returns bit index (0–63) or -1 if no legal moves.
    pub fn choose_move(
        &self,
        bl: u32,
        bh: u32,
        wl: u32,
        wh: u32,
        is_black: bool,
        think_ms: f64,
    ) -> i32 {
        let black = (bh as u64) << 32 | bl as u64;
        let white = (wh as u64) << 32 | wl as u64;
        let board = Board::new(black, white);

        let legal = board.legal_moves(is_black);
        if legal == 0 {
            return -1;
        }
        // Nothing to think about.
        if legal.count_ones() == 1 {
            return legal.trailing_zeros() as i32;
        }

        match &self.engine {
            BotEngine::Nnue { net, tt } => {
                let (me, opp) = if is_black { (black, white) } else { (white, black) };
                let result = run_nnue_timed(net, tt, me, opp, think_ms);
                self.last_simulations.set(result.nodes.min(u64::from(u32::MAX)) as u32);
                result.best.map(|sq| sq as i32).unwrap_or(-1)
            }
            BotEngine::Mcts(eval) => {
                // The last moves are played exactly, and at once.
                if (!(black | white)).count_ones() <= ENDGAME_SOLVE_EMPTIES
                    && let (Some(best), _) = solve(board, is_black)
                {
                    self.last_simulations.set(0);
                    return best.trailing_zeros() as i32;
                }

                let search = SharedSearch::new(board, is_black);
                run_mcts_timed(&search, eval.as_ref(), Limit::new(think_ms, true));

                let tree = search.into_inner();
                self.last_simulations.set(tree.visits());
                tree.best_move().map(|m| m.trailing_zeros() as i32).unwrap_or(-1)
            }
        }
    }

    /// Simulations made by the most recent `choose_move`/`analyze_position`.
    pub fn last_simulations(&self) -> u32 {
        self.last_simulations.get()
    }

    /// The most recent `analyze_position`'s verdict for the side to move,
    /// from −1 (a loss) to +1 (a win).
    pub fn last_value(&self) -> f32 {
        self.last_value.get()
    }

    /// Whether the analysis of the current position has grown as far as it
    /// may; further calls return the same result.
    pub fn analysis_complete(&self) -> bool {
        self.analysis_complete.get()
    }

    /// The alpha-beta engine's opinion of every legal move after `think_ms`
    /// more milliseconds: `[depth, square, value, exact, square, …]`. The
    /// value is the expected result for the side to move, from −1 to +1, or
    /// the final disc difference when `exact` is 1. Empty for the bots that
    /// search by simulation, and for a position without a legal move.
    pub fn analyze_moves(
        &self,
        bl: u32,
        bh: u32,
        wl: u32,
        wh: u32,
        is_black: bool,
        think_ms: f64,
    ) -> js_sys::Float32Array {
        let black = (bh as u64) << 32 | bl as u64;
        let white = (wh as u64) << 32 | wl as u64;
        let BotEngine::Nnue { net, tt } = &self.engine else {
            return js_sys::Float32Array::new_with_length(0);
        };
        let (me, opp) = if is_black { (black, white) } else { (white, black) };
        let notes = self.analyze_nnue(net, tt, me, opp, think_ms);
        if notes.is_empty() {
            return js_sys::Float32Array::new_with_length(0);
        }
        let depth = self.nnue_analysis.borrow().as_ref().map_or(0, |a| a.depth);
        let mut out = vec![depth as f32];
        for note in notes {
            let value = if note.exact { note.discs() as f32 } else { note.value() };
            out.extend([f32::from(note.sq), value, f32::from(u8::from(note.exact))]);
        }
        js_sys::Float32Array::from(out.as_slice())
    }

    /// Search the position for `think_ms` more milliseconds and return the
    /// share of the search each square got (64 f32). Asked about the same
    /// position again, it carries on growing the same tree.
    pub fn analyze_position(
        &self,
        bl: u32,
        bh: u32,
        wl: u32,
        wh: u32,
        is_black: bool,
        think_ms: f64,
    ) -> js_sys::Float32Array {
        let black = (bh as u64) << 32 | bl as u64;
        let white = (wh as u64) << 32 | wl as u64;
        let board = Board::new(black, white);
        let legal = board.legal_moves(is_black);

        let eval = match &self.engine {
            BotEngine::Mcts(eval) => eval,
            BotEngine::Nnue { net, tt } => {
                // The chance to win after each move, in place of a share.
                let (me, opp) = if is_black { (black, white) } else { (white, black) };
                let mut policy = [0.0f32; 64];
                for note in self.analyze_nnue(net, tt, me, opp, think_ms) {
                    policy[note.sq as usize] = ((note.value() + 1.0) / 2.0).max(0.001);
                }
                return js_sys::Float32Array::from(policy.as_ref());
            }
        };

        let mut slot = self.analysis.borrow_mut();
        let analysis = match slot.take() {
            Some(a) if a.board == board && a.is_black == is_black => a,
            // A new position: a new tree; the old one is dropped.
            _ => Analysis { board, is_black, search: SharedSearch::new(board, is_black) },
        };
        let search = &analysis.search;
        let done = |tree: &MctsSearch| {
            tree.nodes() >= ANALYSIS_MAX_NODES || tree.visits() >= ANALYSIS_MAX_SIMULATIONS
        };
        if !search.with(done) {
            run_mcts_timed(search, eval.as_ref(), Limit::new(think_ms, false));
        }
        let (mut policy, visits, value, complete) = search
            .with(|tree| (tree.policy_target(), tree.visits(), tree.root_value(), done(tree)));
        *slot = Some(analysis);

        self.last_simulations.set(visits);
        self.last_value.set(value);
        self.analysis_complete.set(complete);
        for (i, r) in policy.iter_mut().enumerate() {
            if (legal >> i) & 1 == 0 {
                *r = 0.0;
            }
        }
        js_sys::Float32Array::from(policy.as_ref())
    }
}

impl ZeroRevBot {
    /// Carry the NNUE analysis of the position on for `think_ms` and return
    /// its moves. Asked about the same position again, it goes deeper.
    fn analyze_nnue(
        &self,
        net: &Nnue,
        tt: &NnueTt,
        me: u64,
        opp: u64,
        think_ms: f64,
    ) -> Vec<MoveNote> {
        let mut slot = self.nnue_analysis.borrow_mut();
        let mut analysis = match slot.take() {
            Some(a) if a.me == me && a.opp == opp => a,
            _ => NnueAnalysis::new(me, opp),
        };
        if !analysis.notes.is_empty() {
            analysis.extend(net, tt, think_ms);
        }
        let notes = analysis.notes.clone();
        self.last_simulations.set(analysis.nodes.min(u64::from(u32::MAX)) as u32);
        self.last_value.set(analysis.best().map_or(0.0, MoveNote::value));
        self.analysis_complete.set(analysis.notes.is_empty() || analysis.complete());
        *slot = Some(analysis);
        notes
    }
}

impl Default for ZeroRevBot {
    fn default() -> Self {
        Self::new("champion")
    }
}
