//! Batched matches between two networks: many games advance in lockstep, so
//! that their leaf evaluations reach a GPU as large batches.
//!
//! Each game is one half of a pair: a random opening played once with each
//! network as black. Each player searches its own tree, without noise, and
//! plays the most visited move (or, with [`MatchPool::with_temperature`],
//! samples the first moves from the visit counts); positions with at most
//! [`ENDGAME_SOLVE_EMPTIES`] empty squares are solved exactly, as in self-play.
//!
//! One round is [`MatchPool::collect`] → evaluate every request with the
//! network named next to it → [`MatchPool::apply`]. A game selects up
//! to `leaves_per_round` leaves per round, kept apart by virtual loss.

use reversi_minimax::board::Board;

use crate::batch::ENDGAME_SOLVE_EMPTIES;
use crate::endgame::solve;
use crate::game::SimpleRng;
use crate::game::random_opening;
use crate::game::sample_move_from_policy;
use crate::search::EvalRequest;
use crate::search::MctsSearch;

/// One game of a pair.
struct ArenaGame {
    pair: usize,
    /// Network 0 plays black.
    first_is_black: bool,
    board: Board,
    is_black: bool,
    search: Option<MctsSearch>,
    /// Simulations started for the current move (applied, in flight or
    /// terminal).
    started: u32,
    /// Points of network 0, once the game is over.
    result: Option<f32>,
    /// Moves played by the networks so far (forced and solved ones too).
    ply: u32,
    /// Moves below this ply are sampled from visits^(1/temperature).
    temperature_plies: u32,
    temperature: f32,
    rng: SimpleRng,
    /// Hash of the moves played, to count distinct games.
    moves_hash: u64,
}

impl ArenaGame {
    fn net_to_move(&self) -> u8 {
        u8::from(self.is_black != self.first_is_black)
    }

    /// Play forced passes, solved endgames and finished searches until the
    /// game needs a search (`true`) or is over (`false`).
    fn advance(&mut self, simulations: u32) -> bool {
        loop {
            if self.result.is_some() {
                return false;
            }
            if let Some(search) = &self.search {
                if self.started < simulations || search.in_flight() > 0 {
                    return true;
                }
                let m = if self.ply < self.temperature_plies && self.temperature > 0.0 {
                    let power = 1.0 / self.temperature;
                    // Relative to the most visited move, which stays at 1:
                    // at a low temperature the raw shares would all
                    // underflow to 0.
                    let target = search.policy_target();
                    let max = target.iter().fold(0.0f32, |a, &p| a.max(p));
                    let policy = target.map(|p| if max > 0.0 { (p / max).powf(power) } else { p });
                    let legal = self.board.legal_moves(self.is_black);
                    sample_move_from_policy(policy, legal, &mut self.rng)
                } else {
                    search.best_move()
                };
                let m = m.expect("a searched position has a move");
                self.search = None;
                self.play(m);
                continue;
            }
            let mut legal = self.board.legal_moves(self.is_black);
            if legal == 0 {
                self.is_black = !self.is_black;
                legal = self.board.legal_moves(self.is_black);
                if legal == 0 {
                    self.finish();
                    return false;
                }
            }
            let empties = 64 - (self.board.black | self.board.white).count_ones();
            if empties <= ENDGAME_SOLVE_EMPTIES {
                let (best, _) = solve(self.board, self.is_black);
                self.play(best.expect("the side to move has a move"));
                continue;
            }
            if legal.count_ones() == 1 {
                self.play(legal);
                continue;
            }
            self.search = Some(MctsSearch::new(self.board, self.is_black));
            self.started = 0;
        }
    }

    fn play(&mut self, m: u64) {
        self.board = self.board.apply_move(self.is_black, m);
        self.is_black = !self.is_black;
        self.ply += 1;
        self.moves_hash = (self.moves_hash ^ m).wrapping_mul(0x100000001B3).rotate_left(7);
    }

    fn finish(&mut self) {
        let (black, white) = (self.board.black.count_ones(), self.board.white.count_ones());
        let black_points = match black.cmp(&white) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 0.5,
        };
        self.result = Some(if self.first_is_black { black_points } else { 1.0 - black_points });
    }
}

/// Games of a match between network 0 and network 1.
pub struct MatchPool {
    games: Vec<ArenaGame>,
    simulations: u32,
    leaves_per_round: u32,
    /// Requests of the current round: `requests[i]` belongs to game
    /// `owners[i]` and is for network `nets[i]`.
    requests: Vec<EvalRequest>,
    owners: Vec<usize>,
    nets: Vec<u8>,
}

impl MatchPool {
    /// Both games of every pair in `pairs`; pair `p` starts from
    /// [`random_opening`]`(opening_plies, seed + p)`.
    pub fn new(
        pairs: std::ops::Range<usize>,
        opening_plies: u32,
        seed: u64,
        simulations: u32,
        leaves_per_round: u32,
    ) -> Self {
        let openings = pairs
            .map(|pair| (pair, random_opening(opening_plies, seed.wrapping_add(pair as u64))))
            .collect();
        Self::from_openings(openings, simulations, leaves_per_round)
    }

    /// Both games of every pair `(pair, (board, black_to_move))`.
    pub fn from_openings(
        openings: Vec<(usize, (Board, bool))>,
        simulations: u32,
        leaves_per_round: u32,
    ) -> Self {
        let mut games = Vec::with_capacity(2 * openings.len());
        for (pair, (board, is_black)) in openings {
            for first_is_black in [true, false] {
                games.push(ArenaGame {
                    pair,
                    first_is_black,
                    board,
                    is_black,
                    search: None,
                    started: 0,
                    result: None,
                    ply: 0,
                    temperature_plies: 0,
                    temperature: 0.0,
                    rng: SimpleRng::from_seed(0),
                    moves_hash: (board.black ^ board.white.rotate_left(32)) ^ u64::from(is_black),
                });
            }
        }
        MatchPool {
            games,
            simulations: simulations.max(1),
            leaves_per_round: leaves_per_round.max(1),
            requests: Vec::new(),
            owners: Vec::new(),
            nets: Vec::new(),
        }
    }

    /// Sample the first `plies` moves of every game from the root visit
    /// counts raised to 1/`temperature`, so that games from one opening
    /// differ; each game draws from its own stream of `seed`.
    pub fn with_temperature(mut self, temperature: f32, plies: u32, seed: u64) -> Self {
        for (i, game) in self.games.iter_mut().enumerate() {
            game.temperature = temperature;
            game.temperature_plies = plies;
            // Spread the seed first: `seed + k` must not reuse the streams of
            // `seed` shifted by a few games.
            let base = SimpleRng::from_seed(seed).next_u64();
            game.rng = SimpleRng::from_seed(base.wrapping_add(game.pair as u64 * 2 + i as u64 % 2));
        }
        self
    }

    /// Advance every game to its next evaluations and return them with the
    /// network for each; empty once every game is over.
    pub fn collect(&mut self) -> (&[EvalRequest], &[u8]) {
        assert!(self.requests.is_empty(), "collect() called twice without apply()");
        // A round can end up without requests (only terminal leaves) while
        // games go on; collect again then.
        while self.requests.is_empty() && !self.done() {
            self.collect_round();
        }
        (&self.requests, &self.nets)
    }

    fn collect_round(&mut self) {
        for (index, game) in self.games.iter_mut().enumerate() {
            // Terminal leaves need no evaluation: select again, a bounded
            // number of times so that a solved tree cannot spin forever.
            let mut tries = 4 * self.leaves_per_round;
            let mut selected = 0;
            while selected < self.leaves_per_round && tries > 0 && game.advance(self.simulations) {
                if game.started >= self.simulations {
                    break;
                }
                tries -= 1;
                let net = game.net_to_move();
                let search = game.search.as_mut().expect("advance() left a search");
                game.started += 1;
                if let Some(request) = search.select_leaf_shared() {
                    self.requests.push(request);
                    self.owners.push(index);
                    self.nets.push(net);
                    selected += 1;
                }
            }
        }
    }

    /// Evaluations for the last batch, in request order: 64 priors and one
    /// value per request, each from the network `collect` named.
    pub fn apply(&mut self, policies: &[f32], values: &[f32]) {
        assert_eq!(values.len(), self.requests.len(), "one value per request");
        assert_eq!(policies.len(), self.requests.len() * 64, "64 priors per request");
        for (i, (request, &owner)) in self.requests.iter().zip(&self.owners).enumerate() {
            let search = self.games[owner].search.as_mut().expect("a search awaits its leaf");
            search.apply_eval(request, &policies[i * 64..(i + 1) * 64], values[i]);
        }
        self.requests.clear();
        self.owners.clear();
        self.nets.clear();
    }

    /// Every game is over.
    pub fn done(&mut self) -> bool {
        let simulations = self.simulations;
        self.games.iter_mut().all(|game| !game.advance(simulations))
    }

    /// A hash of each game: its moves and which network played black. Two
    /// games are equal only if the same network played the same moves from
    /// the same opening; the colour-swapped half of a pair counts apart.
    pub fn game_hashes(&self) -> Vec<u64> {
        self.games.iter().map(|g| g.moves_hash ^ u64::from(g.first_is_black)).collect()
    }

    /// Points of network 0 per pair (0 to 2), for the pairs of this pool.
    pub fn pair_points(&self) -> Vec<(usize, f32)> {
        let mut points: Vec<(usize, f32)> = Vec::new();
        for game in &self.games {
            let p = game.result.unwrap_or(0.5);
            match points.last_mut() {
                Some((pair, total)) if *pair == game.pair => *total += p,
                _ => points.push((game.pair, p)),
            }
        }
        points
    }
}
