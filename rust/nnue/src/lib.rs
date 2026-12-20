//! NueRev as an alpha-beta engine, the way NNUE is used in chess engines.
//!
//! - [`net`]: the network with its first layer kept as two accumulators that
//!   are updated move by move instead of recomputed;
//! - [`search`]: iterative deepening principal variation search with a
//!   transposition table, network move ordering and an exact endgame;
//! - [`tt`]: the transposition table, lock-free so that several threads can
//!   share it (Lazy SMP).
//!
//! Boards are `(me, opp)`: the discs of the side to move and of the other
//! side, bit `i` = row `i / 8`, column `i % 8`.

pub mod board;
pub mod net;
pub mod pattern;
pub mod search;
pub mod tt;

pub use net::AccStack;
pub use net::Nnue;
pub use search::Limits;
pub use search::SearchResult;
pub use search::Searcher;
pub use search::Shared;
#[cfg(not(target_arch = "wasm32"))]
pub use search::search_position;
pub use tt::Tt;
