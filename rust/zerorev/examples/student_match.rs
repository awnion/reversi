//! Round robin using the embedded browser weights and fixed MCTS budgets.
//!
//! `student_match <pairs> <simulations> <threads>`
use reversi_mcts::play_match_from;
use reversi_mcts::random_opening;
use reversi_zerorev::make_eval;

const USAGE: &str = "usage: student_match <pairs> <simulations> <threads> (all positive)";

fn main() {
    let parsed: Result<Vec<usize>, _> = std::env::args().skip(1).map(|a| a.parse()).collect();
    let Some([pairs, sims, threads]) = parsed
        .ok()
        .and_then(|n| <[usize; 3]>::try_from(n).ok())
        .filter(|n| n.iter().all(|&x| x > 0))
    else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    let sims = u32::try_from(sims).unwrap_or(u32::MAX);

    let names = ["nuerev", "int8rev", "champion", "zerorev6x48"];
    let nets = names.map(make_eval);
    for i in 0..names.len() {
        for j in i + 1..names.len() {
            let play = |id: usize| {
                let mut points = 0.;
                for seed in (id..pairs).step_by(threads) {
                    let (board, black) = random_opening(8, seed as u64);
                    let game = |a: usize, b: usize| {
                        play_match_from(board, black, nets[a].as_ref(), nets[b].as_ref(), sims)
                    };
                    points += 1. + (game(i, j) - game(j, i)) * 0.5;
                }
                points
            };
            let total: f32 = std::thread::scope(|scope| {
                let tasks: Vec<_> = (0..threads).map(|id| scope.spawn(move || play(id))).collect();
                tasks.into_iter().map(|t| t.join().unwrap()).sum()
            });
            println!("{} vs {} {total}/{}", names[i], names[j], 2 * pairs);
        }
    }
}
