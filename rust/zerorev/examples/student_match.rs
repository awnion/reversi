//! Round robin using the embedded browser weights and fixed MCTS budgets.
use reversi_mcts::play_match_from;
use reversi_mcts::random_opening;
use reversi_zerorev::make_eval;
fn main() {
    let names = ["nuerev", "int8rev", "champion", "zerorev6x48"];
    let nets = names.map(make_eval);
    let args: Vec<_> = std::env::args().collect();
    let pairs: usize = args[1].parse().unwrap();
    let sims: u32 = args[2].parse().unwrap();
    let threads: usize = args[3].parse().unwrap();
    assert!(pairs > 0 && sims > 0 && threads > 0);
    for i in 0..4 {
        for j in i + 1..4 {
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
