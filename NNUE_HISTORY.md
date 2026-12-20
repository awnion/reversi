# NNUE history

NueRev is the alpha-beta engine of this project (`rust/nnue/`). It uses an
NNUE network to evaluate a position. This document shows its progress,
version by version.

- The charts show the results. The tables with the full data are in
  [Data](#data), at the end.
- The opponents are the three MCTS bots: ZeroRev 4×32, ZeroRev 6×48, and
  NueRev with MCTS. NueRev with MCTS uses the v0 network of NueRev, but its
  search is MCTS.
- The text obeys the rules of ASD-STE100 (Simplified Technical English).

## Strength

![Elo of NueRev against each MCTS bot, by version](docs/nnue/charts/strength.svg)

Each version from v0 to v3 is stronger than the version before it. Version
v2 is the first version that is stronger than the same network with MCTS.
Version v3.1 has the second pattern network. Its results are equal to the
results of v3: the differences are smaller than the error of the
measurement. Version v4 is the version that the browser uses. It has the
best result against each MCTS bot.

![Share of points against each MCTS bot, by version](docs/nnue/charts/scoreboard.svg)

Version v3 gets 90 % of the points against ZeroRev 4×32. Version v3.1 gets
87 %. Version v4 gets 92 %, and 94 % against ZeroRev 6×48.
With 500 ms for each move, v4 gets 82 % against ZeroRev 4×32 and 74 % against
ZeroRev 6×48 (80 games each). More time helps the MCTS bots more.
Data: [Timed matches](#timed-matches).

## Games in the browser

![Discs at the end of each browser game](docs/nnue/charts/browser.svg)

Version v1 lost the two games against ZeroRev 4×32. Version v3 did not lose a
game. Data: [Browser games](#browser-games).

## Search

![Search depth, search speed and speed-up, by version](docs/nnue/charts/search.svg)

- Version v1 made the evaluation faster. The search became three times faster.
- Version v2 added Multi-ProbCut. The search became 4.5 plies deeper than v0.
- Version v3 has a larger network. Its search is slower than v2, but its
  evaluation is more accurate.
- Version v3.1 has the same search as v3.
- Version v4 has a faster engine. Its search is two times faster than v3.1,
  and it is the deepest.

Data: [Timed matches](#timed-matches) and [Micro-benchmarks](#micro-benchmarks).

## Network

![The 11 pattern groups of the v3 network](docs/nnue/charts/patterns.svg)

The v0 network reads each square independently. The v3 network reads groups
of squares, as the Edax engine does. An edge or a corner is one input, thus
the network sees its shape directly. Data: [Pattern groups](#pattern-groups).

![Evaluation error and cost of each network](docs/nnue/charts/eval.svg)

The pattern network has a smaller error than its teacher, ZeroRev 6×48. One
evaluation is also hundreds of times faster. Data: [Networks](#networks).

## Self-play training

Two runs train the 128-square network (v0 size) with alpha-beta self-play.
The first run starts from the NueRev weights. The second run starts from
random weights.

![Strength of the two self-play runs against training time](docs/nnue/charts/selfplay.svg)

The run with random weights gets to the level of the v0 network in
approximately 35 minutes. The v0 network learned from ZeroRev 6×48. The
random run did not use ZeroRev.

![Best-move accuracy and self-play speed for each generation](docs/nnue/charts/selfplay_detail.svg)

Data: [Self-play generations](#self-play-generations).

## Work on v4

Version v4 has a faster engine and a network in a new format. Each test in
this section compares one change with the engine or the network before it.
The tests ran on the training server. Data: [Tests for v4](#tests-for-v4).

### Candidate for the browser

![Elo of the candidate at each time and number of threads](docs/nnue/charts/candidate.svg)

- The candidate is the v4 engine with the pairwise network of width 48.
- Against the v3.1 engine with the v3.1 network, the candidate is stronger
  in all six conditions. At 1 000 ms, the default time in the browser, the
  gain is 35 Elo with 1 thread and 42 Elo with 8 threads.
- The network alone gives approximately 45 Elo at 100 ms, 35 Elo at 500 ms
  and 25 Elo at 1 000 ms. The gain decreases when the time increases.
- With 8 threads at 500 ms, the gain of the network alone is 13 Elo in 260
  games. The interval contains 0.
- Five PNN2 networks played 600 games each at 500 ms. This network and a
  variant of it with more weight decay got the best results. The two played
  300 games each at 1 000 ms, and the results are equal.
- On a laptop with 8 threads, the candidate got 5.5 of 8 points against the
  v3.1 engine at 100 ms, and 1 of 2 points at 500 ms. It got 8 of 10 points
  against ZeroRev 6×48. These matches are too short to give an interval.
- The size of the engine file for the browser increases from 6.0 MB to
  9.9 MB. With gzip compression it increases from 4.6 MB to 7.2 MB.

### Search

![Elo of each search change against the engine before it](docs/nnue/charts/search_tests.svg)

- The faster engine has faster board functions, an evaluation with integers
  only, and a transposition table with 4 entries in each slot.
- Two of its three builds got approximately 30 Elo more than the v3.1
  engine. The interval of one of them does not contain 0.
- The v4 engine is the result of these builds.
- The other search changes did not give a clear gain. The interval of each
  test contains 0.

### Networks

![Elo of each network against the v3.1 network](docs/nnue/charts/network_tests.svg)

- PNN1 is the network format of v3. More positions, other targets and more
  heads did not make a PNN1 network stronger than v3.1. A network that
  started from random weights and learned from 39 million positions is equal
  to v3.1, which learned from 16 million.
- PNN2 is a new format. It has 50 pattern instances in 12 groups, and
  16 inputs that describe the full board. At 100 ms, all PNN2 networks
  with 1 000 games are stronger than v3.1.
- "Pairwise" networks multiply pairs of values, as Stockfish does. Their
  evaluation is faster. The pairwise network with a width of 48 has a file
  size of 6.8 MB.
- The target of a network is a mix of the search score and the result of
  the game. "Search share" is the part of the search score in this mix.
- A test with 200 games is not sufficient to select a network. One network
  had +58 Elo after 200 games and +23 Elo after 1 000 games.

![Correct winner on exact positions against Elo](docs/nnue/charts/exact.svg)

The solver gave the exact result of 60 000 positions. The v3.1 network
finds the winner in 91.98 % of them. The best PNN1 network finds 92.35 %,
and the best PNN2 network finds 93.21 %. The small gain of the PNN1 networks
on this set did not give more points in matches.
Data: [Positions with exact results](#positions-with-exact-results).

### Quality of play

Elo against an older version does not show how good the moves are. These
tests use only the engine and the solver of this project.
Data: [Quality of play tests](#quality-of-play-tests).

![Elo of the candidate with other times, and of three changes at 2 000 ms](docs/nnue/charts/skill_time.svg)

- The candidate played against itself with different times, on 1 thread.
  With 2 000 ms it is 42 Elo stronger than with 500 ms.
- With a transposition table of 16 MB, 4 000 ms and 8 000 ms are not clearly
  stronger than 2 000 ms. A search of 8 000 ms visits 20 million positions,
  and this table cannot hold them.
- With a table of 64 MB, the size in the browser, 8 000 ms is 38 Elo
  stronger than 2 000 ms. Thus the table size was the limit, and more time
  gives more strength.
- All matches on 1 thread before this test had a table of 16 MB. At
  2 000 ms the test found no difference in strength between the two table
  sizes, thus these matches stay valid.
- On 8 threads at 1 000 ms, the test found no difference in strength
  between a table of 256 MB and a table of 64 MB. The browser keeps 64 MB.
- New tests have 100 games at 2 000 ms. Such a test shows only a gain of
  approximately 30 Elo or more. A smaller gain is not a reason for a change.
- Three changes had no clear gain at 2 000 ms: a faster exact search with an
  earlier start, a larger part of the time for each move, and generation 3
  of the generation loop.
- Six sets of new Multi-ProbCut parameters played 200 games each at 500 ms.
  The results are between −17 and +17 Elo. No set had a clear gain.

![Discs lost for each move near the end of the game](docs/nnue/charts/move_loss.svg)

- The solver gave the exact value of each move in 300 positions from games,
  with 20, 22 and 24 empty squares. Then the engine selected a move in a
  fixed time.
- When the engine completes its exact search in the time, its move loses no
  discs. This was true for all such positions.
- With 24 empty squares the engine completes the exact search in 2 000 ms
  for only 7 % of the positions. The mean loss is 0.6 to 0.8 discs for each
  move, and 81 % to 86 % of the moves are the best move.
- No move changed the result of the game in these 300 positions.
- The solver is too slow to give exact values for positions with 26 empty
  squares or more. Thus this test does not show the quality of the moves in
  the opening and in the middle of the game.

### Open points

- The gain of the PNN2 network decreases when the search is deeper. New
  Multi-ProbCut parameters did not change this.
- The generation loop gives each position a value from a search of depth 8.
  The engine in the browser searches to depth 15 or more, thus it searches
  deeper than its teacher. Generation 3 of the loop is not stronger than the
  candidate.
- The work on new networks stopped on 2026-12-20. The generation loop
  stopped after generation 5. A test with values from a deeper search
  (1.4 million positions for each value) stopped during the calculation of
  the values, with 210 000 of 570 000 positions done. No network learned
  from these values, thus the test has no result.
- A network with a second layer of 64 has the same result on positions with
  exact results. Its test at 500 ms is not done.

## Versions

### v0: first engine

- Network: the NueRev weights. 128 inputs, 70 081 parameters, 32-bit
  floating-point numbers.
- Search: iterative deepening with principal variation search.
- The transposition table has a size of 16 MB.
- The policy output of the network puts the moves in order.
- The engine solves the position exactly when 6 or fewer squares are empty.
- Result: stronger than the two ZeroRev bots at 100 ms for each move, but
  weaker than the same network with MCTS.

### v1: fast evaluation

- The network uses 16-bit integers and SIMD instructions. One evaluation
  decreased from 2 980 ns to 823 ns.
- The engine calculates the inputs of the network only when it evaluates a
  position.
- The search tries the move from the transposition table first. Then it asks
  the network for the order of the other moves.
- The search has aspiration windows and late move reductions.
- The exact solver has special functions for the last 4 empty squares. It
  finds the winner first, then the score.

### v2: Multi-ProbCut

- Multi-ProbCut: a shallow search estimates the result of a deep search.
  The engine does not search a move when the estimate is far outside the
  search window. A set of 180 positions gave the parameters.
- The exact solver counts stable discs. Stable discs give a limit for the
  score, thus the solver stops earlier.
- Threads: each helper thread starts at a different depth and with a
  different first move.
- The transposition table has a size of 64 MB.
- The engine uses more time when the best move changes.

### v3: pattern network

- Inputs: 46 pattern instances in 11 groups, with 61 389 different states.
- Outputs: 8 heads. The number of discs on the board selects the head.
- Training data: 16 million positions. 8 million are from the self-play of
  ZeroRev 6×48. 8 million are from the dataset of the teacher.
- 15 % of the self-play games start from the standard position.
- The weights are 8-bit integers. The file has a size of 3.1 MB.
- The search evaluates each move one ply deep to put the moves in order.

### v3.1: second pattern network

- The engine is the same as v3. Only the network is different.
- The network is the second w48 network (`pnnue-v2-w48`). The engine uses
  only its value output. The browser used this network before v4.
- Its error is smaller than the error of the first network: 0.3260 against
  0.3303. After the conversion to 8-bit integers, the error is 0.3268. For
  the first network it was 0.3424.
- At 100 ms for each move, the smaller error did not give more points. The
  results of v3 and v3.1 are equal within the error of the measurement.

### v4: faster engine, PNN2 network

- Engine: faster board functions, an evaluation with integers only, and a
  transposition table with 4 entries in each slot. The search is two times
  faster than v3.1 with the same network.
- With many threads, the engine uses the result of the thread that searched
  the deepest.
- Network: the PNN2 format. The engine reads PNN1 files also.
- Inputs: 50 pattern instances in 12 groups, with 143 766 different states.
  The corner group of 2×5 squares replaces the group of 2×4 squares. A
  triangle of 10 squares is new. 16 more inputs describe the full board: the
  number of moves, the number of discs and the parity.
- The network multiplies pairs of values ("pairwise"). The width is 48. The
  outputs are 8 heads, as in v3.
- Training data: 48.6 million positions. 23.9 million are from ZeroRev 6×48
  and from the dataset of the teacher. 24.7 million are from alpha-beta
  self-play with the v3.1 network and its successors. The solver gave the
  exact result for 17 % of the alpha-beta positions.
- The file has a size of 6.8 MB.
- A new tool measures a network on positions with exact results.
- The browser uses this network. See
  [Candidate for the browser](#candidate-for-the-browser).

## Data

### Timed matches

- Program: `cargo run --release -p reversi_zerorev --example timed_match`.
- Each match uses random openings of 8 plies. Each opening is played two
  times, one time with each colour.
- All matches use 1 thread.
- The raw records are in [docs/nnue/results.jsonl](docs/nnue/results.jsonl).
- The date of a v4 record is the time when its set of matches ended.

<!-- auto:matches -->
| Version | Player | ms | Opponent | Games | Points | Elo [95 %] | Depth | Speed |
|---|---|---:|---|---:|---:|---|---:|---:|
| v0 baseline | NueRev v0 network, alpha-beta | 100 | ZeroRev 4×32, MCTS | 200 | 61.0 % | +78 [+38, +119] | 7.9 | 511 k positions/s |
| v0 baseline | NueRev v0 network, alpha-beta | 100 | ZeroRev 6×48, MCTS | 200 | 57.8 % | +54 [+14, +96] | 7.9 | 510 k positions/s |
| v0 baseline | NueRev v0 network, alpha-beta | 100 | NueRev v0 network, MCTS | 200 | 32.2 % | −129 [−171, −90] | 8.0 | 512 k positions/s |
| v0 baseline | NueRev v0 network, alpha-beta | 500 | ZeroRev 4×32, MCTS | 80 | 58.1 % | +57 [0, +117] | 9.4 | 523 k positions/s |
| v0 baseline | NueRev v0 network, alpha-beta | 500 | ZeroRev 6×48, MCTS | 80 | 50.6 % | +4 [−50, +59] | 9.3 | 521 k positions/s |
| v0 baseline | NueRev v0 network, alpha-beta | 500 | NueRev v0 network, MCTS | 80 | 31.2 % | −137 [−204, −79] | 9.5 | 521 k positions/s |
| NueRev MCTS, masked policy | NueRev v0 network, MCTS | 100 | ZeroRev 4×32, MCTS | 200 | 78.8 % | +228 [+183, +280] |  | 8401 simulations/move |
| NueRev MCTS, masked policy | NueRev v0 network, MCTS | 100 | ZeroRev 6×48, MCTS | 200 | 80.2 % | +244 [+197, +300] |  | 7960 simulations/move |
| v1 i16+LMR+fast-eg | NueRev v0 network, alpha-beta | 100 | ZeroRev 4×32, MCTS | 200 | 74.2 % | +184 [+140, +235] | 9.9 | 1504 k positions/s |
| v1 i16+LMR+fast-eg | NueRev v0 network, alpha-beta | 100 | ZeroRev 6×48, MCTS | 200 | 68.2 % | +133 [+94, +176] | 10.1 | 1651 k positions/s |
| v1 i16+LMR+fast-eg | NueRev v0 network, alpha-beta | 100 | NueRev v0 network, MCTS | 200 | 45.2 % | −33 [−71, +4] | 10.2 | 1544 k positions/s |
| v2 +MPC+stab+SMP | NueRev v0 network, alpha-beta | 100 | ZeroRev 4×32, MCTS | 200 | 81.5 % | +258 [+210, +315] | 12.4 | 2491 k positions/s |
| v2 +MPC+stab+SMP | NueRev v0 network, alpha-beta | 100 | ZeroRev 6×48, MCTS | 200 | 81.0 % | +252 [+203, +312] | 12.4 | 2469 k positions/s |
| v2 +MPC+stab+SMP | NueRev v0 network, alpha-beta | 100 | NueRev v0 network, MCTS | 200 | 62.7 % | +91 [+56, +127] | 12.5 | 2235 k positions/s |
| v3 Pattern-NNUE w48 | Pattern w48, alpha-beta | 100 | ZeroRev 4×32, MCTS | 200 | 90.0 % | +382 [+317, +474] | 11.7 | 1973 k positions/s |
| v3 Pattern-NNUE w48 | Pattern w48, alpha-beta | 100 | ZeroRev 6×48, MCTS | 200 | 88.2 % | +350 [+288, +437] | 11.8 | 1883 k positions/s |
| v3 Pattern-NNUE w48 | Pattern w48, alpha-beta | 100 | NueRev v0 network, MCTS | 200 | 70.5 % | +151 [+112, +195] | 11.8 | 1773 k positions/s |
| v3.1 Pattern-NNUE w48, second network | Pattern w48 v2, alpha-beta | 100 | ZeroRev 4×32, MCTS | 200 | 87.0 % | +330 [+272, +408] | 11.9 | 2178 k positions/s |
| v3.1 Pattern-NNUE w48, second network | Pattern w48 v2, alpha-beta | 100 | ZeroRev 6×48, MCTS | 200 | 86.5 % | +323 [+266, +397] | 11.9 | 2137 k positions/s |
| v3.1 Pattern-NNUE w48, second network | Pattern w48 v2, alpha-beta | 100 | NueRev v0 network, MCTS | 200 | 71.5 % | +160 [+121, +203] | 11.9 | 1920 k positions/s |
| v4 PNN2 network, pairwise w48 | PNN2 pairwise w48, alpha-beta | 100 | ZeroRev 4×32, MCTS | 200 | 92.2 % | +430 [+361, +536] | 12.7 | 4736 k positions/s |
| v4 PNN2 network, pairwise w48 | PNN2 pairwise w48, alpha-beta | 100 | ZeroRev 6×48, MCTS | 200 | 94.0 % | +478 [+401, +607] | 12.6 | 4852 k positions/s |
| v4 PNN2 network, pairwise w48 | PNN2 pairwise w48, alpha-beta | 100 | NueRev v0 network, MCTS | 200 | 75.8 % | +198 [+154, +249] | 12.6 | 4154 k positions/s |
| v4 PNN2 network, pairwise w48 | PNN2 pairwise w48, alpha-beta | 500 | ZeroRev 4×32, MCTS | 80 | 81.9 % | +262 [+188, +365] | 15.1 | 4792 k positions/s |
| v4 PNN2 network, pairwise w48 | PNN2 pairwise w48, alpha-beta | 500 | ZeroRev 6×48, MCTS | 80 | 73.8 % | +180 [+116, +256] | 15.2 | 4937 k positions/s |
| v4 PNN2 network, pairwise w48 | PNN2 pairwise w48, alpha-beta | 500 | NueRev v0 network, MCTS | 80 | 72.5 % | +168 [+108, +240] | 15.1 | 4450 k positions/s |
<!-- /auto:matches -->

### Tests for v4

- Machine: the training server, 48 cores. Each engine uses 1 thread unless
  the table shows a different number. 8 to 20 games run at the same time.
- The rows with the name "Laptop" ran on a laptop with 8 fast cores. One
  game ran at a time, and each engine used 8 threads.
- A match with a small number of games and one result has no interval.
- The program and the openings are the same as in
  [Timed matches](#timed-matches).
- A test with more than 200 games is the sum of two matches with different
  openings.
- The raw records are in
  [docs/nnue/experiments.jsonl](docs/nnue/experiments.jsonl).

<!-- auto:tests -->
| Test | Change | Opponent | ms | Threads | Games | Points | Elo [95 %] | Depth | Opponent depth |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| Engine | Build 1 | v3.1 engine, same network | 100 | 1 | 200 | 54.5 % | +31 [−4, +68] | 12.5 | 11.9 |
| Engine | Build 3 | v3.1 engine, same network | 100 | 1 | 200 | 54.0 % | +28 [+1, +55] | 12.7 | 12.0 |
| Engine | Build 2 | v3.1 engine, same network | 100 | 1 | 200 | 50.5 % | +4 [−19, +26] | 12.8 | 11.9 |
| Search | More time for each move (0.72 / 0.90) | v4 engine, same network | 100 | 1 | 200 | 52.8 % | +19 [−7, +46] | 12.7 | 12.6 |
| Search | Network move order from depth 4, time 0.75 / 0.92 | v4 engine, same network | 100 | 1 | 200 | 52.5 % | +17 [−7, +42] | 12.9 | 12.5 |
| Search | Selective win/loss search, earlier exact search | v4 engine, same network | 100 | 1 | 200 | 52.5 % | +17 [−9, +44] | 13.2 | 12.7 |
| Search | Multi-ProbCut in 4 phases, 1.45 σ | v4 engine, same network | 100 | 1 | 200 | 51.5 % | +10 [−19, +40] | 13.6 | 12.6 |
| Search | Multi-ProbCut in 4 phases, 1.80 σ | v4 engine, same network | 100 | 1 | 200 | 50.2 % | +2 [−27, +30] | 13.1 | 12.6 |
| Search | Multi-ProbCut in 4 phases, 2.20 σ | v4 engine, same network | 100 | 1 | 200 | 47.8 % | −16 [−42, +11] | 12.6 | 12.6 |
| PNN1 network | Fine-tune, 6M positions, search share 0.50 | v3.1 network, same search | 100 | 1 | 200 | 51.7 % | +12 [−11, +36] | 13.2 | 13.1 |
| PNN1 network | Fine-tune, 6M positions, search share 0.25 | v3.1 network, same search | 100 | 1 | 1200 | 51.1 % | +8 [−3, +18] | 12.8 | 12.7 |
| PNN1 network | Fine-tune, 10M positions, search share 0.15 | v3.1 network, same search | 100 | 1 | 200 | 51.0 % | +7 [−17, +31] | 13.2 | 13.1 |
| PNN1 network | Fine-tune, 6M positions, search share 0.65 | v3.1 network, same search | 100 | 1 | 200 | 50.7 % | +5 [−22, +32] | 13.1 | 13.0 |
| PNN1 network | Fine-tune, 6M positions, search share 0.75, cross-entropy | v3.1 network, same search | 100 | 1 | 200 | 50.7 % | +5 [−21, +32] | 13.3 | 13.2 |
| PNN1 network | Random start, 24M MCTS positions | v3.1 network, same search | 100 | 1 | 200 | 50.7 % | +5 [−20, +30] | 13.1 | 13.0 |
| PNN1 network | Random start, 39M positions | v3.1 network, same search | 100 | 1 | 200 | 50.7 % | +5 [−26, +36] | 12.5 | 12.6 |
| PNN1 network | Soft win/loss target, 30 heads | v3.1 network, same search | 100 | 1 | 1200 | 50.5 % | +4 [−8, +16] | 12.2 | 12.5 |
| PNN1 network | Disc-difference target, 30 heads | v3.1 network, same search | 100 | 1 | 200 | 50.5 % | +4 [−29, +36] | 12.8 | 12.8 |
| PNN1 network | Disc-difference target, 8 heads | v3.1 network, same search | 100 | 1 | 200 | 50.5 % | +4 [−22, +29] | 12.7 | 12.7 |
| PNN1 network | Fine-tune, 10M positions, search share 0.25, cross-entropy | v3.1 network, same search | 100 | 1 | 200 | 50.2 % | +2 [−20, +23] | 13.2 | 13.1 |
| PNN1 network | Fine-tune, 6M positions, search share 0.65, cross-entropy | v3.1 network, same search | 100 | 1 | 200 | 50.0 % | 0 [−25, +25] | 13.1 | 13.0 |
| PNN1 network | Width 32, 6M positions | v3.1 network, same search | 100 | 1 | 200 | 49.0 % | −7 [−35, +21] | 13.2 | 13.0 |
| PNN1 network | Fine-tune, 10M positions, game result only | v3.1 network, same search | 100 | 1 | 200 | 48.2 % | −12 [−38, +14] | 13.2 | 13.0 |
| PNN1 network | Generation loop, generation 1 | v3.1 network, same search | 100 | 1 | 200 | 47.2 % | −19 [−46, +7] | 12.5 | 12.7 |
| PNN1 network | Generation loop, generation 2 | v3.1 network, same search | 100 | 1 | 200 | 46.5 % | −24 [−49, 0] | 12.5 | 12.8 |
| PNN2 network | 50 patterns, width 64 | v3.1 network, same search | 100 | 1 | 1000 | 57.3 % | +51 [+38, +63] | 12.5 | 12.7 |
| PNN2 network | Pairwise, width 48 | v3.1 network, same search | 100 | 1 | 1000 | 56.5 % | +46 [+34, +58] | 12.8 | 12.7 |
| PNN2 network | Generation loop, width 64, generation 1 | v3.1 network, same search | 100 | 1 | 200 | 55.8 % | +40 [+16, +64] | 12.5 | 12.8 |
| PNN2 network | Pairwise, width 64 | v3.1 network, same search | 100 | 1 | 1000 | 55.7 % | +39 [+26, +53] | 12.5 | 12.8 |
| PNN2 network | 50 patterns, width 64, second layer 64 | v3.1 network, same search | 100 | 1 | 200 | 55.0 % | +35 [+5, +65] | 12.5 | 12.8 |
| PNN2 network | Pairwise, width 64, second layer 64 | v3.1 network, same search | 100 | 1 | 200 | 54.5 % | +31 [+5, +58] | 12.5 | 12.8 |
| PNN2 network | 50 patterns, width 48, soft target | v3.1 network, same search | 100 | 1 | 200 | 54.2 % | +30 [0, +60] | 12.3 | 12.8 |
| PNN2 network | Pairwise, width 64, 80 000 steps | v3.1 network, same search | 100 | 1 | 200 | 54.0 % | +28 [+6, +50] | 12.6 | 12.7 |
| PNN2 network | 50 patterns, width 48 | v3.1 network, same search | 100 | 1 | 1000 | 53.8 % | +26 [+15, +38] | 12.7 | 12.7 |
| PNN2 network | Pairwise, width 128 | v3.1 network, same search | 100 | 1 | 200 | 53.8 % | +26 [0, +52] | 11.9 | 12.7 |
| PNN2 network | 50 patterns, width 64, 12 heads | v3.1 network, same search | 100 | 1 | 1000 | 53.2 % | +23 [+11, +35] | 12.5 | 12.8 |
| PNN2 network | 50 patterns, width 64, soft target | v3.1 network, same search | 100 | 1 | 200 | 52.8 % | +19 [−11, +50] | 12.1 | 12.8 |
| PNN2 network | 46 patterns, width 48 | v3.1 network, same search | 100 | 1 | 200 | 52.0 % | +14 [−11, +39] | 12.6 | 12.7 |
| PNN2 network | Pairwise, width 64, 85 % alpha-beta data | v3.1 network, same search | 100 | 1 | 200 | 52.0 % | +14 [−10, +38] | 12.5 | 12.8 |
| PNN2 network | 50 patterns, width 96 | v3.1 network, same search | 100 | 1 | 200 | 51.7 % | +12 [−14, +39] | 12.2 | 12.8 |
| PNN2 network | Pairwise, width 96 | v3.1 network, same search | 100 | 1 | 200 | 49.5 % | −4 [−34, +27] | 12.1 | 12.7 |
| PNN2 network | Pairwise, width 64 | v3.1 network, same search | 100 | 8 | 240 | 56.9 % | +48 [+25, +72] | 14.0 | 14.1 |
| PNN2 network | Pairwise, width 48 | v3.1 network, same search | 100 | 8 | 200 | 56.2 % | +44 [+16, +72] | 14.3 | 14.2 |
| PNN2 network | Pairwise, width 48, weight decay × 2 | v3.1 network, same search | 500 | 1 | 600 | 55.1 % | +35 [+21, +50] | 15.2 | 15.0 |
| PNN2 network | Pairwise, width 48 | v3.1 network, same search | 500 | 1 | 660 | 54.9 % | +34 [+20, +49] | 15.2 | 15.0 |
| PNN2 network | Pairwise, width 64 | v3.1 network, same search | 500 | 1 | 660 | 53.4 % | +24 [+12, +36] | 14.9 | 15.0 |
| PNN2 network | 50 patterns, width 48 | v3.1 network, same search | 500 | 1 | 660 | 53.4 % | +24 [+11, +37] | 15.0 | 15.0 |
| PNN2 network | 50 patterns, width 64 | v3.1 network, same search | 500 | 1 | 660 | 52.9 % | +20 [+7, +34] | 14.8 | 15.0 |
| PNN2 network | 50 patterns, width 64, 12 heads | v3.1 network, same search | 500 | 1 | 60 | 52.5 % | +17 [−38, +73] | 14.8 | 15.0 |
| PNN2 network | Pairwise, width 64 | ZeroRev 6×48, MCTS | 500 | 8 | 12 | 70.8 % | +154 [+8, +392] | 16.1 |  |
| PNN2 network | Pairwise, width 48 | v3.1 network, same search | 500 | 8 | 260 | 51.9 % | +13 [−4, +31] | 16.5 | 16.2 |
| PNN2 network | Pairwise, width 64 | v3.1 network, same search | 500 | 8 | 72 | 50.7 % | +5 [−29, +39] | 15.9 | 15.9 |
| PNN2 network | Pairwise, width 48, weight decay × 2 | v3.1 network, same search | 1000 | 1 | 300 | 54.0 % | +28 [+11, +45] | 16.1 | 15.9 |
| PNN2 network | Pairwise, width 48 | v3.1 network, same search | 1000 | 1 | 300 | 53.3 % | +23 [+9, +37] | 16.1 | 15.9 |
| Engine and network | v4 engine with 50 patterns, width 64 (PNN2) | v3.1 engine, v3.1 network | 100 | 1 | 200 | 60.8 % | +76 [+45, +108] | 12.5 | 12.0 |
| Engine and network | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 100 | 1 | 200 | 58.8 % | +61 [+30, +94] | 12.8 | 11.9 |
| Engine and network | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 100 | 8 | 100 | 62.5 % | +89 [+48, +132] | 14.2 | 13.0 |
| Engine and network | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 500 | 1 | 40 | 66.2 % | +117 [+47, +199] | 15.2 | 14.2 |
| Engine and network | v4 engine with 50 patterns, width 64 (PNN2) | v3.1 engine, v3.1 network | 500 | 1 | 40 | 60.0 % | +70 [+12, +133] | 14.9 | 14.0 |
| Engine and network | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 500 | 8 | 30 | 61.7 % | +83 [+8, +166] | 16.6 | 15.3 |
| Engine and network | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 1000 | 1 | 200 | 55.0 % | +35 [+12, +58] | 16.2 | 15.0 |
| Engine and network | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 1000 | 8 | 100 | 56.0 % | +42 [+10, +74] | 17.3 | 15.9 |
| Network pair | Pairwise, width 48 | 50 patterns, width 64 | 100 | 1 | 200 | 53.2 % | +23 [−2, +47] | 12.8 | 12.4 |
| Network pair | Pairwise, width 48 | Pairwise, width 64 | 100 | 1 | 200 | 51.7 % | +12 [−17, +42] | 12.9 | 12.6 |
| Network pair | Pairwise, width 64 | 50 patterns, width 64 | 100 | 1 | 600 | 51.5 % | +10 [−6, +27] | 12.6 | 12.5 |
| Network pair | 50 patterns, width 64 | 50 patterns, width 48 | 100 | 1 | 200 | 50.0 % | 0 [−29, +29] | 12.4 | 12.7 |
| Network pair | Pairwise, width 96 | Pairwise, width 64 | 100 | 1 | 200 | 48.0 % | −14 [−40, +12] | 12.2 | 12.6 |
| Network pair | 50 patterns, width 64, 12 heads | 50 patterns, width 64 | 100 | 1 | 200 | 47.2 % | −19 [−48, +9] | 12.5 | 12.5 |
| Laptop | v4 engine with Pairwise, width 48 (PNN2) | ZeroRev 6×48, MCTS | 100 | 8 | 8 | 75.0 % | +191 [+35, +512] | 14.2 |  |
| Laptop | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 100 | 8 | 8 | 68.8 % | +137 [−33, +429] | 14.2 | 12.9 |
| Laptop | Pairwise, width 48 | v3.1 network, same search | 100 | 8 | 8 | 50.0 % |  | 14.5 | 14.3 |
| Laptop | v4 engine with Pairwise, width 48 (PNN2) | ZeroRev 6×48, MCTS | 500 | 8 | 2 | 100.0 % |  | 17.4 |  |
| Laptop | v4 engine with Pairwise, width 48 (PNN2) | v3.1 engine, v3.1 network | 500 | 8 | 2 | 50.0 % |  | 17.6 | 15.0 |
| Laptop | Pairwise, width 48 | v3.1 network, same search | 500 | 8 | 2 | 50.0 % |  | 16.8 | 17.8 |
<!-- /auto:tests -->

### Quality of play tests

The first table shows the matches. They are on 1 thread, but one table test
is on 8 threads. The time tests compare different times with 2 000 ms, the
tests of changes are at 2 000 ms, and the Multi-ProbCut tests are at 500 ms.
The second table shows the moves of the engine on positions with exact
values.

<!-- auto:skill -->
| Test | Opponent | ms | Games | Points | Elo [95 %] | Depth | Opponent depth |
|---|---|---:|---:|---:|---|---:|---:|
| Candidate at 500 ms, table of 16 MB | Candidate at 2 000 ms | 500 | 100 | 44.0 % | −42 [−80, −5] | 15.1 | 16.9 |
| Candidate at 1 000 ms, table of 16 MB | Candidate at 2 000 ms | 1000 | 100 | 48.5 % | −10 [−39, +18] | 16.1 | 17.0 |
| Candidate at 4 000 ms, table of 16 MB | Candidate at 2 000 ms | 4000 | 100 | 51.5 % | +10 [−18, +39] | 17.8 | 17.0 |
| Candidate at 8 000 ms, table of 16 MB | Candidate at 2 000 ms | 8000 | 100 | 50.5 % | +4 [−19, +26] | 18.5 | 16.9 |
| Candidate at 4 000 ms, table of 64 MB | Candidate at 2 000 ms | 4000 | 100 | 52.0 % | +14 [−22, +50] | 17.8 | 17.1 |
| Candidate at 8 000 ms, table of 64 MB | Candidate at 2 000 ms | 8000 | 100 | 55.5 % | +38 [+10, +67] | 18.4 | 17.0 |
| 64 MB against 16 MB, 1 thread, 2 000 ms | candidate with a table of 16 MB | 2000 | 100 | 49.5 % | −4 [−35, +28] | 16.9 | 16.9 |
| 256 MB against 64 MB, 8 threads, 1 000 ms | candidate with a table of 64 MB | 1000 | 100 | 50.5 % | +4 [−3, +10] | 17.4 | 17.3 |
| Faster exact search, earlier start of it | v4 engine, same network | 2000 | 100 | 51.5 % | +10 [−12, +33] | 16.6 | 17.0 |
| Larger part of the time for each move | v4 engine, same network | 2000 | 100 | 52.0 % | +14 [−18, +46] | 17.2 | 17.0 |
| Generation loop, generation 3 | candidate network, same search | 2000 | 100 | 47.0 % | −21 [−46, +4] | 17.1 | 17.0 |
| New Multi-ProbCut parameters, 1.4 σ | v4 engine, same network | 500 | 200 | 49.8 % | −2 [−21, +17] | 15.9 | 15.2 |
| New Multi-ProbCut parameters, 1.5 σ | v4 engine, same network | 500 | 200 | 49.2 % | −5 [−24, +14] | 15.9 | 15.2 |
| New Multi-ProbCut parameters, 1.6 σ | v4 engine, same network | 500 | 200 | 52.5 % | +17 [−7, +42] | 15.5 | 15.2 |
| New Multi-ProbCut parameters, 1.8 σ | v4 engine, same network | 500 | 200 | 49.2 % | −5 [−22, +12] | 15.1 | 15.2 |
| New Multi-ProbCut parameters, 2.0 σ | v4 engine, same network | 500 | 200 | 47.5 % | −17 [−34, −1] | 14.8 | 15.1 |
| New Multi-ProbCut parameters, margin that changes with the depth | v4 engine, same network | 500 | 200 | 50.0 % | 0 [−18, +18] | 15.2 | 15.1 |

| Empty squares | ms | Positions | Exact search in time | Mean loss, discs | Best move | Result changed |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 500 | 100 | 0 % | 0.69 ± 0.20 | 81 % | 0 % |
| 24 | 1000 | 100 | 0 % | 0.77 ± 0.27 | 83 % | 0 % |
| 24 | 2000 | 100 | 7 % | 0.75 ± 0.27 | 83 % | 0 % |
| 24 | 5000 | 100 | 52 % | 0.63 ± 0.27 | 86 % | 0 % |
| 22 | 500 | 100 | 18 % | 0.58 ± 0.19 | 85 % | 0 % |
| 22 | 1000 | 100 | 64 % | 0.32 ± 0.10 | 89 % | 0 % |
| 22 | 2000 | 100 | 87 % | 0.10 ± 0.06 | 97 % | 0 % |
| 22 | 5000 | 100 | 99 % | 0.02 ± 0.02 | 99 % | 0 % |
| 20 | 500 | 100 | 90 % | 0.30 ± 0.15 | 94 % | 0 % |
| 20 | 1000 | 100 | 99 % | 0.00 ± 0.00 | 100 % | 0 % |
| 20 | 2000 | 100 | 100 % | 0.00 ± 0.00 | 100 % | 0 % |
| 20 | 5000 | 100 | 100 % | 0.00 ± 0.00 | 100 % | 0 % |
<!-- /auto:skill -->

### Positions with exact results

The set has 60 000 positions. The exact solver gave the winner of each
position. The table shows how frequently the evaluation of a network agrees
with the solver.

<!-- auto:exact -->
| Network | Inputs | Correct winner | Time for one evaluation |
|---|---|---:|---:|
| Pairwise, width 64 | PNN2 | 93.21 % | 406 ns |
| 50 patterns, width 64, soft target | PNN2 | 93.18 % | 492 ns |
| Pairwise, width 48, weight decay × 2 | PNN2 | 93.16 % | 351 ns |
| Pairwise, width 64, weight decay × 2 | PNN2 | 93.15 % | 403 ns |
| 50 patterns, width 48 | PNN2 | 93.14 % | 445 ns |
| Pairwise, width 96 | PNN2 | 93.14 % | 541 ns |
| Pairwise, width 128 | PNN2 | 93.14 % | 571 ns |
| Pairwise, width 48 | PNN2 | 93.14 % | 342 ns |
| Pairwise, width 48, second layer 64 | PNN2 | 93.12 % | 426 ns |
| 50 patterns, width 48, soft target | PNN2 | 93.11 % | 444 ns |
| Pairwise, width 64, second layer 64 | PNN2 | 93.10 % | 442 ns |
| 50 patterns, width 64 | PNN2 | 93.05 % | 557 ns |
| Pairwise, width 48, 100 000 steps | PNN2 | 93.03 % | 378 ns |
| Pairwise, width 64, 85 % alpha-beta data | PNN2 | 93.02 % | 393 ns |
| Pairwise, width 48, squared-error loss | PNN2 | 93.02 % | 371 ns |
| Pairwise, width 64, 80 000 steps | PNN2 | 93.00 % | 379 ns |
| 50 patterns, width 64, 12 heads | PNN2 | 92.99 % | 492 ns |
| Pairwise, width 48, search share 0.35, weight decay × 2 | PNN2 | 92.97 % | 390 ns |
| 50 patterns, width 96 | PNN2 | 92.96 % | 557 ns |
| 46 patterns, width 48 | PNN2 | 92.94 % | 476 ns |
| 50 patterns, width 64, second layer 64 | PNN2 | 92.87 % | 525 ns |
| Fine-tune, 6M positions, search share 0.65, cross-entropy | PNN1 | 92.35 % | 312 ns |
| Disc-difference target, 30 heads | PNN1 | 92.35 % | 447 ns |
| Soft win/loss target, 30 heads | PNN1 | 92.33 % | 299 ns |
| Disc-difference target, 8 heads | PNN1 | 92.32 % | 461 ns |
| Fine-tune, 6M positions, search share 0.75, cross-entropy | PNN1 | 92.25 % | 305 ns |
| Fine-tune, 10M positions, search share 0.15 | PNN1 | 92.18 % | 309 ns |
| Fine-tune, 10M positions, search share 0.25, cross-entropy | PNN1 | 92.15 % | 308 ns |
| Random start, 39M positions | PNN1 | 92.15 % | 371 ns |
| Fine-tune, 6M positions, search share 0.65 | PNN1 | 92.05 % | 308 ns |
| Fine-tune, 10M positions, game result only | PNN1 | 92.02 % | 318 ns |
| v3.1 network | v3.1 | 91.98 % | 339 ns |
| Fine-tune, 6M positions, search share 0.50 | PNN1 | 91.94 % | 305 ns |
| Random start, 24M MCTS positions | PNN1 | 91.89 % | 285 ns |
| Fine-tune, 6M positions, search share 0.25 | PNN1 | 91.86 % | 306 ns |
| Width 32, 6M positions | PNN1 | 91.76 % | 304 ns |
<!-- /auto:exact -->

### Browser games

Chromium played these games on an Apple M2 Max. The page used the production
build with 8 threads for each bot. Each move had 1 s.

<!-- auto:browser -->
| Version | Opponent | NueRev colour | NueRev discs | Opponent discs |
|---|---|---|---:|---:|
| v1 | ZeroRev 4×32 | black | 27 | 37 |
| v1 | ZeroRev 4×32 | white | 31 | 33 |
| v3 | ZeroRev 4×32 | black | 43 | 21 |
| v3 | ZeroRev 4×32 | white | 35 | 29 |
| v3 | ZeroRev 6×48 | black | 32 | 32 |
| v3 | ZeroRev 6×48 | white | 35 | 29 |
<!-- /auto:browser -->

### Micro-benchmarks

24 fixed positions, Apple M2 Max, 1 thread. The exact solver gave the same
scores in each version.

<!-- auto:bench -->
| Benchmark | v0 | v1 | v2 |
|---|---:|---:|---:|
| Search to depth 8 | 4.53 s | 0.4 s | 0.203 s |
| Exact solution, 14 empty squares | 7.65 s | 0.33 s | 0.165 s |
<!-- /auto:bench -->

### Networks

The value error is the mean squared error on the same 16 384 held-out
positions. The times with "≈" are estimates.

<!-- auto:evals -->
| Network | Value MSE | Time for one evaluation |
|---|---:|---:|
| Pattern w48 v2, in the browser | 0.3260 | 373 ns |
| Pattern w64 | 0.3272 | 1475 ns |
| Pattern w48 | 0.3303 | 373 ns |
| ZeroRev 6×48, the teacher | 0.3316 | ≈ 300 µs |
| Int8Rev, ResNet 4×32 | 0.3648 | ≈ 200 µs |
| NueRev, 128 squares | 0.3919 | 928 ns |
<!-- /auto:evals -->

### Pattern groups

The table comes from `rust/nnue/src/pattern.rs`.

<!-- auto:patterns -->
| Group | Squares | Instances |
|---|---:|---:|
| edge + 2 X | 10 | 4 |
| corner 3×3 | 9 | 4 |
| corner 2×4 | 8 | 8 |
| row 2 | 8 | 4 |
| row 3 | 8 | 4 |
| row 4 | 8 | 4 |
| diagonal 8 | 8 | 2 |
| diagonal 7 | 7 | 4 |
| diagonal 6 | 6 | 4 |
| diagonal 5 | 5 | 4 |
| diagonal 4 | 4 | 4 |
<!-- /auto:patterns -->

### Self-play generations

- One generation: 10 000 games at depth 6, then 6 000 training steps on the
  last 4 generations.
- The solver plays the end of each game exactly, from 12 empty squares.
- Each generation plays 200 games against the generation before it, and 200
  games against the v0 network. Each move has 50 ms.
- "Minutes" is the time of self-play and training from the start of the run.
  It does not include the matches.
- The first generation of the random run won all games against random
  weights. The table shows this as +1200.

<!-- auto:runs -->
| Run | Generation | Minutes | Positions | Value MSE | Best move | Against the last generation | Against the v0 network |
|---|---:|---:|---:|---:|---:|---|---|
| nnue-distill | 1 | 3 | 409449 | 0.1830 | 32.3 % | +12 [−29, +54] | −19 [−57, +18] |
| nnue-distill | 2 | 7 | 409423 | 0.1848 | 34.9 % | +76 [+37, +117] | +23 [−14, +60] |
| nnue-distill | 3 | 11 | 409224 | 0.1828 | 35.6 % | +23 [−15, +61] | +47 [+10, +85] |
| nnue-distill | 4 | 15 | 409361 | 0.1814 | 36.7 % | +28 [−10, +66] | +33 [−7, +74] |
| nnue-distill | 5 | 16 | 409486 | 0.1792 | 36.1 % | −2 [−43, +40] | +28 [−12, +69] |
| nnue-distill | 6 | 17 | 409811 | 0.1756 | 35.4 % | −26 [−67, +14] | +92 [+53, +134] |
| nnue-distill | 7 | 18 | 409739 | 0.1751 | 34.5 % | +28 [−7, +63] | +30 [−7, +67] |
| nnue-distill | 8 | 20 | 409198 | 0.1732 | 33.5 % | −17 [−57, +22] | +45 [+8, +84] |
| nnue-distill | 9 | 21 | 409509 | 0.1699 | 33.4 % | −19 [−54, +16] | +83 [+44, +124] |
| nnue-distill | 10 | 22 | 409580 | 0.1713 | 33.7 % | +24 [−14, +63] | +63 [+22, +107] |
| nnue-distill | 11 | 23 | 409011 | 0.1808 | 32.4 % | 0 [−38, +38] | +30 [−12, +72] |
| nnue-distill | 12 | 24 | 409837 | 0.1713 | 35.3 % | +9 [−27, +45] | +35 [−3, +74] |
| nnue-distill | 13 | 25 | 409104 | 0.1822 | 36.3 % | +24 [−14, +63] | +72 [+39, +107] |
| nnue-distill | 14 | 27 | 409507 | 0.1860 | 34.0 % | +12 [−24, +49] | +61 [+22, +102] |
| nnue-distill | 15 | 29 | 408996 | 0.1752 | 35.0 % | +19 [−17, +55] | +38 [−4, +82] |
| nnue-distill | 16 | 30 | 409740 | 0.1753 | 34.9 % | −24 [−61, +12] | +78 [+41, +116] |
| nnue-distill | 17 | 32 | 409409 | 0.1758 | 35.6 % | +45 [+5, +87] | +61 [+23, +101] |
| nnue-distill | 18 | 34 | 410272 | 0.1629 | 33.1 % | −17 [−54, +18] | +98 [+62, +136] |
| nnue-distill | 19 | 36 | 409268 | 0.1676 | 34.2 % | −5 [−40, +30] | +38 [+4, +74] |
| nnue-distill | 20 | 38 | 410524 | 0.1729 | 34.9 % | +24 [−20, +70] | +56 [+18, +95] |
| nnue-distill | 21 | 40 | 410174 | 0.1800 | 33.4 % | −9 [−49, +32] | +78 [+38, +119] |
| nnue-distill | 22 | 41 | 409433 | 0.1691 | 35.2 % | +2 [−35, +39] | +98 [+56, +144] |
| nnue-distill | 23 | 43 | 409857 | 0.1843 | 34.7 % | +17 [−16, +51] | +106 [+66, +148] |
| nnue-distill | 24 | 45 | 409559 | 0.1919 | 34.9 % | −23 [−63, +17] | +69 [+30, +109] |
| nnue-distill | 25 | 47 | 409472 | 0.1752 | 34.7 % | +21 [−15, +57] | +67 [+28, +107] |
| nnue-distill | 26 | 48 | 409697 | 0.1803 | 35.9 % | −21 [−61, +19] | +70 [+30, +113] |
| nnue-distill | 27 | 50 | 409669 | 0.1696 | 34.8 % | −5 [−38, +28] | +52 [+18, +88] |
| nnue-distill | 28 | 52 | 409733 | 0.1805 | 35.9 % | +16 [−23, +54] | +40 [+1, +80] |
| nnue-distill | 29 | 54 | 409312 | 0.1803 | 35.7 % | −7 [−43, +29] | +98 [+56, +143] |
| nnue-distill | 30 | 55 | 410096 | 0.1767 | 36.3 % | −10 [−48, +27] | +72 [+32, +115] |
| nnue-scratch | 1 | 18 | 408621 | 0.1721 | 20.7 % |  | −503 [−647, −421] |
| nnue-scratch | 2 | 22 | 409185 | 0.1837 | 21.9 % | +478 [+401, +607] | −168 [−217, −125] |
| nnue-scratch | 3 | 25 | 409215 | 0.1821 | 24.4 % | +83 [+43, +125] | −69 [−114, −25] |
| nnue-scratch | 4 | 28 | 409382 | 0.1843 | 25.8 % | +56 [+15, +99] | −52 [−96, −11] |
| nnue-scratch | 5 | 31 | 409496 | 0.1738 | 29.6 % | +14 [−25, +53] | −26 [−67, +14] |
| nnue-scratch | 6 | 34 | 409855 | 0.1687 | 31.5 % | +30 [−11, +71] | +19 [−19, +58] |
| nnue-scratch | 7 | 36 | 409715 | 0.1578 | 30.8 % | +16 [−24, +55] | +12 [−30, +54] |
| nnue-scratch | 8 | 38 | 409206 | 0.1736 | 33.9 % | +37 [+2, +72] | +23 [−15, +61] |
| nnue-scratch | 9 | 41 | 409543 | 0.1848 | 33.2 % | +44 [+7, +82] | +40 [−1, +82] |
| nnue-scratch | 10 | 43 | 409634 | 0.1673 | 34.2 % | +28 [−11, +68] | +31 [−6, +70] |
| nnue-scratch | 11 | 45 | 409039 | 0.1666 | 34.0 % | +9 [−25, +43] | +33 [−5, +72] |
| nnue-scratch | 12 | 47 | 409823 | 0.1849 | 37.5 % | +26 [−13, +66] | +38 [+3, +74] |
| nnue-scratch | 13 | 49 | 409076 | 0.1737 | 34.7 % | +14 [−25, +54] | +76 [+37, +116] |
| nnue-scratch | 14 | 51 | 409500 | 0.1753 | 35.4 % | +17 [−20, +55] | +54 [+12, +98] |
| nnue-scratch | 15 | 52 | 408978 | 0.1737 | 35.2 % | +17 [−24, +59] | +60 [+18, +102] |
| nnue-scratch | 16 | 54 | 409710 | 0.1461 | 33.8 % | +9 [−29, +46] | +65 [+21, +111] |
| nnue-scratch | 17 | 55 | 409419 | 0.1736 | 35.6 % | −9 [−46, +28] | +85 [+43, +129] |
| nnue-scratch | 18 | 56 | 410292 | 0.1736 | 35.4 % | −12 [−47, +22] | +24 [−12, +61] |
| nnue-scratch | 19 | 58 | 409333 | 0.1741 | 35.7 % | +9 [−31, +48] |  |
<!-- /auto:runs -->

## How to update this document

1. Play the timed matches for a new version:
   `tools/nnue_matrix.sh "<version> <note>" <player>`.
2. Put the numbers that you measured by hand in
   [docs/nnue/extra.json](docs/nnue/extra.json). The quality of play tests are in
   [docs/nnue/skill.json](docs/nnue/skill.json).
3. Make the charts and the tables again:
   `python3 tools/nnue_history.py --pull <host>`.
   Without `--pull`, the command does not copy the logs of the self-play runs.
