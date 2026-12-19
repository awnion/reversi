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
Version v3.1 has the network that the browser uses. Its results are equal to
the results of v3: the differences are smaller than the error of the
measurement.

![Share of points against each MCTS bot, by version](docs/nnue/charts/scoreboard.svg)

Version v3 gets 90 % of the points against ZeroRev 4×32. Version v3.1 gets
87 %.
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
- The network is the second w48 network (`pnnue-v2-w48`). It has a value
  output only. The browser uses this network.
- Its error is smaller than the error of the first network: 0.3260 against
  0.3303. After the conversion to 8-bit integers, the error is 0.3268. For
  the first network it was 0.3424.
- At 100 ms for each move, the smaller error did not give more points. The
  results of v3 and v3.1 are equal within the error of the measurement.

## Data

### Timed matches

- Program: `cargo run --release -p reversi_zerorev --example timed_match`.
- Each match uses random openings of 8 plies. Each opening is played two
  times, one time with each colour.
- All matches use 1 thread.
- The raw records are in [docs/nnue/results.jsonl](docs/nnue/results.jsonl).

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
<!-- /auto:matches -->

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
| nnue-scratch | 1 | 18 | 408621 | 0.1721 | 20.7 % | +1200 [+1200, +1200] | −503 [−647, −421] |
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
   [docs/nnue/extra.json](docs/nnue/extra.json).
3. Make the charts and the tables again:
   `python3 tools/nnue_history.py --pull <host>`.
   Without `--pull`, the command does not copy the logs of the self-play runs.
