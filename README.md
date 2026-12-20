# Reversi

[Reversi (Othello)](https://en.wikipedia.org/wiki/Reversi) in the browser, against
six bots, including four neural networks. Play it at
[lirev.pages.dev](https://lirev.pages.dev).

![ZeroRev (black) against Minimax, with analysis on](docs/screenshot.png)

*ZeroRev (black) trails Minimax 13–21 in discs, yet rates its chances at 97 %.*

The bots run in the browser as WebAssembly, with a time per move, on several
threads where the page allows it:

| Bot | Plays by |
|---|---|
| Greedy | flipping the most discs |
| Minimax | [alpha-beta search](https://en.wikipedia.org/wiki/Alpha%E2%80%93beta_pruning) over a hand-written score: mobility, corners, discs |
| ZeroRev 4×32 | MCTS with the smaller self-play network |
| ZeroRev 6×48 | MCTS with the deeper self-play network |
| NueRev | MCTS with a pair of sparse disc accumulators and a dense hidden layer |
| Int8Rev | MCTS with quantized 4×32 convolutions and dense layers |
| Gladiator0 | ZeroRev's engine with frozen weights from step 1 239 000 *(removed from the UI; still available as `gladiator0`)* |

The two students learned from ZeroRev 6×48 at step 3 044 220. NueRev rebuilds
its accumulators at each leaf. Int8Rev packs the exported weights as signed
bytes on load, uses unsigned activations and sums products in 32-bit integers.

For a native round robin with the embedded weights, run
`cargo run --release -p reversi_zerorev --example student_match -- 32 64 10`
(32 paired openings per matchup, 64 simulations per move, 10 threads).

## How ZeroRev learns

ZeroRev learns the way [AlphaZero](https://arxiv.org/abs/1712.01815) does: it
starts knowing only the rules and gets better by playing against itself. No
human games, no hand-written evaluation.

```mermaid
flowchart TD
    subgraph SP["Self-play: 6 144 games at once"]
        P["Position"] --> E{"≤ 12 empty<br/>squares?"}
        E -->|no| S["Tree search: 800 simulations on ¼ of the moves,<br/>150 on the rest; network suggests moves<br/>(policy) and rates positions (value)"]
        E -->|yes| X["Exact endgame solver"]
        S -->|"visit counts"| MV["Move: sampled for the first 12,<br/>then the most visited"]
        X --> MV
        MV -->|"game over"| T["Positions of the 800-simulation<br/>moves labelled<br/>policy: share of visits<br/>value: 0.8 result + 0.2 search<br/>margin: disc difference"]
        MV -.->|"next position"| P
    end
    T --> R[("Replay buffer<br/>last 2 M positions")]
    R -->|"random batches of 512,<br/>one per 100 new positions"| L["Learner<br/>random board symmetry<br/>loss = policy + value + margin"]
    L -.->|"weight average,<br/>every 500 steps"| S
    L -->|"weight average,<br/>every 30 min"| M["100 games against a fixed reference,<br/>2 000 simulations, on the GPU:<br/>Elo to the log"]
    M --> C["New champion.bin"]
    C -->|"bun run build:wasm"| B["ZeroRev in the browser"]
```

**Self-play.** The current network plays against itself, 6 144 games at once
so that the GPU always gets large batches. Before each move it runs a
[Monte Carlo tree search](https://en.wikipedia.org/wiki/Monte_Carlo_tree_search)
of 800 simulations: the network's *policy* head suggests which moves to try,
its *value* head judges the positions the search reaches. The search plays
noticeably better than the network alone, and that gap is what the network
learns from. Only a random quarter of the moves get the full search and
become training examples; the rest are played after a quick 150-simulation
search ([playout cap randomization](https://arxiv.org/abs/1902.10565), from
KataGo). That gives about 2.5 times more games for the same work.

**What it learns.** Every position becomes a training example with three
targets:

1. *policy*: how the search spread its visits over the moves, so that the
   network suggests good moves without searching;
2. *value*: who won that game (80 %) and how the search rated the position
   (20 %), so that the network judges a position at a glance;
3. *margin*, auxiliary: by how many discs the game was won, e.g. 40:24 is +16
   for the winner (scaled to ±1). "Won" and "won big" are different
   positions, and the margin lets the network tell them apart. The bots do not
   use this output.

**Training.** Positions go into a replay buffer that keeps the last 2 M of them
(about 33 000 games). The learner draws batches of 512 from it, one step per
100 new positions, so each position is used about 5 times before it ages out.
Every 500 steps self-play gets new weights: not the latest step's, but their
moving average over the last ~10 000 steps (EMA), which plays better than any
single step. A better network plays better games, and those make better
examples.

**Champion.** Every 30 minutes the weight average becomes the champion, the
version the browser bot is built from. Before that it plays a fixed reference
(the step 2 109 942 champion) 100 games at 2 000 simulations, closer to how the
browser bot thinks, in pairs from one random opening, each colour once. All
games run on the GPU at once, in under a minute. The result only goes to the
log as an Elo trend: 100 games tell ±55 Elo, and seeing +10 Elo would take
about 4 000. Gating by
[SPRT](https://en.wikipedia.org/wiki/Sequential_probability_ratio_test) at
400 games on the CPU took 30 minutes and stayed inconclusive.

Where it differs from AlphaZero:

| | AlphaZero (chess) | ZeroRev |
|---|---|---|
| Network | 19 residual blocks × 256 channels | 4 × 32 |
| Simulations per move | 800 | 800 |
| Targets | move, result | move, result, final disc margin |
| Board symmetries | none | each position in a random one of 8 |
| Endgame | searched | solved exactly from 12 empty squares |
| Self-play network | latest weights | weight average (EMA) |
| Self-play hardware | 5 000 TPUs | one laptop: RTX 3080, Ryzen 9 5900HX |

## Progress

### Strength

- Rows: champions in order; bold rows: what changed in between.
- vs Minimax: games against the Minimax bot at 300 ms per move, both colours.
- ● win, ○ loss.
- Loss compares only within one scheme: the fixes changed what it measures.

| Step | Loss | vs Minimax | Change / note |
|---:|---:|---|---|
| | | | **Old scheme**: learning rate halved every 5 000 steps to 10⁻⁵, each position trained on ~50 times, champion by 18-game matches |
| 522 000 | 2.02 | ●○ | |
| 624 000 | 2.03 | ●○ | |
| 639 000 | 1.93 | ●● | |
| 1 239 000 | 1.85 | ●○ | Gladiator0 |
| | | | **Training fixed** (table below); Rust self-play; 200-game matches |
| 1 354 500 | 1.73 | — | |
| | | | **Faster self-play**: tree reuse, endgame solver, evaluation cache |
| 1 569 467 | 1.68 | ●●●●●●●●●● | |
| 1 633 050 | 1.68 | ●●●●●○○○○○ | |
| | | | **400 simulations**, 2 M-position buffer |
| 1 883 761 | 1.70 | ●●●●●●●●●○ | |
| 2 109 942 | 1.66 | ●●●●●●●●●○ | beat 1 569 467 in both games; reference for the matches since |
| | | | **800 simulations** |
| | | | **Playout cap randomization**, weight average (EMA), value target 0.8 result + 0.2 search; champion = weight average every 30 min, no gating |
| 3 360 000 | 1.31 | ●●●●●●●●●● | current; 55.5 % against 2 109 942 (100 games, 2 000 simulations) |
| | | | **Learning rate back up** to 10⁻⁴ after 1.3 M steps at 3·10⁻⁵ without gains; longer stages down |

### Fixes

What the old scheme did wrong, fixed at step 1 239 000:

| Problem | Fix |
|---|---|
| Learning rate at its 10⁻⁵ floor for 1.2 M steps | Warmup, 3·10⁻⁴; 10⁻⁴ from 300 k steps; 3·10⁻⁵ from 800 k |
| One step per 10 new positions: each trained on ~50 times | One per 100: ~5 times |
| A champion every minute from 18 games: noise | 200 games every 30 minutes, 55 % to win |
| Total loss looked stuck: its floor is the entropy of the search's move choice | `policy_kl`, `value`, `margin` logged separately |
| Board symmetries unused | Each position in a random one of 8 |
| Value learned only win / draw / loss | Auxiliary head for the final disc margin |

### Speed

Laptop RTX 3080, each row adds one change. × is over row 1 at the same
simulations per move.

The GPU is held below 74 °C for stable runs. The limit alone paused it 20–65 %
of the time (row 4: 18 games/s); a clock capped at 1 100 MHz runs at a lower
voltage, almost never pauses and is faster: 52 games/s, ×2.9 (row 6).

```mermaid
xychart-beta
    title "Speed-up over row 1: bars self-play, line overall"
    x-axis ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16"]
    y-axis "× row 1" 0 --> 24
    bar [1.0, 2.2, 2.5, 1.4, 3.6, 4.0, 9.5, 9.5, 9.5, 13.4, 17.8, 15.3, 15.3, 17.6, 21.1, 22.3]
    line [1.0, 2.2, 2.5, 1.4, 3.4, 3.4, 4.3, 9.5, 9.5, 13.4, 17.4, 15.3, 15.1, 17.6, 21.0, 22.3]
```

Line below bars: the learner, sharing the GPU, trained each position fewer
than the intended 5 times (row 7: 2.3), wasting part of the new games.

- Sims: simulations per move; 800/150: ¼ of moves at 800 (recorded), ¾ at 150
- Games/s: self-play games per second (rows 1–11: positions ÷ 64)
- Overall ×: games/s over row 1 (rows 8, 9, 13 change Sims and keep it),
  × reuse ÷ 5.12 where the learner fell behind
- Positions/s: recorded training positions; Steps/s: batch 512 (row 16: 1 024)
- Network evals/s: positions the GPU evaluated for the search
- Source: training log, steady minutes; rough, not benchmarks

| # | Change | Sims | Games/s | Overall × | Positions/s | Network evals/s | Steps/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Self-play in Python, one process (baseline) | 200 | ~13 | ×1.0 | 830 | — | 8 |
| 2 | Self-play in 4 Python processes: one left the GPU idle | 200 | ~29 | ×2.2 | 1 860 | — | 19 |
| 3 | Self-play rewritten in Rust: one process, one GPU thread batching all games | 200 | ~33 | ×2.5 | 2 120 | — | 21 |
| 4 | GPU temperature limit lowered to 70/74 °C for stable runs: the GPU paused 20–65 % of the time | 200 | ~18 | ×1.4 | 1 120 | — | 16 |
| 5 | GPU clock capped at 1 300 MHz: less heat, fewer pauses | 200 | ~47 | ×3.4 | 3 030 | — | 29 |
| 6 | GPU clock capped at 1 100 MHz: lower voltage, almost no pauses | 200 | ~52 | ×3.4 | 3 320 | — | 28 |
| 7 | Search work cut: tree reuse between moves, no search for single moves, exact endgame solver, evaluation cache | 200 | ~123 | ×4.3 | 7 900 | 553 k | 36 |
| 8 | Simulations raised to 400 for better targets; buffer raised to 2 M positions | 400 | ~64 | ×9.5 | 4 100 | 231 k | 41 |
| 9 | Simulations raised to 800: the CPU became the bottleneck | 800 | ~34 | ×9.5 | 2 160 | — | 22 |
| 10 | Search tree stored in contiguous arrays, PUCT computed once per node: +45 % per thread | 800 | ~48 | ×13.4 | 3 100 | — | 32 |
| 11 | Cache lookup moved from the GPU thread to the search threads: the GPU thread was the bottleneck | 800 | ~64 | ×17.4 | 4 100 | 231 k | 40 |
| 12 | Games at once halved to 6 144: 12 k trees took > 12 GB and were OOM-killed | 800 | 55 | ×15.3 | 3 500 | 198 k | 35 |
| 13 | Playout cap randomization added: ¼ of the moves searched at 800 simulations and recorded, the rest at 150 | 800/150 | 92 | ×15.1 | 2 540 | ~290 k | 25 |
| 14 | Two game pools per search thread, 8 threads: one pool searches while the other waits for the GPU. Alone +53 %; next to the learner the GPU is the limit | 800/150 | 106 | ×17.6 | 2 870 | — | 29 |
| 15 | Network launched as a CUDA graph: ~30 kernels in one call, 1.07 ms instead of 1.55 per 768 positions; search threads raised to 12 to keep up | 800/150 | 127 | ×21.0 | 3 420 | 334 k | 34 |
| 16 | Learner made cheaper: batch 1 024 at one step per 200 positions (same reuse), fused AdamW, batches and replay saves on background threads; half the GPU time per position | 800/150 | 134 | ×22.3 | 3 570 | 402 k | 18 |

### 4×32 vs. 6×48

| | ZeroRev 4×32 | ZeroRev 6×48 |
|---|---|---|
| Network | 4 blocks × 32 channels | 6 blocks × 48 channels: ~3.4× the work per evaluation |
| Start | from scratch | trained first on saved 4×32 self-play positions, without self-play |
| Self-play training | 3 360 000 steps over several runs on the laptop | 2 884 000 steps in ~15 h on three RTX 4070 Ti Super, ~6 000 positions/s |
| Champion in the browser | step 3 360 000 | step 5 293 134 |

Training continued from step 2 761 031 on four RTX 5090s.
The champion at step 5 293 134 played the previous champion (step 3 044 220)
from all 236 four-ply openings, once per color. It scored 266.5/472 at 200
simulations per move (+45 Elo) and 268.5/472 at 2 000 (+48 Elo).

The step 3 044 220 champion also played the step 2 761 031 champion.
Against that earlier champion, it scored 51.53% over 3 000 games at 200
simulations per move, playing both colors from each random eight-ply opening.

The step 2 761 031 champion against 4×32 at equal simulations per move. Elo is for 6×48:

| Openings | Games | 200 sims | 2 000 sims |
|---|---:|---:|---:|
| Each of the 236 positions after 4 moves, both colours | 472 | +184 | +135 |
| Random positions after 8 moves | 600 | +93 | +55 |
| Standard start, first 8 moves sampled from the search | 800 | −16 | +122 |

- Standard start: self-play began after 4–8 random moves, so the first
  moves of a game were never trained on. From the standard start at 2 000
  simulations 6×48 scored −137 Elo. With 15 % of the self-play games started
  there, it reached +122 within 1.3 M steps. At 200 simulations the result
  still swings between champions (+77, −14, +226, −16).
- Equal time: 6×48 searches about three times fewer positions. An earlier
  6×48 lost 0–4 in the browser at 500 ms per move; the step 5 293 134
  champion drew 1–1 with 4×32 at 500 ms and lost 5–7 at 100 ms (see
  [Time per move](#time-per-move)).
- Against Ramo0 (4×32, step 3 871 562; all 236 openings, 2 000 simulations),
  the 6×48 pretrained start scored −236 Elo. After 957 k self-play steps it
  scored +154.

### 6×48 on four RTX 5090s

A champion every 30 minutes, each matched against the step 2 761 031
champion from all 236 four-ply openings, both colours (472 games). Bars:
200 simulations per move, line: 2 000.

```mermaid
xychart-beta
    title "Elo against step 2 761 031, by champion step (M)"
    x-axis ["2.90", "3.04", "3.18", "3.32", "3.46", "3.60", "3.74", "3.89", "4.02", "4.17", "4.30", "4.44", "4.59", "4.73", "4.87", "5.01", "5.15", "5.29", "5.43", "5.57", "5.71", "5.86"]
    y-axis "Elo" -30 --> 90
    bar [-16, 0, -10, -27, 15, 12, 26, 21, 41, 31, 23, 19, 22, 8, 44, 27, 21, 22, 43, 39, 40, 64]
    line [22, 22, 38, 17, 18, 60, 41, 58, 47, 52, 56, 61, 51, 51, 38, 62, 59, 62, 74, 80, 76, 69]
```

Each point is ±25–30 Elo (95 %). The trainer promotes every new weight
average, so the curve is a record, not a selection. Training was stopped
at step 5 925 400 (11 h, 550 M positions, ~16 000 positions/s, 5.9 M
network evals/s). The four champions after step 5 293 134, the one in the
browser, played it directly:

| Candidate | 200 sims, 2 048 games | 2 000 sims, 472 games |
|---:|---:|---:|
| 5 434 555 | 49.98 % | 54.13 % |
| 5 573 283 | 50.90 % | 49.79 % |
| 5 712 830 | 51.03 % | 51.27 % |
| 5 855 039 | 50.07 % | 50.95 % |

Step 5 434 555 then scored 50.27 % over 2 560 more games at 2 000
simulations (±1.1 %): no candidate is clearly stronger, so the browser keeps
step 5 293 134.

### Students: NueRev and Int8Rev

Two small networks distilled from ZeroRev 6×48 (step 3 044 220) on 8 M of
its self-play positions: policy target = the mean of the search's visits and
the teacher's policy, value target = the mean of the result and the
teacher's value, illegal moves masked out of the softmax. Batch 1 024 on one
RTX 5090, a random board symmetry per batch, validation on 16 384 positions
whose symmetry class is held out.

| | NueRev | Int8Rev |
|---|---|---|
| Network | two disc accumulators (128 → 256, shared weights, one per side), clipped squared ReLU, 512 → 64, policy and value heads | 4×32 residual tower trained for 8-bit weights and activations |
| Parameters | 70 081 | 88 395 |
| Steps | 50 000 (107 s), then 100 000 more at a lower rate | 46 500 (412 s) |
| Validation KL + MSE | 1.080 → 1.064 | **0.938** |
| Top-1 move agreement | 56.2 % → 57.0 % | **62.0 %** |

NueRev's validation score by step: the extra 100 000 steps on the same
positions gained 1.4 %.

```mermaid
xychart-beta
    title "NueRev validation KL + MSE by step (k)"
    x-axis ["1", "2.5", "5", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100", "110", "120", "130", "140", "150"]
    y-axis "KL + MSE" 1.0 --> 1.35
    line [1.298, 1.242, 1.192, 1.158, 1.124, 1.102, 1.090, 1.080, 1.076, 1.082, 1.080, 1.081, 1.067, 1.068, 1.069, 1.068, 1.069, 1.066]
```

Step 0 (untrained): 2.08. The browser has the step 50 000 weights.

Native round robin at 64 simulations per move, 32 random eight-ply openings
per pair, both colours (64 games per pair). Points of the row bot:

| | NueRev | Int8Rev | 4×32 | 6×48 |
|---|---:|---:|---:|---:|
| NueRev | | 18 | 6 | 3.5 |
| Int8Rev | 46 | | 16 | 9 |
| ZeroRev 4×32 | 58 | 48 | | 18.5 |
| ZeroRev 6×48 | 60.5 | 55 | 45.5 | |

In the browser NueRev searches about 90 times as many positions per second
as 6×48 (~136 000 simulations in 500 ms against ~1 500).

The students ran under the same MCTS as ZeroRev, whose network outputs a
softmax over all 64 squares. Theirs, trained with the illegal moves masked,
put 96–97 % of it on illegal squares (14 612 positions checked), so the
search saw priors summing to a few percent: in effect an exploration
constant 25–33 times too small. The engine now renormalises their policy
over the legal moves; every student result here predates that fix.

### Time per move

In the browser (Chromium, Apple M2 Max, 8 threads per bot), one game at a
time. 100 ms: 6 random eight-ply openings, every pair from each, both
colours (72 games). 500 ms: one opening per pair, both colours (12 games),
compared with the same 12 games at 100 ms. A bot may stop early once its
move is settled; at 100 ms the average search took 55–73 ms. Moves of every
game: [100 ms](docs/results/browser-100ms.csv),
[500 ms](docs/results/browser-500ms.csv).

| Bot | 100 ms, 72 games | 100 ms, same 12 games | 500 ms, 12 games |
|---|---:|---:|---:|
| ZeroRev 4×32 | **24/36** (66.7 %) | 4/6 | 3/6 |
| ZeroRev 6×48 | 21.5/36 (59.7 %) | 3.5/6 | **5/6** |
| NueRev | 13/36 (36.1 %) | 3/6 | 3/6 |
| Int8Rev | 13.5/36 (37.5 %) | 1.5/6 | 1/6 |

```mermaid
xychart-beta
    title "Score on the same 12 games, %: 100 ms then 500 ms per move"
    x-axis ["4×32 100", "4×32 500", "6×48 100", "6×48 500", "NueRev 100", "NueRev 500", "Int8Rev 100", "Int8Rev 500"]
    y-axis "%" 0 --> 100
    bar [67, 50, 58, 83, 50, 50, 25, 17]
```

Head to head at 100 ms: 4×32 beat 6×48 7–5; Int8Rev edged NueRev 6.5–5.5. At 500 ms 6×48 won 2–0 against both students and
drew 1–1 with 4×32; NueRev beat Int8Rev 2–0. Twelve games are a hint, not a
measurement: the larger network seems to gain from more time per move.

## Running it

Give this prompt to your AI coding agent:

```text
Set up this repository (browser Reversi with AlphaZero-style bots) on this
machine. Read AGENTS.md and the Justfile first.

1. The game: install Bazelisk (as `bazel`), Bun, and Rust nightly with
   rust-src and the wasm32-unknown-unknown target; run `bun install && bun dev`
   and open http://localhost:5173.
2. Training, only if I ask for it. Install just and uv, then
   `cd python && uv sync && uv run maturin develop --release --features python`
   and `uv run python -m train.test_smoke`. The backend follows the machine:
   - Apple Silicon Mac: MLX, self-play in Python.
   - Linux with an NVIDIA GPU: PyTorch on CUDA; build the Rust self-play with
     `just build-selfplay` and train with `REVERSI_SELFPLAY=rust`.
   Start with `just train <run>`, follow with `just logs <run>`, stop with
   `just stop <run>`. The run `zerorev` continues the shipped ZeroRev weights;
   a new name starts from scratch.
3. The training defaults fit the author's laptop (see the README). Fit them
   to my hardware before a long run (REVERSI_*_TEMP_*, REVERSI_GPU_CLOCK,
   REVERSI_SELFPLAY_RUST_ARGS) and watch memory, temperatures and throughput
   in the log for the first minutes.
4. A new champion reaches the browser after `bun run build:wasm`;
   `just vs-minimax 300 10 0.2` plays it against Minimax.
```

The training defaults are tuned for my laptop; on other hardware they are a
starting point:

| | Hardware | Default |
|---|---|---|
| GPU | RTX 3080 Laptop | slows down at 70 / 74 °C (soft / hard limit); clock capped at 1 100 MHz |
| CPU | Ryzen 9 5900HX, 16 threads | slows down at 85 / 90 °C; 12 search threads |
| RAM | 32 GB | 6 144 self-play games at once, ~6 GB |

By hand:

- Requirements as in step 1 of the prompt.
- Threads in the browser need the page served with
  `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp`. Vite sends both.

```sh
bun install && bun dev            # the game at http://localhost:5173
bun run build                     # production bundle in apps/web/dist
bun run install:browsers          # once, for the e2e tests
bazel test //... && bun run test:unit && bun run test:e2e
just fmt && just lint
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
