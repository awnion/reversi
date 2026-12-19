# AGENTS.md

Browser Reversi (Othello) with bots: TypeScript UI, Rust engines compiled to
WASM, and a Python self-play training pipeline (MLX or PyTorch).

## Layout

- `rust/minimax`, `rust/mcts`, `rust/nn` — bitboard engine, MCTS, NN inference
- `rust/alphazero`, `rust/zerorev` — WASM bot crates; each embeds
  `weights/<bot>/champion.bin` via `include_bytes!`. `alphazero` is the March
  2026 prototype, kept for history and not offered in the web app (see
  `weights/alphazero/README.md`)
- `packages/core` — game rules; `packages/board-ui` — DOM board;
  `packages/bot` — greedy bot; `packages/bot-{minimax,alphazero,zerorev}` — TS
  wrappers around the WASM crates
- `apps/web` — Vite app; bots run in a Web Worker (`src/botWorker.ts`)
- `e2e` — Playwright specs against the production bundle
- `python/train` — training loop, backends, tournament, export (uv project,
  not in Bazel)
- `tools/` — `build_wasm.sh` (Bazel → `packages/bot-*/wasm`) and the workspace
  status script

## Skills

Agent skills live in `.agents/skills/` (`.claude/skills` links there).
`frontend-design` is Anthropic's design skill: read it before changing the UI
in `apps/web` or `packages/board-ui`. The interface is deliberately minimal —
the board, the two player columns, one status line.

## Build system

Two layers with a hard boundary:

- **Bazel** (bzlmod, version in `.bazelversion`) compiles Rust and produces the
  WASM bots — nothing else. `apps/`, `packages/`, `e2e/` and `python/` are in
  `.bazelignore`; do not add `BUILD.bazel` files or JS rules there.
- **Bun** owns everything JS/TS: dependencies (`bun.lock`), scripts, unit tests
  (`bun test`), Vite for dev/build.

The bridge is `tools/build_wasm.sh` (`bun run build:wasm`): it runs
`bazel build //rust/<bot>:wasm` and copies the wasm-bindgen output into
`packages/bot-<bot>/wasm/` (gitignored), which the TS wrappers import as
`../wasm/reversi_<bot>.js`.

One deliberate exception to "Bazel builds Rust": the WASM bots also get a
multi-threaded build in `packages/bot-<bot>/wasm-threads/` (feature `threads`:
the network bots share one search tree between Web Workers, Minimax splits the
root moves between them). It needs the standard library
rebuilt with atomics, which rules_rust cannot do, so the same script builds it
with `cargo +nightly -Z build-std` and the wasm-bindgen CLI that Bazel built.
Nightly Rust is fine in this project. The page loads the threaded build only
when it is cross-origin isolated (COOP/COEP headers, set in
`apps/web/vite.config.ts`); otherwise the bots search on one thread. Any host
serving the bundle must send the same two headers to get threads; for
Cloudflare Pages `apps/web/public/_headers` does that.

```sh
bun install
bun dev                                # build wasm + Vite dev server
bun run build                          # build wasm + production bundle
bun run deploy                         # build + publish to lirev.pages.dev
bun run deploy:preview                 # build + preview URL for the branch
bazel test //...                       # Rust tests
bun run test:unit                      # build wasm + bun test
bun run test:e2e                       # Playwright against the bundle
bazel build --config=clippy //rust/... # clippy
just lint / just fmt                   # biome, tsc, ruff, rustfmt, taplo
```

- e2e tests need `bun run install:browsers` once.
- Bazel defaults to `-c opt` (the bots are compute-bound); `--config=dbg` for
  debug builds.
- `BUILD_DATE` is stamped into the WASM bots from `tools/workspace_status.sh`.
- After changing Rust code, rerun `bun run build:wasm`; Vite and `bun test`
  only see the copied output.
- `bun test` and `just vs-minimax` run outside a browser and always use the
  single-threaded build; threads are exercised by the e2e tests.

## Conventions

- TS packages export sources directly (`"main": "./src/index.ts"`); `tsc -b`
  is used for typechecking only.
- Unit tests live in `<pkg>/test/*.test.ts` and import from `bun:test` — the
  only test runner; do not add vitest/jest. DOM tests register happy-dom
  inside the file (see `packages/board-ui/test`), not globally: the WASM bot
  tests need Bun's native `fetch`. Real browsers are covered by `e2e/`.
- Rust deps: `Cargo.toml` + `Cargo.lock` are the source of truth
  (crate_universe). `wasm-bindgen` must stay at the exact version bundled with
  `rules_rust_wasm_bindgen`.
- Adding a bot: crate in `rust/<bot>` (add to the Cargo workspace, to
  `crate.from_cargo` manifests in `MODULE.bazel` and to `tools/build_wasm.sh`),
  wrapper package in `packages/bot-<bot>`, weights in `weights/<bot>/`, and
  register it in `apps/web/src/botWorker.ts`.
- Lint: biome (TS/JSON), clippy + rustfmt (nightly features, see
  `rustfmt.toml`), ruff (Python), taplo (TOML). Non-null assertions are
  rejected by biome.

## Training (Python, outside Bazel)

```sh
cd python && uv sync && uv run maturin develop --release --features python
just train <run> / just logs <run> / just stop <run> / just tournament <run>
```

- **Two ML backends, one loop.** `python/train/backend/` implements the same
  small interface twice: MLX on Apple Silicon, PyTorch on Linux/CUDA (chosen by
  platform; override with `REVERSI_BACKEND=mlx|torch`). Everything else is
  shared: batched self-play and tournaments run in Rust (`rust/mcts`), and
  `train/loop.py` must stay free of framework imports.
- **Checkpoints are framework-neutral.** `.npz` and `.bin` hold named float32
  arrays in the canonical (MLX) layout described in `train/weights.py`; a run
  trained on one machine continues on the other. The Rust inference code
  (`rust/nn`, browser bots) reads the same `.bin`. `train.test_smoke` checks
  the backend against the Rust inference; run it on each machine after
  touching a backend or the format.
- **Remote machine:** `just setup-remote <host>`, `just push-run <host> <run>`,
  `just train-remote <host> <run>` (forwards the local `REVERSI_SELFPLAY`),
  `just pull-run <host> <run>`.
- **Rust self-play (CUDA only).** `rust/trainer` builds
  `reversi-selfplay`, which replaces the Python self-play processes with one
  process: search threads over `rust/mcts` pools and one GPU thread running
  the network on libtorch (tch, BatchNorm folded, half precision). It writes
  the same replay shards and follows the same weights, cooldown and thermal
  rules. It is outside Bazel and the Cargo workspace and links the venv's
  torch (`just build-selfplay`; tch is pinned to that torch version). Used
  whenever it is built and CUDA works (`REVERSI_SELFPLAY=auto`, the default;
  `python` forces the Python processes; the Mac always uses Python);
  the learner runs `reversi-selfplay check` first, restarts the process if it
  dies and falls back to Python self-play. Extra flags:
  `REVERSI_SELFPLAY_RUST_ARGS`. Tests: `cargo test` in `rust/trainer` and
  `uv run python -m train.test_selfplay_rs` (parity, shards, shutdown, game
  statistics); throughput: `just bench-selfplay <weights.bin>`.
- **GPU clock cap.** `just train` locks the NVIDIA clock at
  `REVERSI_GPU_CLOCK` MHz (default 1100, `0` removes the cap) when sudo
  needs no password. Under the thermal limits a capped laptop GPU runs
  self-play about twice as fast as an uncapped one that keeps getting paused.
- **The run fits itself to the machine; the code is the same everywhere.**
  At startup `train/hardware.py` probes the backend, accelerators, memory,
  performance cores and sensors (one `[system] hardware` log line) and plans
  one self-play process per accelerator, the learner's included, two cores
  for the learner and the rest split between the processes (pinned on
  Linux), and the replay size from the memory (at most 8M). While it runs,
  `train/autotune.py` moves the games in play by ±25 % a minute and keeps a
  change that raises the KPI (positions written and trained on per second)
  by more than 3 %, saving the value in `weights/<run>/autotune.json`; it
  slows the self-play on the learner's accelerator while the learner falls
  behind; and it logs a `[tune] minute` line with the KPI, utilization and
  what limits it. Self-play processes follow `selfplay<i>.control` in the
  run directory. Environment variables only override:
  `REVERSI_SELFPLAY_GPUS`, `REVERSI_LEARNER_CPUS` / `REVERSI_SELFPLAY_CPUS`,
  `REVERSI_REPLAY_SIZE`, and the learner's `REVERSI_BATCH_SIZE` /
  `REVERSI_TRAIN_RATIO` / `REVERSI_LR_SCALE` (default 512 / 100 / 1;
  1024 / 200 / 1.41 keeps the sample reuse and halves the learner's cost per
  position).

A run is named by the `just train` argument and writes to `weights/<run>/`; a
run named after a bot (`zerorev`, `alphazero`) trains the weights that bot
embeds; the run `ramo0` trains the Ramo0 network that the ZeroRev engine
also embeds. `weights/gladiator0/` holds the frozen Gladiator0 opponent. Do not
delete or rewrite files under `weights/` (checkpoints, replay buffers,
`champion.bin`) unless asked; a training run may be in progress
(`weights/<run>/train.pid`).
