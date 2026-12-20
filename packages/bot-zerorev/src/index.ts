import type {
  BotPlayer,
  GameState,
  MoveEval,
  NetworkBotMeta,
  Position,
  PositionAnalysis,
} from '@reversi/core';

/** Raw shape of the JSON returned by the WASM `meta()`. */
interface WasmMeta {
  build_date: string;
  champion: {
    run: string;
    date: string;
    time?: string;
    loss: number | null;
    win_rate?: number | null;
    backend?: string;
  };
}

function toBitboards(state: GameState) {
  let blackLow = 0,
    blackHigh = 0;
  let whiteLow = 0,
    whiteHigh = 0;
  for (let idx = 0; idx < 64; idx++) {
    const cell = state.board[idx];
    if (cell === 'black') {
      if (idx < 32) blackLow |= 1 << idx;
      else blackHigh |= 1 << (idx - 32);
    } else if (cell === 'white') {
      if (idx < 32) whiteLow |= 1 << idx;
      else whiteHigh |= 1 << (idx - 32);
    }
  }
  return {
    blackLow: blackLow >>> 0,
    blackHigh: blackHigh >>> 0,
    whiteLow: whiteLow >>> 0,
    whiteHigh: whiteHigh >>> 0,
  };
}

/** The networks embedded in the engine. */
export type ZeroRevNetwork =
  'champion' | 'gladiator0' | 'ramo0' | 'zerorev6x48' | 'nuerev' | 'int8rev';

export interface ZeroRevOptions {
  /** Threads to search on, where the page allows it. Default: one. */
  threads?: number;
  /** Which embedded network plays. Default: the current champion. */
  network?: ZeroRevNetwork;
}

const DEFAULT_NAMES: Record<ZeroRevNetwork, string> = {
  champion: 'ZeroRev 4×32',
  gladiator0: 'Gladiator0',
  ramo0: 'Ramo0',
  zerorev6x48: 'ZeroRev 6×48',
  nuerev: 'NueRev',
  int8rev: 'Int8Rev',
};

/**
 * Load the WASM engine. A cross-origin isolated page may share memory between
 * workers, so there the search runs on a pool of threads working on one tree;
 * everywhere else the single-threaded build is used.
 */
async function initEngine(threads: number) {
  if (threads > 1 && globalThis.crossOriginIsolated) {
    const engine = await import('../wasm-threads/reversi_zerorev.js');
    await engine.default();
    await engine.initThreadPool(threads);
    return engine;
  }
  const engine = await import('../wasm/reversi_zerorev.js');
  await engine.default();
  return engine;
}

/**
 * The engine, loaded once per thread count: every bot made in this worker
 * shares it (and its thread pool, which can only be started once).
 */
const engines = new Map<number, ReturnType<typeof initEngine>>();

function loadEngine(threads: number) {
  let engine = engines.get(threads);
  if (!engine) {
    engine = initEngine(threads);
    // A failed load may be retried.
    engine.catch(() => engines.delete(threads));
    engines.set(threads, engine);
  }
  return engine;
}

export async function createZeroRevBot(
  name?: string,
  options: ZeroRevOptions = {},
): Promise<BotPlayer & { meta: NetworkBotMeta }> {
  const network = options.network ?? 'champion';
  const engine = await loadEngine(Math.max(1, options.threads ?? 1));
  const wasm = new engine.ZeroRevBot(network);
  const m: WasmMeta = JSON.parse(engine.meta(network));
  const displayName = name ?? `${DEFAULT_NAMES[network]} (${m.build_date})`;

  return {
    name: displayName,
    meta: {
      buildDate: m.build_date,
      run: m.champion.run,
      trainedOn: m.champion.date,
      trainedAt: m.champion.time,
      loss: m.champion.loss,
      winRate: m.champion.win_rate ?? null,
      threads: engine.search_threads(),
    },

    async chooseMove(state: GameState, timeLimitMs: number): Promise<Position> {
      const { blackLow, blackHigh, whiteLow, whiteHigh } = toBitboards(state);
      const moveIdx = wasm.choose_move(
        blackLow,
        blackHigh,
        whiteLow,
        whiteHigh,
        state.currentPlayer === 'black',
        timeLimitMs,
      );
      if (moveIdx === -1) {
        throw new Error(`${displayName} could not find a valid move`);
      }
      return { row: Math.floor(moveIdx / 8), col: moveIdx % 8 };
    },

    async analyzePosition(
      state: GameState,
      timeLimitMs: number,
    ): Promise<PositionAnalysis> {
      const { blackLow, blackHigh, whiteLow, whiteHigh } = toBitboards(state);
      if (network === 'nuerev') {
        // Layout: [depth, square, value, solved, square, value, solved, ...]
        const raw = wasm.analyze_moves(
          blackLow,
          blackHigh,
          whiteLow,
          whiteHigh,
          state.currentPlayer === 'black',
          timeLimitMs,
        );
        const depth = raw[0] ?? 0;
        const moves: MoveEval[] = [];
        for (let i = 1; i + 2 < raw.length; i += 3) {
          const idx = raw[i] as number;
          moves.push({
            position: { row: Math.floor(idx / 8), col: idx % 8 },
            score: raw[i + 1] as number,
            depth,
            solved: raw[i + 2] === 1,
          });
        }
        // A won game first, a lost game last; between them, the chances.
        const rank = (move: MoveEval) =>
          move.solved
            ? Math.sign(move.score) * 2 + move.score / 100
            : move.score;
        moves.sort((a, b) => rank(b) - rank(a));
        const best = moves[0];
        return {
          bestMove: best?.position ?? null,
          score: best?.score ?? 0,
          depth,
          moves,
          value: wasm.last_value(),
          complete: wasm.analysis_complete(),
        };
      }
      const policyArr = wasm.analyze_position(
        blackLow,
        blackHigh,
        whiteLow,
        whiteHigh,
        state.currentPlayer === 'black',
        timeLimitMs,
      );

      const moves: MoveEval[] = [];
      for (let i = 0; i < 64; i++) {
        const score = policyArr[i];
        if (score !== undefined && score > 0) {
          moves.push({
            position: { row: Math.floor(i / 8), col: i % 8 },
            score,
            depth: 0,
          });
        }
      }
      moves.sort((a, b) => b.score - a.score);

      const best = moves[0];
      return {
        bestMove: best?.position ?? null,
        score: best?.score ?? 0,
        depth: 0,
        moves,
        simulations: wasm.last_simulations(),
        value: wasm.last_value(),
        complete: wasm.analysis_complete(),
      };
    },

    destroy() {
      wasm.free();
    },
  };
}
