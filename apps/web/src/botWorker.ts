import { createMinimaxBot } from '@reversi/bot-minimax';
import { createZeroRevBot } from '@reversi/bot-zerorev';
import type {
  BotPlayer,
  GameState,
  NetworkBotMeta,
  PositionAnalysis,
} from '@reversi/core';
import type { WorkerBotId } from './workerBot';

let minimax: BotPlayer;
let int8rev: BotPlayer & { meta: NetworkBotMeta };
let nuerev: BotPlayer & { meta: NetworkBotMeta };
let zerorev: BotPlayer & { meta: NetworkBotMeta };
let zerorev6x48: BotPlayer & { meta: NetworkBotMeta };

// The page says how many threads this worker's searches may use.
const threads = Number(self.name) || 1;

void (async () => {
  try {
    [minimax, int8rev, nuerev, zerorev, zerorev6x48] = await Promise.all([
      createMinimaxBot('Minimax', { threads }),
      // Same engine as ZeroRev, other weights; they share its threads.
      createZeroRevBot(undefined, { threads, network: 'int8rev' }),
      createZeroRevBot(undefined, { threads, network: 'nuerev' }),
      createZeroRevBot(undefined, { threads }),
      createZeroRevBot(undefined, { threads, network: 'zerorev6x48' }),
    ]);
  } catch (err) {
    // Without this the page would wait for the bots forever.
    self.postMessage({ type: 'failed', error: String(err) });
    return;
  }
  self.postMessage({
    type: 'ready',
    int8rev: int8rev.meta,
    nuerev: nuerev.meta,
    zerorev: zerorev.meta,
    zerorev6x48: zerorev6x48.meta,
  });
})();

export type WorkerRequest = {
  id: number;
  bot: WorkerBotId;
  action: 'chooseMove' | 'analyzePosition';
  state: GameState;
  thinkMs: number;
};

self.addEventListener('message', async (e: MessageEvent<WorkerRequest>) => {
  const { id, bot, action, state, thinkMs } = e.data;
  const player = { minimax, int8rev, nuerev, zerorev, zerorev6x48 }[bot];
  try {
    if (action === 'chooseMove') {
      const position = await player.chooseMove(state, thinkMs);
      self.postMessage({ id, position });
    } else {
      const analysis: PositionAnalysis = await player.analyzePosition(
        state,
        thinkMs,
      );
      self.postMessage({ id, analysis });
    }
  } catch (err) {
    self.postMessage({ id, error: String(err) });
  }
});
