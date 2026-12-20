import { describe, expect, test } from 'bun:test';
import {
  applyMove,
  countDiscs,
  createInitialState,
  type GameState,
  passTurn,
} from '@reversi/core';
import { createZeroRevBot } from '../src/index';

/** Play first legal moves until at most `empties` squares are free. */
function positionWithEmpties(empties: number): GameState {
  let state = createInitialState();
  while (state.status !== 'finished') {
    const { black, white } = countDiscs(state.board);
    if (64 - black - white <= empties && state.legalMoves.length > 1) break;
    const move = state.legalMoves[0];
    state = move ? applyMove(state, move) : passTurn(state);
  }
  return state;
}

/** The disc difference for the side to move with best play, by brute force. */
function solve(state: GameState): number {
  if (state.status === 'finished') {
    const discs = countDiscs(state.board);
    const mover = state.currentPlayer;
    return discs[mover] - discs[mover === 'black' ? 'white' : 'black'];
  }
  if (state.legalMoves.length === 0) return -solve(passTurn(state));
  return Math.max(
    ...state.legalMoves.map((move) => -solve(applyMove(state, move))),
  );
}

describe('NueRev analysis', () => {
  test('gives every legal move a chance to win, the best one first', async () => {
    const bot = await createZeroRevBot(undefined, { network: 'nuerev' });
    const start = createInitialState();
    const first = await bot.analyzePosition(start, 100);
    expect(first.moves).toHaveLength(start.legalMoves.length);
    expect(first.depth).toBeGreaterThanOrEqual(2);
    expect(first.complete).toBe(false);
    for (const move of first.moves) {
      expect(move.solved).toBe(false);
      expect(Math.abs(move.score)).toBeLessThan(1);
    }
    const scores = first.moves.map((move) => move.score);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    expect(first.bestMove).toEqual(first.moves[0]?.position ?? null);

    // Asked again about the same position, it goes deeper.
    const second = await bot.analyzePosition(start, 300);
    expect(second.depth).toBeGreaterThan(first.depth);
  });

  test('plays the last squares out: the exact result of every move', async () => {
    const bot = await createZeroRevBot(undefined, { network: 'nuerev' });
    const endgame = positionWithEmpties(8);
    expect(endgame.legalMoves.length).toBeGreaterThan(1);
    const analysis = await bot.analyzePosition(endgame, 3000);
    expect(analysis.complete).toBe(true);
    expect(analysis.moves).toHaveLength(endgame.legalMoves.length);
    for (const move of analysis.moves) {
      expect(move.solved).toBe(true);
      expect(move.score).toBe(-solve(applyMove(endgame, move.position)));
    }
    expect(analysis.moves[0]?.score).toBe(solve(endgame));
  });
});

describe('ZeroRevBot', () => {
  test('plays the last 12 squares at once, without using its time', async () => {
    const bot = await createZeroRevBot();
    const budgetMs = 3000;

    // The last 12 squares are solved exactly.
    const endgame = positionWithEmpties(12);
    expect(endgame.status).not.toBe('finished');
    const started = performance.now();
    const move = await bot.chooseMove(endgame, budgetMs);
    expect(performance.now() - started).toBeLessThan(budgetMs / 4);
    expect(
      endgame.legalMoves.some((m) => m.row === move.row && m.col === move.col),
    ).toBe(true);
  });
});
