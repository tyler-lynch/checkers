import { describe, expect, it } from 'vitest';
import {
  applyMove,
  createInitialState,
  flipCanonical,
  getCanonicalLegalMoves,
  getLegalMoves,
  isDarkSquare,
  rotate180,
  rowColToSq,
  sqToAlgebraic,
  sqToRowCol,
  toCanonical,
} from '../checkers';
import { CheckersMLP, extractFeatures, heuristicEvaluateCanonical } from '../neuralNet';
import { pickBestMove } from '../aiPlayer';
import type { GameState } from '../types';

function emptyState(turn: 'black' | 'white' = 'black'): GameState {
  return {
    board: new Array<number>(32).fill(0),
    turn,
    noProgressPlies: 0,
    positionCounts: {},
    moveHistory: [],
    winner: null,
    winReason: null,
    ply: 0,
  };
}

describe('checkers coordinates & symmetry', () => {
  it('places a1 on a dark square and h1 on a light square', () => {
    expect(isDarkSquare(7, 0)).toBe(true); // a1
    expect(isDarkSquare(7, 7)).toBe(false); // h1
    expect(sqToAlgebraic(rowColToSq(7, 0))).toBe('a1');
    expect(sqToAlgebraic(0)).toBe('b8');
    expect(sqToAlgebraic(31)).toBe('g1');
  });

  it('has exact 180-degree rotation symmetry via 31 - sq', () => {
    for (let sq = 0; sq < 32; sq++) {
      const [r, c] = sqToRowCol(sq);
      const rotSq = rotate180(sq);
      const [rr, rc] = sqToRowCol(rotSq);
      expect(rr).toBe(7 - r);
      expect(rc).toBe(7 - c);
      expect(rotate180(rotSq)).toBe(sq);
    }
  });
});

describe('American Checkers rules', () => {
  it('starts with 7 legal opening moves for Black', () => {
    const state = createInitialState();
    const moves = getLegalMoves(state);
    expect(moves.length).toBe(7);
    expect(moves.every((m) => m.captured.length === 0)).toBe(true);
  });

  it('enforces mandatory captures over quiet moves', () => {
    const state = emptyState('black');
    state.board[rowColToSq(5, 2)] = 1; // Black man on c3
    state.board[rowColToSq(4, 3)] = -1; // White man on d4
    state.board[rowColToSq(6, 5)] = 1; // Another black man with quiet move

    const moves = getLegalMoves(state);
    expect(moves.length).toBe(1);
    expect(moves[0].captured).toEqual([rowColToSq(4, 3)]);
    expect(moves[0].to).toBe(rowColToSq(3, 4)); // e5
  });

  it('handles mandatory multi-jumps with branching paths', () => {
    const state = emptyState('black');
    state.board[rowColToSq(6, 1)] = 1; // b2
    state.board[rowColToSq(5, 2)] = -1; // c3
    state.board[rowColToSq(3, 4)] = -1; // e5
    state.board[rowColToSq(3, 2)] = -1; // c5

    const moves = getLegalMoves(state);
    expect(moves.length).toBe(2);
    expect(moves.every((m) => m.captured.length === 2)).toBe(true);
    expect(moves.every((m) => m.path.length === 3)).toBe(true);
  });

  it('uses sentinel so a king cannot jump the same enemy piece twice in a loop', () => {
    const state = emptyState('black');
    state.board[rowColToSq(4, 3)] = 2; // Black king on d4
    // Square of 4 white men forming a cycle
    state.board[rowColToSq(3, 2)] = -1; // c5
    state.board[rowColToSq(3, 4)] = -1; // e5
    state.board[rowColToSq(5, 2)] = -1; // c3
    state.board[rowColToSq(5, 4)] = -1; // e3

    const moves = getLegalMoves(state);
    expect(moves.length).toBeGreaterThan(0);
    for (const m of moves) {
      const uniqueCaps = new Set(m.captured);
      expect(uniqueCaps.size).toBe(m.captured.length);
    }
  });

  it('crowning during a jump immediately ends the turn (no backward continuation jump)', () => {
    const state = emptyState('black');
    state.board[rowColToSq(2, 3)] = 1; // Black man on d6
    state.board[rowColToSq(1, 2)] = -1; // White man on c7 -> jump lands on b8 (king row!)
    state.board[rowColToSq(1, 0)] = -1; // White man on a7 (would be jumpable if king kept jumping!)

    const moves = getLegalMoves(state);
    expect(moves.length).toBe(1);
    expect(moves[0].to).toBe(rowColToSq(0, 1)); // b8
    expect(moves[0].isPromotion).toBe(true);
    expect(moves[0].captured.length).toBe(1);
  });

  it('declares draw under the 40-move (80-ply) no-progress rule', () => {
    const state = emptyState('black');
    state.board[rowColToSq(4, 3)] = 2;
    state.board[rowColToSq(1, 0)] = -2;
    state.noProgressPlies = 79;

    const moves = getLegalMoves(state);
    const next = applyMove(state, moves[0]);
    expect(next.winner).toBe('draw');
    expect(next.winReason).toContain('40-move');
  });

  it('declares draw on threefold repetition', () => {
    let state = emptyState('black');
    state.board[rowColToSq(4, 3)] = 2;
    state.board[rowColToSq(0, 7)] = -2;
    const b1 = rowColToSq(4, 3);
    const b2 = rowColToSq(3, 4);
    const w1 = rowColToSq(0, 7);
    const w2 = rowColToSq(1, 6);

    const step = (from: number, to: number) => {
      const m = getLegalMoves(state).find((mv) => mv.from === from && mv.to === to)!;
      expect(m).toBeDefined();
      state = applyMove(state, m);
    };

    // Initial position already seen? Seed it
    state = { ...state, positionCounts: { [`B:${state.board.map((v) => v + 2).join('')}`]: 1 } };
    step(b1, b2);
    step(w1, w2);
    step(b2, b1);
    step(w2, w1); // 2nd occurrence
    step(b1, b2);
    step(w1, w2);
    step(b2, b1);
    step(w2, w1); // 3rd occurrence
    expect(state.winner).toBe('draw');
    expect(state.winReason).toContain('repetition');
  });

  it('flips canonical board correctly across turns', () => {
    const state = createInitialState();
    const canonB = toCanonical(state.board, 'black');
    const moves = getCanonicalLegalMoves(canonB);
    expect(moves.length).toBe(7);
    const nextBlackFromFlip = flipCanonical(moves[0].nextCanonical);
    expect(nextBlackFromFlip.length).toBe(32);
  });
});

describe('neural net, features, and AI search', () => {
  it('extracts exact 136 features matching specification', () => {
    const state = createInitialState();
    const canon = toCanonical(state.board, 'black');
    const feat = extractFeatures(canon);

    expect(feat.length).toBe(136);
    expect(feat[128]).toBeCloseTo(1.0, 5); // 12 my men
    expect(feat[129]).toBeCloseTo(0.0, 5); // 0 my kings
    expect(feat[130]).toBeCloseTo(1.0, 5); // 12 opp men
    expect(feat[131]).toBeCloseTo(0.0, 5); // 0 opp kings
    expect(feat[132]).toBeCloseTo(0.0, 5); // material diff = 0
    expect(feat[133]).toBeCloseTo(1.0, 5); // 4 back row black
    expect(feat[134]).toBeCloseTo(1.0, 5); // 4 back row white
    expect(feat[135]).toBeCloseTo(1.0, 5); // 24 total pieces
  });

  it('round-trips MLP weights via JSON with identical inference', () => {
    const net = new CheckersMLP([136, 16, 8, 1]);
    const canon = toCanonical(createInitialState().board, 'black');
    const y1 = net.evaluateCanonical(canon);
    const restored = CheckersMLP.fromJSON(net.toJSON({ name: 'Test Net', generation: 5 }));
    const y2 = restored.evaluateCanonical(canon);

    expect(y1).toBeGreaterThanOrEqual(-1);
    expect(y1).toBeLessThanOrEqual(1);
    expect(Math.abs(y1 - y2)).toBeLessThan(1e-4);
  });

  it('heuristic evaluates symmetrical initial position as 0', () => {
    const state = createInitialState();
    expect(heuristicEvaluateCanonical(toCanonical(state.board, 'black'))).toBeCloseTo(0, 5);
  });

  it('alpha-beta AI takes a winning capture move immediately', () => {
    const state = emptyState('black');
    state.board[rowColToSq(4, 3)] = 2; // Black king on d4
    state.board[rowColToSq(3, 4)] = -1; // Last white man on e5

    const res = pickBestMove(
      state,
      { name: 'Heuristic', evaluateCanonical: heuristicEvaluateCanonical },
      3,
      0,
    );
    expect(res.move).not.toBeNull();
    expect(res.move!.captured).toEqual([rowColToSq(3, 4)]);
    const after = applyMove(state, res.move!);
    expect(after.winner).toBe('black');
  });
});
