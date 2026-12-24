import {
  formatMoveLabel,
  getCanonicalLegalMoves,
  rotate180,
  toCanonical,
} from './checkers';
import type { DifficultyDepth, Evaluator, GameState, Move } from './types';

const WIN_SCORE = 100.0;

interface SearchContext {
  evaluator: Evaluator;
  nodes: number;
  maxNodes: number;
  deadline: number;
  aborted: boolean;
}

function orderMoves<T extends { captured: number[]; isPromotion: boolean }>(moves: T[]): T[] {
  if (moves.length <= 1) return moves;
  return moves.slice().sort((a, b) => {
    const scoreA = a.captured.length * 10 + (a.isPromotion ? 5 : 0);
    const scoreB = b.captured.length * 10 + (b.isPromotion ? 5 : 0);
    return scoreB - scoreA;
  });
}

function negamax(
  canonical: Int8Array,
  depth: number,
  alpha: number,
  beta: number,
  noProgressPlies: number,
  plyFromRoot: number,
  ctx: SearchContext,
): number {
  ctx.nodes++;
  if (ctx.nodes >= ctx.maxNodes || (ctx.nodes % 256 === 0 && performance.now() >= ctx.deadline)) {
    ctx.aborted = true;
    return ctx.evaluator.evaluateCanonical(canonical);
  }

  if (noProgressPlies >= 80) {
    return 0;
  }

  let myCount = 0;
  let oppCount = 0;
  for (let i = 0; i < 32; i++) {
    const p = canonical[i];
    if (p > 0) myCount++;
    else if (p < 0) oppCount++;
  }
  if (myCount === 0) return -(WIN_SCORE - plyFromRoot * 0.1);
  if (oppCount === 0) return WIN_SCORE - plyFromRoot * 0.1;

  const moves = getCanonicalLegalMoves(canonical);
  if (moves.length === 0) {
    return -(WIN_SCORE - plyFromRoot * 0.1);
  }

  // Quiescence extension: avoid stopping in the middle of a forced capture tactic
  const isCapturePosition = moves[0].captured.length > 0;
  if (depth <= 0 && (!isCapturePosition || plyFromRoot >= 10)) {
    return ctx.evaluator.evaluateCanonical(canonical);
  }

  const ordered = orderMoves(moves);
  let best = -Infinity;

  for (let i = 0; i < ordered.length; i++) {
    const move = ordered[i];
    const nextNoProgress = move.captured.length > 0 || move.isManMove ? 0 : noProgressPlies + 1;
    const score = -negamax(
      move.nextCanonical,
      depth - 1,
      -beta,
      -alpha,
      nextNoProgress,
      plyFromRoot + 1,
      ctx,
    );

    if (score > best) best = score;
    if (best > alpha) alpha = best;
    if (alpha >= beta) break;
    if (ctx.aborted) break;
  }

  return best;
}

export interface SearchResult {
  move: Move | null;
  score: number; // Black perspective normalized to [-1, 1]
  nodes: number;
  depthReached: number;
}

/**
 * Picks the best legal move for the current player using Negamax + Alpha-Beta pruning.
 * Depth 1 = pure 1-ply intuition; Depth 3 = balanced; Depth 5 = strong lookahead.
 */
export function pickBestMove(
  state: GameState,
  evaluator: Evaluator,
  depth: DifficultyDepth = 3,
  randomNoise = 0.002,
): SearchResult {
  if (state.winner !== null) {
    return { move: null, score: 0, nodes: 0, depthReached: 0 };
  }

  const canonical = toCanonical(state.board, state.turn);
  const cMoves = orderMoves(getCanonicalLegalMoves(canonical));

  if (cMoves.length === 0) {
    return { move: null, score: state.turn === 'black' ? -1 : 1, nodes: 1, depthReached: 0 };
  }

  const mapSq = state.turn === 'black' ? (s: number) => s : rotate180;
  const toRealMove = (cm: (typeof cMoves)[number]): Move => {
    const path = cm.path.map(mapSq);
    const captured = cm.captured.map(mapSq);
    const m: Move = {
      from: mapSq(cm.from),
      to: mapSq(cm.to),
      path,
      captured,
      isPromotion: cm.isPromotion,
    };
    m.label = formatMoveLabel(m);
    return m;
  };

  if (cMoves.length === 1) {
    const only = cMoves[0];
    const evalSide = -evaluator.evaluateCanonical(only.nextCanonical);
    return {
      move: toRealMove(only),
      score: state.turn === 'black' ? evalSide : -evalSide,
      nodes: 1,
      depthReached: 1,
    };
  }

  const maxNodes = depth === 1 ? 128 : depth === 3 ? 25000 : 80000;
  const timeBudgetMs = depth === 1 ? 100 : depth === 3 ? 600 : 1400;

  const ctx: SearchContext = {
    evaluator,
    nodes: 0,
    maxNodes,
    deadline: performance.now() + timeBudgetMs,
    aborted: false,
  };

  let bestScore = -Infinity;
  let bestMove = cMoves[0];

  for (let i = 0; i < cMoves.length; i++) {
    const move = cMoves[i];
    const nextNoProgress = move.captured.length > 0 || move.isManMove ? 0 : state.noProgressPlies + 1;
    let score: number;
    if (depth <= 1) {
      score = -evaluator.evaluateCanonical(move.nextCanonical);
      ctx.nodes++;
    } else {
      score = -negamax(
        move.nextCanonical,
        depth - 1,
        -Infinity,
        -bestScore + 1e-6,
        nextNoProgress,
        1,
        ctx,
      );
    }

    const jitter = randomNoise > 0 ? (Math.random() - 0.5) * randomNoise : 0;
    if (score + jitter > bestScore) {
      bestScore = score;
      bestMove = move;
    }
  }

  // Clamp forced win/loss scores to [-1, 1] for UI display
  const clampedSide = Math.max(-1, Math.min(1, bestScore));
  const evalBlack = state.turn === 'black' ? clampedSide : -clampedSide;

  return {
    move: toRealMove(bestMove),
    score: evalBlack,
    nodes: ctx.nodes,
    depthReached: depth,
  };
}

/**
 * Evaluates a position always from Black's perspective in [-1, 1]:
 * +1 means Black winning, -1 means White winning.
 */
export function evaluatePositionForBlack(state: GameState, evaluator: Evaluator): number {
  if (state.winner === 'black') return 1.0;
  if (state.winner === 'white') return -1.0;
  if (state.winner === 'draw') return 0.0;
  const sideScore = evaluator.evaluateCanonical(toCanonical(state.board, state.turn));
  return state.turn === 'black' ? sideScore : -sideScore;
}
