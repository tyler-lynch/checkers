import type { GameState, Move, Player, Winner } from './types';

// Directions in canonical view (my men move UP, dr = -1)
// 0: up-left, 1: up-right, 2: down-left, 3: down-right
const DR = [-1, -1, 1, 1] as const;
const DC = [-1, 1, -1, 1] as const;

export const CENTER_SQUARES = new Set([9, 10, 13, 14, 17, 18, 21, 22]);
export const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] as const;

export const STEP_DST: number[][] = [];
export const JUMP_MID: number[][] = [];
export const JUMP_DST: number[][] = [];

for (let sq = 0; sq < 32; sq++) {
  const row = sq >> 2;
  const col = (sq % 4) * 2 + (row % 2 === 0 ? 1 : 0);
  const steps: number[] = [-1, -1, -1, -1];
  const mids: number[] = [-1, -1, -1, -1];
  const dsts: number[] = [-1, -1, -1, -1];

  for (let d = 0; d < 4; d++) {
    const nr = row + DR[d];
    const nc = col + DC[d];
    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
      steps[d] = nr * 4 + (nc >> 1);
    }
    const jr = row + 2 * DR[d];
    const jc = col + 2 * DC[d];
    if (jr >= 0 && jr < 8 && jc >= 0 && jc < 8) {
      mids[d] = nr * 4 + (nc >> 1);
      dsts[d] = jr * 4 + (jc >> 1);
    }
  }

  STEP_DST.push(steps);
  JUMP_MID.push(mids);
  JUMP_DST.push(dsts);
}

export function sqToRowCol(sq: number): [number, number] {
  const row = sq >> 2;
  const col = (sq % 4) * 2 + (row % 2 === 0 ? 1 : 0);
  return [row, col];
}

export function rowColToSq(row: number, col: number): number {
  if (row < 0 || row > 7 || col < 0 || col > 7) return -1;
  if ((row + col) % 2 === 0) return -1;
  return row * 4 + (col >> 1);
}

export function isDarkSquare(row: number, col: number): boolean {
  return (row + col) % 2 === 1;
}

export function rotate180(sq: number): number {
  return 31 - sq;
}

export function sqToAlgebraic(sq: number): string {
  const [row, col] = sqToRowCol(sq);
  return `${FILES[col]}${8 - row}`;
}

export function sqToPdn(sq: number): number {
  // Standard American Checkers numbering 1..32 from top-left dark square
  return sq + 1;
}

export function opponentOf(player: Player): Player {
  return player === 'black' ? 'white' : 'black';
}

export function createInitialBoard(): number[] {
  const board = new Array<number>(32).fill(0);
  for (let i = 0; i < 12; i++) {
    board[i] = -1; // White men on top ranks (rows 0..2)
  }
  for (let i = 20; i < 32; i++) {
    board[i] = 1; // Black men on bottom ranks (rows 5..7)
  }
  return board;
}

export function positionKey(board: number[], turn: Player): string {
  let s = turn === 'black' ? 'B:' : 'W:';
  for (let i = 0; i < 32; i++) {
    s += board[i] + 2; // maps -2..2 to 0..4
  }
  return s;
}

export function createInitialState(): GameState {
  const board = createInitialBoard();
  const key = positionKey(board, 'black');
  return {
    board,
    turn: 'black',
    noProgressPlies: 0,
    positionCounts: { [key]: 1 },
    moveHistory: [],
    winner: null,
    winReason: null,
    ply: 0,
  };
}

export function cloneState(state: GameState): GameState {
  return {
    board: state.board.slice(),
    turn: state.turn,
    noProgressPlies: state.noProgressPlies,
    positionCounts: { ...state.positionCounts },
    moveHistory: state.moveHistory.slice(),
    winner: state.winner,
    winReason: state.winReason,
    ply: state.ply,
  };
}

/**
 * Converts a real-orientation board into canonical side-to-move orientation:
 * Current player's pieces are +1 (man) / +2 (king) moving UP toward squares 0..3.
 */
export function toCanonical(board: number[], turn: Player): Int8Array {
  const out = new Int8Array(32);
  if (turn === 'black') {
    for (let i = 0; i < 32; i++) {
      out[i] = board[i];
    }
  } else {
    for (let i = 0; i < 32; i++) {
      out[i] = -board[31 - i];
    }
  }
  return out;
}

export function fromCanonical(canonical: Int8Array | number[], turn: Player): number[] {
  const out = new Array<number>(32);
  if (turn === 'black') {
    for (let i = 0; i < 32; i++) {
      out[i] = canonical[i];
    }
  } else {
    for (let i = 0; i < 32; i++) {
      out[i] = -canonical[31 - i];
    }
  }
  return out;
}

/**
 * Flips a canonical board (after a move) into the next player's canonical perspective.
 */
export function flipCanonical(afterMove: Int8Array | number[]): Int8Array {
  const out = new Int8Array(32);
  for (let i = 0; i < 32; i++) {
    out[i] = -afterMove[31 - i];
  }
  return out;
}

export interface CanonicalMove {
  from: number;
  to: number;
  path: number[];
  captured: number[];
  isPromotion: boolean;
  isManMove: boolean;
  nextCanonical: Int8Array;
}

function exploreJumps(
  board: Int8Array,
  currSq: number,
  piece: number,
  path: number[],
  captured: number[],
  outMoves: CanonicalMove[],
  startSq: number,
  wasMan: boolean,
): void {
  const maxDirs = piece === 2 ? 4 : 2;
  let foundContinuation = false;

  for (let d = 0; d < maxDirs; d++) {
    const mid = JUMP_MID[currSq][d];
    const dst = JUMP_DST[currSq][d];
    if (mid < 0 || dst < 0) continue;

    const midVal = board[mid];
    // Opponent piece is -1 or -2 (sentinel -3 cannot be jumped again!)
    if ((midVal === -1 || midVal === -2) && board[dst] === 0) {
      foundContinuation = true;

      board[currSq] = 0;
      board[mid] = -3;
      const promotedNow = piece === 1 && dst < 4;
      const newPiece = promotedNow ? 2 : piece;
      board[dst] = newPiece;

      path.push(dst);
      captured.push(mid);

      if (promotedNow) {
        // American Checkers: reaching king row during a jump IMMEDIATELY ends the turn
        const finished = new Int8Array(board);
        for (let i = 0; i < 32; i++) {
          if (finished[i] === -3) finished[i] = 0;
        }
        outMoves.push({
          from: startSq,
          to: dst,
          path: path.slice(),
          captured: captured.slice(),
          isPromotion: true,
          isManMove: wasMan,
          nextCanonical: flipCanonical(finished),
        });
      } else {
        exploreJumps(board, dst, newPiece, path, captured, outMoves, startSq, wasMan);
      }

      path.pop();
      captured.pop();
      board[dst] = 0;
      board[mid] = midVal;
      board[currSq] = piece;
    }
  }

  if (!foundContinuation && captured.length > 0) {
    const finished = new Int8Array(board);
    for (let i = 0; i < 32; i++) {
      if (finished[i] === -3) finished[i] = 0;
    }
    outMoves.push({
      from: startSq,
      to: currSq,
      path: path.slice(),
      captured: captured.slice(),
      isPromotion: false,
      isManMove: wasMan,
      nextCanonical: flipCanonical(finished),
    });
  }
}

/**
 * Generates all legal moves for a canonical board (current player is +1/+2 moving UP).
 * Enforces mandatory captures, mandatory multi-jumps, -3 sentinel, and crowning-ends-turn.
 */
export function getCanonicalLegalMoves(canonical: Int8Array | number[]): CanonicalMove[] {
  const board = canonical instanceof Int8Array ? new Int8Array(canonical) : Int8Array.from(canonical);
  const jumpMoves: CanonicalMove[] = [];

  for (let sq = 0; sq < 32; sq++) {
    const piece = board[sq];
    if (piece !== 1 && piece !== 2) continue;
    exploreJumps(board, sq, piece, [sq], [], jumpMoves, sq, piece === 1);
  }

  if (jumpMoves.length > 0) {
    return jumpMoves;
  }

  const stepMoves: CanonicalMove[] = [];
  for (let sq = 0; sq < 32; sq++) {
    const piece = board[sq];
    if (piece !== 1 && piece !== 2) continue;
    const maxDirs = piece === 2 ? 4 : 2;
    for (let d = 0; d < maxDirs; d++) {
      const dst = STEP_DST[sq][d];
      if (dst < 0 || board[dst] !== 0) continue;

      const isPromotion = piece === 1 && dst < 4;
      const after = new Int8Array(board);
      after[sq] = 0;
      after[dst] = isPromotion ? 2 : piece;

      stepMoves.push({
        from: sq,
        to: dst,
        path: [sq, dst],
        captured: [],
        isPromotion,
        isManMove: piece === 1,
        nextCanonical: flipCanonical(after),
      });
    }
  }

  return stepMoves;
}

export function formatMoveLabel(move: Pick<Move, 'path' | 'captured'>): string {
  const sep = move.captured.length > 0 ? 'x' : '-';
  return move.path.map(sqToPdn).join(sep);
}

export function getLegalMoves(state: GameState): Move[] {
  if (state.winner !== null) return [];
  const canonical = toCanonical(state.board, state.turn);
  const cMoves = getCanonicalLegalMoves(canonical);
  const mapSq = state.turn === 'black' ? (s: number) => s : rotate180;

  return cMoves.map((cm) => {
    const path = cm.path.map(mapSq);
    const captured = cm.captured.map(mapSq);
    const move: Move = {
      from: mapSq(cm.from),
      to: mapSq(cm.to),
      path,
      captured,
      isPromotion: cm.isPromotion,
    };
    move.label = formatMoveLabel(move);
    return move;
  });
}

/**
 * Returns legal moves filtered to a partial multi-jump prefix (real-orientation squares).
 */
export function getMovesForPrefix(legalMoves: Move[], prefix: number[]): Move[] {
  if (prefix.length === 0) return legalMoves;
  return legalMoves.filter((m) => {
    if (m.path.length < prefix.length) return false;
    for (let i = 0; i < prefix.length; i++) {
      if (m.path[i] !== prefix[i]) return false;
    }
    return true;
  });
}

export function hasMandatoryJump(state: GameState): boolean {
  const moves = getLegalMoves(state);
  return moves.length > 0 && moves[0].captured.length > 0;
}

export function countPieces(board: Int8Array | number[]): {
  blackMen: number;
  blackKings: number;
  whiteMen: number;
  whiteKings: number;
} {
  let blackMen = 0;
  let blackKings = 0;
  let whiteMen = 0;
  let whiteKings = 0;
  for (let i = 0; i < 32; i++) {
    const p = board[i];
    if (p === 1) blackMen++;
    else if (p === 2) blackKings++;
    else if (p === -1) whiteMen++;
    else if (p === -2) whiteKings++;
  }
  return { blackMen, blackKings, whiteMen, whiteKings };
}

export function getCanonicalTerminalStatus(
  canonical: Int8Array | number[],
  noProgressPlies: number,
  maxPlies?: number,
): 'ongoing' | 'win' | 'loss' | 'draw' {
  let myCount = 0;
  let oppCount = 0;
  for (let i = 0; i < 32; i++) {
    const p = canonical[i];
    if (p > 0) myCount++;
    else if (p < 0) oppCount++;
  }
  if (myCount === 0) return 'loss';
  if (oppCount === 0) return 'win';
  if (noProgressPlies >= 80) return 'draw';
  if (maxPlies !== undefined && maxPlies <= 0) return 'draw';

  const moves = getCanonicalLegalMoves(canonical);
  if (moves.length === 0) return 'loss';
  return 'ongoing';
}

export function applyMove(state: GameState, move: Move, evalBlack = 0): GameState {
  const nextBoard = state.board.slice();
  const movingPiece = nextBoard[move.from];
  const isManMove = Math.abs(movingPiece) === 1;

  nextBoard[move.from] = 0;
  for (const capSq of move.captured) {
    nextBoard[capSq] = 0;
  }

  let finalPiece = movingPiece;
  if (move.isPromotion) {
    finalPiece = movingPiece > 0 ? 2 : -2;
  } else if (state.turn === 'black' && movingPiece === 1 && move.to < 4) {
    finalPiece = 2;
  } else if (state.turn === 'white' && movingPiece === -1 && move.to >= 28) {
    finalPiece = -2;
  }
  nextBoard[move.to] = finalPiece;

  const nextTurn = opponentOf(state.turn);
  const nextNoProgress = move.captured.length > 0 || isManMove ? 0 : state.noProgressPlies + 1;
  const key = positionKey(nextBoard, nextTurn);
  const nextCounts = { ...state.positionCounts };
  nextCounts[key] = (nextCounts[key] ?? 0) + 1;

  const label = move.label ?? formatMoveLabel(move);
  const nextHistory = [
    ...state.moveHistory,
    {
      move: { ...move, label },
      player: state.turn,
      evalBlack,
      label,
    },
  ];

  let winner: Winner = null;
  let winReason: string | null = null;

  const counts = countPieces(nextBoard);
  const oppPieces = nextTurn === 'black' ? counts.blackMen + counts.blackKings : counts.whiteMen + counts.whiteKings;

  if (oppPieces === 0) {
    winner = state.turn;
    winReason = 'Captured all enemy pieces';
  } else {
    const nextCanonical = toCanonical(nextBoard, nextTurn);
    const nextLegal = getCanonicalLegalMoves(nextCanonical);
    if (nextLegal.length === 0) {
      winner = state.turn;
      winReason = `${nextTurn === 'black' ? 'Black' : 'White'} has no legal moves`;
    } else if (nextNoProgress >= 80) {
      winner = 'draw';
      winReason = '40-move rule (no capture or man move)';
    } else if (nextCounts[key] >= 3) {
      winner = 'draw';
      winReason = 'Threefold repetition';
    }
  }

  return {
    board: nextBoard,
    turn: nextTurn,
    noProgressPlies: nextNoProgress,
    positionCounts: nextCounts,
    moveHistory: nextHistory,
    winner,
    winReason,
    ply: state.ply + 1,
  };
}
