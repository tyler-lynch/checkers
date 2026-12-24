import React, { useMemo, useRef, useState } from 'react';
import { FILES, isDarkSquare, rowColToSq } from '../engine/checkers';
import type { Move, Player } from '../engine/types';
import CheckerPiece from './CheckerPiece';

interface CheckersBoardProps {
  board: number[];
  turn: Player;
  flipped?: boolean;
  interactive?: boolean;
  legalMoves?: Move[];
  selectedSq?: number | null;
  jumpPrefix?: number[];
  lastMove?: { from: number | null; to: number | null } | null;
  hintMove?: { from: number; to: number } | null;
  forcedSources?: Set<number>;
  onSelectSquare?: (sq: number) => void;
  onAttemptStep?: (fromSq: number, toSq: number) => void;
  onCancelSelection?: () => void;
  instanceId?: string;
}

export default function CheckersBoard({
  board,
  turn,
  flipped = false,
  interactive = false,
  legalMoves = [],
  selectedSq = null,
  jumpPrefix = [],
  lastMove = null,
  hintMove = null,
  forcedSources,
  onSelectSquare,
  onAttemptStep,
  onCancelSelection,
  instanceId = 'main',
}: CheckersBoardProps) {
  const gridRef = useRef<HTMLDivElement | null>(null);
  const [dragState, setDragState] = useState<{
    fromSq: number;
    piece: number;
    x: number;
    y: number;
  } | null>(null);

  const activeTargets = useMemo(() => {
    const dots = new Set<number>();
    const captures = new Set<number>();
    if (selectedSq === null) return { dots, captures };

    const activePrefix = jumpPrefix.length > 0 ? jumpPrefix : [selectedSq];
    for (const move of legalMoves) {
      if (move.path.length < activePrefix.length) continue;
      let match = true;
      for (let i = 0; i < activePrefix.length; i++) {
        if (move.path[i] !== activePrefix[i]) {
          match = false;
          break;
        }
      }
      if (!match) continue;
      const nextStep = move.path[activePrefix.length];
      if (move.captured.length > 0) {
        if (nextStep !== undefined) captures.add(nextStep);
        captures.add(move.to);
      } else if (nextStep !== undefined) {
        dots.add(nextStep);
      }
    }
    return { dots, captures };
  }, [legalMoves, selectedSq, jumpPrefix]);

  const sqFromPointer = (clientX: number, clientY: number): number => {
    const rect = gridRef.current?.getBoundingClientRect();
    if (!rect) return -1;
    const relX = (clientX - rect.left) / rect.width;
    const relY = (clientY - rect.top) / rect.height;
    if (relX < 0 || relX >= 1 || relY < 0 || relY >= 1) return -1;
    const dispCol = Math.floor(relX * 8);
    const dispRow = Math.floor(relY * 8);
    const row = flipped ? 7 - dispRow : dispRow;
    const col = flipped ? 7 - dispCol : dispCol;
    return rowColToSq(row, col);
  };

  const canDragSquare = (sq: number): boolean => {
    if (!interactive || sq < 0) return false;
    const p = board[sq];
    const isMine = turn === 'black' ? p > 0 : p < 0;
    if (!isMine) return false;
    return legalMoves.some((m) => m.from === sq);
  };

  const handlePointerDown = (e: React.PointerEvent, sq: number) => {
    if (!interactive || sq < 0 || e.button !== 0) return;
    if (jumpPrefix.length > 0 && sq !== jumpPrefix[jumpPrefix.length - 1]) {
      return;
    }
    if (!canDragSquare(sq)) return;
    onSelectSquare?.(sq);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    setDragState({ fromSq: sq, piece: board[sq], x: e.clientX, y: e.clientY });
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragState) return;
    setDragState((prev) => (prev ? { ...prev, x: e.clientX, y: e.clientY } : null));
  };

  const handlePointerUp = (e: React.PointerEvent) => {
    if (!dragState) return;
    const targetSq = sqFromPointer(e.clientX, e.clientY);
    const { fromSq } = dragState;
    setDragState(null);
    if (targetSq >= 0 && targetSq !== fromSq) {
      onAttemptStep?.(fromSq, targetSq);
    }
  };

  const handleSquareClick = (sq: number) => {
    if (!interactive || sq < 0) return;
    if (activeTargets.dots.has(sq) || activeTargets.captures.has(sq)) {
      if (selectedSq !== null) {
        onAttemptStep?.(selectedSq, sq);
      }
      return;
    }
    const p = board[sq];
    const isMine = turn === 'black' ? p > 0 : p < 0;
    if (isMine && jumpPrefix.length === 0) {
      onSelectSquare?.(sq);
    } else if (jumpPrefix.length === 0) {
      onCancelSelection?.();
    }
  };

  const squares = [];
  for (let dispRow = 0; dispRow < 8; dispRow++) {
    for (let dispCol = 0; dispCol < 8; dispCol++) {
      const row = flipped ? 7 - dispRow : dispRow;
      const col = flipped ? 7 - dispCol : dispCol;
      const dark = isDarkSquare(row, col);
      const sq = dark ? rowColToSq(row, col) : -1;
      const piece = sq >= 0 ? board[sq] : 0;

      const isSelected = sq >= 0 && sq === selectedSq;
      const isLastFrom = sq >= 0 && lastMove?.from === sq;
      const isLastTo = sq >= 0 && lastMove?.to === sq;
      const isHintFrom = sq >= 0 && hintMove?.from === sq;
      const isHintTo = sq >= 0 && hintMove?.to === sq;
      const isForced = sq >= 0 && forcedSources?.has(sq);
      const isDot = sq >= 0 && activeTargets.dots.has(sq);
      const isCap = sq >= 0 && activeTargets.captures.has(sq);
      const isMine = piece !== 0 && (turn === 'black' ? piece > 0 : piece < 0);
      const isDraggingOrigin = dragState?.fromSq === sq;

      const classes = ['square'];
      if (dark) classes.push('dark');
      if (isLastFrom) classes.push('last-from');
      if (isLastTo) classes.push('last-to');
      if (isSelected) classes.push('selected');
      if (isForced && !isSelected) classes.push('forced-source');
      if (isHintFrom) classes.push('hint-from');
      if (isHintTo) classes.push('hint-to');
      if (interactive && (isDot || isCap || (isMine && legalMoves.some((m) => m.from === sq)))) {
        classes.push('clickable');
      }

      squares.push(
        <div
          key={`${dispRow}-${dispCol}`}
          data-sq={sq >= 0 ? sq : undefined}
          data-coord={`${FILES[col]}${8 - row}`}
          className={classes.join(' ')}
          onClick={() => handleSquareClick(sq)}
        >
          {dispCol === 0 && <span className="coord-rank">{8 - row}</span>}
          {dispRow === 7 && <span className="coord-file">{FILES[col]}</span>}
          {isDot && <div className="legal-dot" />}
          {isCap && <div className="legal-capture-ring" />}
          {piece !== 0 && (
            <div
              className={`piece-wrap${interactive && isMine ? ' interactive' : ''}${
                isDraggingOrigin ? ' dragging-origin' : ''
              }`}
              onPointerDown={(e) => handlePointerDown(e, sq)}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
            >
              <CheckerPiece piece={piece} idSuffix={`${instanceId}-${sq}`} />
            </div>
          )}
        </div>,
      );
    }
  }

  return (
    <div className="board-frame">
      <div className="board-grid" ref={gridRef}>
        {squares}
      </div>
      {dragState && (
        <div className="drag-ghost" style={{ left: dragState.x, top: dragState.y }}>
          <CheckerPiece piece={dragState.piece} idSuffix={`${instanceId}-drag`} />
        </div>
      )}
    </div>
  );
}
