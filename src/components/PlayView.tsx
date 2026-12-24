import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  applyMove,
  countPieces,
  createInitialState,
  getLegalMoves,
  getMovesForPrefix,
} from '../engine/checkers';
import { evaluatePositionForBlack, pickBestMove } from '../engine/aiPlayer';
import { CheckersMLP, heuristicEvaluator } from '../engine/neuralNet';
import type {
  DifficultyDepth,
  Evaluator,
  GameMode,
  GameState,
  ModelWeightsJSON,
  Move,
  Player,
} from '../engine/types';
import CheckersBoard from './CheckersBoard';
import EvalBar from './EvalBar';

interface PlayViewProps {
  modelJson: ModelWeightsJSON | null;
  modelSource: string;
  onImportModel: (json: ModelWeightsJSON, sourceLabel: string) => void;
  cudaConnected: boolean;
  onPullFromCuda: () => Promise<void>;
}

export default function PlayView({
  modelJson,
  modelSource,
  onImportModel,
  cudaConnected,
  onPullFromCuda,
}: PlayViewProps) {
  const [gameState, setGameState] = useState<GameState>(() => createInitialState());
  const [undoStack, setUndoStack] = useState<GameState[]>([]);
  const [mode, setMode] = useState<GameMode>('evolved');
  const [humanSide, setHumanSide] = useState<Player>('black');
  const [depth, setDepth] = useState<DifficultyDepth>(3);
  const [flipped, setFlipped] = useState(false);
  const [selectedSq, setSelectedSq] = useState<number | null>(null);
  const [jumpPrefix, setJumpPrefix] = useState<number[]>([]);
  const [hintMove, setHintMove] = useState<{ from: number; to: number } | null>(null);
  const [aiThinking, setAiThinking] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const evolvedEvaluator = useMemo<Evaluator | null>(() => {
    if (!modelJson) return null;
    try {
      return CheckersMLP.fromJSON(modelJson);
    } catch {
      return null;
    }
  }, [modelJson]);

  const activeEvaluator = useMemo<Evaluator>(() => {
    if (mode === 'evolved' && evolvedEvaluator) return evolvedEvaluator;
    return heuristicEvaluator;
  }, [mode, evolvedEvaluator]);

  const legalMoves = useMemo(() => getLegalMoves(gameState), [gameState]);
  const isMandatoryJump = legalMoves.length > 0 && legalMoves[0].captured.length > 0;
  const forcedSources = useMemo(
    () => (isMandatoryJump ? new Set(legalMoves.map((m) => m.from)) : new Set<number>()),
    [isMandatoryJump, legalMoves],
  );

  const isHumanTurn =
    gameState.winner === null && (mode === 'local' || gameState.turn === humanSide);

  const evalBlack = useMemo(
    () => evaluatePositionForBlack(gameState, activeEvaluator),
    [gameState, activeEvaluator],
  );

  const pieceCounts = useMemo(() => countPieces(gameState.board), [gameState.board]);

  const lastMove = useMemo(() => {
    const last = gameState.moveHistory[gameState.moveHistory.length - 1];
    return last ? { from: last.move.from, to: last.move.to } : null;
  }, [gameState.moveHistory]);

  useEffect(() => {
    setFlipped(humanSide === 'white' && mode !== 'local');
  }, [humanSide, mode]);

  useEffect(() => {
    if (gameState.winner !== null || mode === 'local' || gameState.turn === humanSide) {
      return;
    }

    setAiThinking(true);
    const timer = window.setTimeout(() => {
      const result = pickBestMove(gameState, activeEvaluator, depth, 0.004);
      if (result.move) {
        setUndoStack((prev) => [...prev, gameState]);
        setGameState((curr) => applyMove(curr, result.move!, result.score));
      }
      setSelectedSq(null);
      setJumpPrefix([]);
      setHintMove(null);
      setAiThinking(false);
    }, 180);

    return () => {
      window.clearTimeout(timer);
      setAiThinking(false);
    };
  }, [gameState, mode, humanSide, activeEvaluator, depth]);

  const commitMove = (move: Move) => {
    const nextEval = evaluatePositionForBlack(applyMove(gameState, move), activeEvaluator);
    setUndoStack((prev) => [...prev, gameState]);
    setGameState(applyMove(gameState, move, nextEval));
    setSelectedSq(null);
    setJumpPrefix([]);
    setHintMove(null);
  };

  const handleSelectSquare = (sq: number) => {
    if (!isHumanTurn) return;
    if (jumpPrefix.length > 0 && sq !== jumpPrefix[jumpPrefix.length - 1]) return;
    const canMove = legalMoves.some((m) => m.from === sq);
    if (canMove) {
      setSelectedSq(sq);
    }
  };

  const handleAttemptStep = (fromSq: number, toSq: number) => {
    if (!isHumanTurn) return;
    const basePrefix = jumpPrefix.length > 0 ? jumpPrefix : [fromSq];
    const nextPrefix = [...basePrefix, toSq];
    const stepMatches = getMovesForPrefix(legalMoves, nextPrefix);

    if (stepMatches.length > 0) {
      const exactDone = stepMatches.find(
        (m) => m.path.length === nextPrefix.length && m.to === toSq,
      );
      if (exactDone && stepMatches.length === 1) {
        commitMove(exactDone);
        return;
      }
      setJumpPrefix(nextPrefix);
      setSelectedSq(toSq);
      return;
    }

    // Allow clicking directly on the final landing square when unambiguous
    const fullMatches = getMovesForPrefix(legalMoves, basePrefix).filter((m) => m.to === toSq);
    if (fullMatches.length >= 1) {
      commitMove(fullMatches[0]);
    }
  };

  const handleNewGame = () => {
    setGameState(createInitialState());
    setUndoStack([]);
    setSelectedSq(null);
    setJumpPrefix([]);
    setHintMove(null);
  };

  const handleUndo = () => {
    if (undoStack.length === 0 || aiThinking) return;
    const stepsBack = mode === 'local' ? 1 : Math.min(2, undoStack.length);
    const targetIdx = Math.max(0, undoStack.length - stepsBack);
    setGameState(undoStack[targetIdx]);
    setUndoStack((prev) => prev.slice(0, targetIdx));
    setSelectedSq(null);
    setJumpPrefix([]);
    setHintMove(null);
  };

  const handleHint = () => {
    if (!isHumanTurn) return;
    const res = pickBestMove(gameState, activeEvaluator, Math.min(3, depth) as DifficultyDepth, 0);
    if (res.move) {
      setHintMove({ from: res.move.from, to: res.move.to });
      setSelectedSq(res.move.from);
      setJumpPrefix([]);
    }
  };

  const handleFileImport = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImportError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as ModelWeightsJSON;
        CheckersMLP.fromJSON(parsed);
        onImportModel(parsed, file.name);
        setMode('evolved');
      } catch (err) {
        setImportError(err instanceof Error ? err.message : 'Invalid model JSON');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const moveRows = [];
  for (let i = 0; i < gameState.moveHistory.length; i += 2) {
    moveRows.push({
      num: i / 2 + 1,
      black: gameState.moveHistory[i]?.label ?? '',
      white: gameState.moveHistory[i + 1]?.label ?? '',
    });
  }

  let statusTitle = '';
  let statusSub = '';
  let statusClass = 'status-banner';
  if (gameState.winner === 'draw') {
    statusTitle = 'Draw';
    statusSub = gameState.winReason ?? 'Game drawn';
  } else if (gameState.winner) {
    statusTitle = `${gameState.winner === 'black' ? 'Black' : 'White'} wins`;
    statusSub = gameState.winReason ?? '';
    statusClass += ' win';
  } else if (aiThinking) {
    statusTitle = 'AI is thinking...';
    statusSub = `${mode === 'evolved' ? modelJson?.name ?? 'Evolved AI' : 'Classic Heuristic AI'} (${depth}-ply)`;
  } else {
    statusTitle = `${gameState.turn === 'black' ? 'Black' : 'White'} to move`;
    if (jumpPrefix.length > 0) {
      statusSub = 'Finish your multi-jump capture.';
      statusClass += ' alert';
    } else if (isMandatoryJump) {
      statusSub = 'Forced capture available.';
      statusClass += ' alert';
    } else {
      statusSub = isHumanTurn ? 'Click or drag a piece to move.' : 'Waiting for opponent.';
    }
  }

  return (
    <div className="play-layout">
      <div className="board-stage">
        <EvalBar evalBlack={evalBlack} />
        <CheckersBoard
          board={gameState.board}
          turn={gameState.turn}
          flipped={flipped}
          interactive={isHumanTurn && !aiThinking}
          legalMoves={legalMoves}
          selectedSq={selectedSq}
          jumpPrefix={jumpPrefix}
          lastMove={lastMove}
          hintMove={hintMove}
          forcedSources={isHumanTurn ? forcedSources : undefined}
          onSelectSquare={handleSelectSquare}
          onAttemptStep={handleAttemptStep}
          onCancelSelection={() => {
            setSelectedSq(null);
            setHintMove(null);
          }}
          instanceId="play"
        />
      </div>

      <aside className="sidebar">
        <div className={statusClass}>
          <div className="status-title">{statusTitle}</div>
          <div className="status-sub">{statusSub}</div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="field">
            <span className="field-label">Opponent</span>
            <div className="segmented">
              <button
                className={`seg-btn${mode === 'evolved' ? ' active' : ''}`}
                onClick={() => setMode('evolved')}
              >
                Evolved AI
              </button>
              <button
                className={`seg-btn${mode === 'heuristic' ? ' active' : ''}`}
                onClick={() => setMode('heuristic')}
              >
                Classic AI
              </button>
              <button
                className={`seg-btn${mode === 'local' ? ' active' : ''}`}
                onClick={() => setMode('local')}
              >
                2 Players
              </button>
            </div>
          </div>

          {mode === 'evolved' && (
            <div className="model-box">
              <div className="model-title">{modelJson?.name ?? 'No model loaded (using Heuristic)'}</div>
              <div className="model-stats">
                <span>{modelSource}</span>
                {modelJson?.generation !== undefined && <span>Gen {modelJson.generation}</span>}
                {modelJson?.elo !== undefined && <span>Elo {modelJson.elo}</span>}
                {modelJson?.winRateRandom !== undefined && (
                  <span>vsRand {(modelJson.winRateRandom * 100).toFixed(0)}%</span>
                )}
              </div>
              <div className="btn-row">
                <button
                  className="btn btn-sm"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Import .json
                </button>
                {cudaConnected && (
                  <button className="btn btn-sm" onClick={() => void onPullFromCuda()}>
                    Pull Live Champion
                  </button>
                )}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".json,application/json"
                  style={{ display: 'none' }}
                  onChange={handleFileImport}
                />
              </div>
              {importError && <div className="muted" style={{ color: 'var(--bad)' }}>{importError}</div>}
            </div>
          )}

          {mode !== 'local' && (
            <div className="grid-2">
              <div className="field">
                <span className="field-label">Strength</span>
                <div className="segmented">
                  {([1, 3, 5] as DifficultyDepth[]).map((d) => (
                    <button
                      key={d}
                      className={`seg-btn${depth === d ? ' active' : ''}`}
                      onClick={() => setDepth(d)}
                    >
                      {d === 1 ? '1-ply' : d === 3 ? '3-ply' : '5-ply'}
                    </button>
                  ))}
                </div>
              </div>
              <div className="field">
                <span className="field-label">Play as</span>
                <div className="segmented">
                  <button
                    className={`seg-btn${humanSide === 'black' ? ' active' : ''}`}
                    onClick={() => {
                      setHumanSide('black');
                      handleNewGame();
                    }}
                  >
                    Black
                  </button>
                  <button
                    className={`seg-btn${humanSide === 'white' ? ' active' : ''}`}
                    onClick={() => {
                      setHumanSide('white');
                      handleNewGame();
                    }}
                  >
                    White
                  </button>
                </div>
              </div>
            </div>
          )}

          <div className="btn-row">
            <button className="btn btn-primary" style={{ flex: 1 }} onClick={handleNewGame}>
              New Game
            </button>
            <button
              className="btn"
              disabled={undoStack.length === 0 || aiThinking}
              onClick={handleUndo}
            >
              Undo
            </button>
            <button className="btn" onClick={() => setFlipped((f) => !f)}>
              Flip
            </button>
            <button className="btn" disabled={!isHumanTurn || aiThinking} onClick={handleHint}>
              Hint
            </button>
          </div>

          <div className="divider" />

          <div className="captures-row">
            <span>
              Black: {pieceCounts.blackMen + pieceCounts.blackKings} ({pieceCounts.blackKings}K)
            </span>
            <span>
              White: {pieceCounts.whiteMen + pieceCounts.whiteKings} ({pieceCounts.whiteKings}K)
            </span>
          </div>

          <div className="field">
            <span className="field-label">Moves ({gameState.ply})</span>
            {moveRows.length === 0 ? (
              <div className="muted">No moves played yet.</div>
            ) : (
              <div className="move-list">
                {moveRows.map((row) => (
                  <React.Fragment key={row.num}>
                    <span className="move-num">{row.num}.</span>
                    <span className="move-cell">{row.black}</span>
                    <span className="move-cell">{row.white}</span>
                  </React.Fragment>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
