import { useEffect, useState } from 'react';
import type { GenerationSnapshot } from '../engine/types';
import CheckersBoard from './CheckersBoard';
import EvalBar from './EvalBar';

interface ShowcasePlayerProps {
  history: GenerationSnapshot[];
  selectedGen: number;
  onSelectGen: (gen: number) => void;
}

export default function ShowcasePlayer({
  history,
  selectedGen,
  onSelectGen,
}: ShowcasePlayerProps) {
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<1 | 2 | 4>(2);

  const gensWithGames = history.filter((h) => h.showcaseGame && h.showcaseGame.frames.length > 0);
  const currentSnap =
    gensWithGames.find((h) => h.generation === selectedGen) ??
    gensWithGames[gensWithGames.length - 1] ??
    null;

  const game = currentSnap?.showcaseGame ?? null;

  useEffect(() => {
    setFrameIdx(0);
  }, [currentSnap?.generation]);

  useEffect(() => {
    if (!playing || !game) return;
    const ms = speed === 1 ? 650 : speed === 2 ? 320 : 140;
    const id = window.setInterval(() => {
      setFrameIdx((idx) => {
        if (idx + 1 >= game.frames.length) {
          setPlaying(false);
          return idx;
        }
        return idx + 1;
      });
    }, ms);
    return () => window.clearInterval(id);
  }, [playing, speed, game]);

  if (!game || !currentSnap) {
    return (
      <div className="card">
        <div className="muted">No showcase match recorded for the selected generation.</div>
      </div>
    );
  }

  const frame = game.frames[Math.min(frameIdx, game.frames.length - 1)];

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <div style={{ fontWeight: 650, fontSize: 14 }}>Champion Showcase — Gen {currentSnap.generation}</div>
        <span className="pill" style={{ fontSize: 11 }}>
          {game.winner === 'draw' ? 'Draw' : `${game.winner === 'black' ? 'Black' : 'White'} wins`}
        </span>
      </div>

      <div className="muted" style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
        <span>Black: {game.blackName}</span>
        <span>White: {game.whiteName}</span>
      </div>

      <div className="showcase-board-wrap">
        <EvalBar evalBlack={frame.evalScore} />
        <CheckersBoard
          board={frame.board}
          turn={frame.turn}
          interactive={false}
          lastMove={{ from: frame.from, to: frame.to }}
          instanceId="showcase"
        />
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <span className="muted" style={{ fontFamily: 'var(--font-mono)', minWidth: 52 }}>
          {frameIdx}/{game.frames.length - 1}
        </span>
        <input
          type="range"
          min={0}
          max={Math.max(0, game.frames.length - 1)}
          value={frameIdx}
          onChange={(e) => {
            setPlaying(false);
            setFrameIdx(Number(e.target.value));
          }}
          className="scrubber"
        />
      </div>

      <div className="btn-row" style={{ justifyContent: 'space-between' }}>
        <div className="btn-row">
          <button
            className="btn btn-sm"
            onClick={() => {
              setPlaying(false);
              setFrameIdx((i) => Math.max(0, i - 1));
            }}
          >
            Prev
          </button>
          <button
            className="btn btn-sm btn-primary"
            onClick={() => {
              if (frameIdx >= game.frames.length - 1) setFrameIdx(0);
              setPlaying((p) => !p);
            }}
          >
            {playing ? 'Pause' : 'Play'}
          </button>
          <button
            className="btn btn-sm"
            onClick={() => {
              setPlaying(false);
              setFrameIdx((i) => Math.min(game.frames.length - 1, i + 1));
            }}
          >
            Next
          </button>
        </div>

        <div className="segmented" style={{ width: 120 }}>
          {([1, 2, 4] as const).map((s) => (
            <button
              key={s}
              className={`seg-btn${speed === s ? ' active' : ''}`}
              onClick={() => setSpeed(s)}
            >
              {s}x
            </button>
          ))}
        </div>
      </div>

      {gensWithGames.length > 1 && (
        <div className="field">
          <span className="field-label">Jump to recorded generation</span>
          <select
            className="input"
            value={currentSnap.generation}
            onChange={(e) => onSelectGen(Number(e.target.value))}
          >
            {gensWithGames.map((g) => (
              <option key={g.generation} value={g.generation}>
                Gen {g.generation} — Elo {g.championElo} — {g.showcaseGame?.winner}
              </option>
            ))}
          </select>
        </div>
      )}
    </div>
  );
}
