import { useState } from 'react';
import type { GenerationSnapshot } from '../engine/types';

type MetricTab = 'fitness' | 'winrates' | 'elo';

interface TrainingChartsProps {
  history: GenerationSnapshot[];
  selectedGen: number;
  onSelectGen: (gen: number) => void;
}

export default function TrainingCharts({
  history,
  selectedGen,
  onSelectGen,
}: TrainingChartsProps) {
  const [tab, setTab] = useState<MetricTab>('winrates');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (history.length === 0) {
    return (
      <div className="card">
        <div className="muted">No generation data yet. Start training or load a saved run.</div>
      </div>
    );
  }

  const W = 640;
  const H = 230;
  const padL = 46;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xOf = (idx: number) =>
    history.length === 1 ? padL + plotW / 2 : padL + (idx / (history.length - 1)) * plotW;

  let yMin = 0;
  let yMax = 1;
  if (tab === 'fitness') {
    yMin = Math.min(-3.2, ...history.map((h) => h.minFitness));
    yMax = Math.max(3.2, ...history.map((h) => h.maxFitness));
  } else if (tab === 'winrates') {
    yMin = 0;
    yMax = 1;
  } else {
    const elos = history.map((h) => h.championElo);
    yMin = Math.floor((Math.min(...elos) - 60) / 50) * 50;
    yMax = Math.ceil((Math.max(...elos) + 60) / 50) * 50;
    if (yMax <= yMin) yMax = yMin + 100;
  }

  const yOf = (val: number) => padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;

  const polyline = (vals: number[]) =>
    vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');

  const fitnessBand = (() => {
    const upper = history.map((h, i) => `${xOf(i).toFixed(1)},${yOf(h.maxFitness).toFixed(1)}`);
    const lower = history
      .slice()
      .reverse()
      .map((h, i) => `${xOf(history.length - 1 - i).toFixed(1)},${yOf(h.minFitness).toFixed(1)}`);
    return `${upper.join(' ')} ${lower.join(' ')}`;
  })();

  const ticks = 4;
  const yTicks = Array.from({ length: ticks + 1 }, (_, i) => yMin + ((yMax - yMin) * i) / ticks);

  const activeIdx =
    hoverIdx ?? Math.max(0, history.findIndex((h) => h.generation === selectedGen));
  const activeSnap = history[activeIdx] ?? history[history.length - 1];

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * W;
    const rel = Math.max(0, Math.min(1, (x - padL) / plotW));
    const idx = Math.round(rel * (history.length - 1));
    setHoverIdx(idx);
  };

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ fontWeight: 650, fontSize: 14 }}>Training Curves</div>
        <div className="segmented" style={{ width: 260 }}>
          <button className={`seg-btn${tab === 'winrates' ? ' active' : ''}`} onClick={() => setTab('winrates')}>
            Win %
          </button>
          <button className={`seg-btn${tab === 'fitness' ? ' active' : ''}`} onClick={() => setTab('fitness')}>
            Fitness
          </button>
          <button className={`seg-btn${tab === 'elo' ? ' active' : ''}`} onClick={() => setTab('elo')}>
            Elo
          </button>
        </div>
      </div>

      <div className="chart-wrap">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="chart-svg"
          onMouseMove={handleMove}
          onMouseLeave={() => setHoverIdx(null)}
          onClick={() => {
            if (activeSnap) onSelectGen(activeSnap.generation);
          }}
          style={{ cursor: 'crosshair' }}
        >
          {yTicks.map((t) => {
            const y = yOf(t);
            const label =
              tab === 'winrates'
                ? `${Math.round(t * 100)}%`
                : tab === 'elo'
                  ? `${Math.round(t)}`
                  : t.toFixed(1);
            return (
              <g key={t}>
                <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#332c25" strokeWidth="1" />
                <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#a6998b">
                  {label}
                </text>
              </g>
            );
          })}

          {tab === 'fitness' && (
            <>
              <polygon points={fitnessBand} fill="rgba(212, 154, 82, 0.14)" />
              <polyline
                fill="none"
                stroke="#78a8d8"
                strokeWidth="2"
                points={polyline(history.map((h) => h.meanFitness))}
              />
              <polyline
                fill="none"
                stroke="#e7b16a"
                strokeWidth="2.4"
                points={polyline(history.map((h) => h.bestFitness))}
              />
            </>
          )}

          {tab === 'winrates' && (
            <>
              <polyline
                fill="none"
                stroke="#6ec088"
                strokeWidth="2.4"
                points={polyline(history.map((h) => h.winRateVsRandom ?? 0))}
              />
              <polyline
                fill="none"
                stroke="#e7b16a"
                strokeWidth="2.4"
                points={polyline(history.map((h) => h.winRateVsHeuristic ?? 0))}
              />
            </>
          )}

          {tab === 'elo' && (
            <polyline
              fill="none"
              stroke="#e7b16a"
              strokeWidth="2.6"
              points={polyline(history.map((h) => h.championElo))}
            />
          )}

          {activeSnap && (
            <line
              x1={xOf(activeIdx)}
              x2={xOf(activeIdx)}
              y1={padT}
              y2={H - padB}
              stroke="rgba(243, 236, 226, 0.35)"
              strokeDasharray="3 3"
            />
          )}

          <text x={padL} y={H - 8} fontSize="10" fill="#a6998b">
            Gen {history[0].generation}
          </text>
          <text x={W - padR} y={H - 8} textAnchor="end" fontSize="10" fill="#a6998b">
            Gen {history[history.length - 1].generation}
          </text>
        </svg>
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
        <div className="legend">
          {tab === 'winrates' && (
            <>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#6ec088' }} />
                vs Random
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#e7b16a' }} />
                vs Heuristic
              </span>
            </>
          )}
          {tab === 'fitness' && (
            <>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#e7b16a' }} />
                Best
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: '#78a8d8' }} />
                Mean
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: 'rgba(212,154,82,0.35)' }} />
                Min–Max band
              </span>
            </>
          )}
          {tab === 'elo' && (
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: '#e7b16a' }} />
              Estimated Elo
            </span>
          )}
        </div>

        <div className="model-stats">
          <span>Gen {activeSnap.generation}</span>
          <span>Elo {activeSnap.championElo}</span>
          <span>Fit {activeSnap.bestFitness.toFixed(2)}</span>
          <span>vsRand {((activeSnap.winRateVsRandom ?? 0) * 100).toFixed(0)}%</span>
          <span>vsHeur {((activeSnap.winRateVsHeuristic ?? 0) * 100).toFixed(0)}%</span>
        </div>
      </div>
    </div>
  );
}
