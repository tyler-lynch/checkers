import React, { useEffect, useRef, useState } from 'react';
import type {
  GenerationSnapshot,
  ModelWeightsJSON,
  TrainSource,
  TrainerStatus,
} from '../engine/types';
import PopulationGrid from './PopulationGrid';
import ShowcasePlayer from './ShowcasePlayer';
import TrainingCharts from './TrainingCharts';

interface TrainViewProps {
  cudaUrl: string;
  onCudaUrlChange: (url: string) => void;
  cudaConnected: boolean;
  cudaStatus: TrainerStatus | null;
  cudaHistory: GenerationSnapshot[];
  cudaChampion: ModelWeightsJSON | null;
  onCudaControl: (action: 'start' | 'pause' | 'resume' | 'stop' | 'reset', config?: Record<string, number>) => Promise<void>;
  onReconnectCuda: () => void;
  onPlayChampion: (model: ModelWeightsJSON, label: string) => void;
}

const CUDA_LAUNCH_CMD =
  'python -m trainer.train --device cuda --pop-size 128 --batch-games 1024 --generations 500 --serve';

export default function TrainView({
  cudaUrl,
  onCudaUrlChange,
  cudaConnected,
  cudaStatus,
  cudaHistory,
  cudaChampion,
  onCudaControl,
  onReconnectCuda,
  onPlayChampion,
}: TrainViewProps) {
  const [source, setSource] = useState<TrainSource>('replay');
  const [selectedGen, setSelectedGen] = useState<number>(1);

  const [replayHistory, setReplayHistory] = useState<GenerationSnapshot[]>([]);
  const [replayChampion, setReplayChampion] = useState<ModelWeightsJSON | null>(null);
  const [replayError, setReplayError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const [workerRunning, setWorkerRunning] = useState(false);
  const [workerHistory, setWorkerHistory] = useState<GenerationSnapshot[]>([]);
  const [workerChampion, setWorkerChampion] = useState<ModelWeightsJSON | null>(null);
  const [workerTotalGames, setWorkerTotalGames] = useState(0);
  const [workerPopSize, setWorkerPopSize] = useState(24);
  const [workerSigma, setWorkerSigma] = useState(0.09);

  const [cudaTargetGens, setCudaTargetGens] = useState(200);
  const [cudaBatchGames, setCudaBatchGames] = useState(512);
  const [copiedCmd, setCopiedCmd] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`${import.meta.env.BASE_URL}models/training_history.json`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error('No saved run'))))
      .then((data: GenerationSnapshot[]) => {
        if (!active || !Array.isArray(data)) return;
        setReplayHistory(data);
        if (data.length > 0) setSelectedGen(data[data.length - 1].generation);
      })
      .catch(() => {
        if (active) setReplayError('No starter training_history.json found in public/models/.');
      });

    fetch(`${import.meta.env.BASE_URL}models/champion.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ModelWeightsJSON | null) => {
        if (active && data) setReplayChampion(data);
      })
      .catch(() => undefined);

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const worker = new Worker(
      new URL('../engine/evolution.worker.ts', import.meta.url),
      { type: 'module' },
    );
    worker.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === 'snapshot') {
        setWorkerHistory((prev) => [...prev, msg.snapshot as GenerationSnapshot]);
        setWorkerChampion(msg.champion as ModelWeightsJSON);
        setWorkerTotalGames(msg.totalGames as number);
        setSelectedGen((msg.snapshot as GenerationSnapshot).generation);
      } else if (msg.type === 'state') {
        setWorkerRunning(Boolean(msg.running));
      } else if (msg.type === 'reset_done') {
        setWorkerHistory([]);
        setWorkerChampion(null);
        setWorkerTotalGames(0);
      }
    };
    workerRef.current = worker;
    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (cudaStatus?.config) {
      setCudaTargetGens(cudaStatus.config.targetGenerations);
      setCudaBatchGames(cudaStatus.config.batchGames);
    }
  }, [cudaStatus?.config?.targetGenerations, cudaStatus?.config?.batchGames]);

  const activeHistory =
    source === 'cuda' ? cudaHistory : source === 'browser' ? workerHistory : replayHistory;
  const activeChampion =
    source === 'cuda' ? cudaChampion : source === 'browser' ? workerChampion : replayChampion;

  useEffect(() => {
    if (activeHistory.length > 0) {
      setSelectedGen(activeHistory[activeHistory.length - 1].generation);
    }
  }, [source, activeHistory.length]);

  const latest = activeHistory[activeHistory.length - 1] ?? null;
  const inspected =
    activeHistory.find((h) => h.generation === selectedGen) ?? latest;

  const handleUploadHistory = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as GenerationSnapshot[];
        if (!Array.isArray(parsed)) throw new Error('Expected an array of generation snapshots');
        setReplayHistory(parsed);
        setReplayError(null);
        if (parsed.length > 0) setSelectedGen(parsed[parsed.length - 1].generation);
      } catch (err) {
        setReplayError(err instanceof Error ? err.message : 'Invalid history JSON');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleDownloadChampion = () => {
    if (!activeChampion) return;
    const blob = new Blob([JSON.stringify(activeChampion, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `checkers-gen-${activeChampion.generation ?? 0}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyCmd = () => {
    navigator.clipboard?.writeText(CUDA_LAUNCH_CMD).catch(() => undefined);
    setCopiedCmd(true);
    window.setTimeout(() => setCopiedCmd(false), 1500);
  };

  return (
    <div className="train-layout">
      <div className="train-header">
        <div className="segmented" style={{ width: 420, maxWidth: '100%' }}>
          <button className={`seg-btn${source === 'cuda' ? ' active' : ''}`} onClick={() => setSource('cuda')}>
            CUDA Trainer (Live)
          </button>
          <button className={`seg-btn${source === 'browser' ? ' active' : ''}`} onClick={() => setSource('browser')}>
            In-Browser Lab
          </button>
          <button className={`seg-btn${source === 'replay' ? ' active' : ''}`} onClick={() => setSource('replay')}>
            Saved Run Replay
          </button>
        </div>

        <div className="btn-row">
          {activeChampion && (
            <>
              <button className="btn btn-sm" onClick={handleDownloadChampion}>
                Export Champion .json
              </button>
              <button
                className="btn btn-sm btn-primary"
                onClick={() =>
                  onPlayChampion(
                    activeChampion,
                    source === 'cuda'
                      ? 'CUDA Trainer'
                      : source === 'browser'
                        ? 'In-Browser Lab'
                        : 'Saved Champion',
                  )
                }
              >
                Play This Champion
              </button>
            </>
          )}
        </div>
      </div>

      {source === 'cuda' && (
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className={`pill-dot${cudaConnected ? ' live' : ''}`} />
              <strong>{cudaConnected ? `Connected (${cudaStatus?.device ?? 'ready'})` : 'Trainer server disconnected'}</strong>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <input
                className="input"
                style={{ width: 220 }}
                value={cudaUrl}
                onChange={(e) => onCudaUrlChange(e.target.value)}
                aria-label="Trainer server URL"
              />
              <button className="btn btn-sm" onClick={onReconnectCuda}>
                Reconnect
              </button>
            </div>
          </div>

          {!cudaConnected ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div className="muted">
                On your Nvidia machine (or locally with MPS/CPU), run:
              </div>
              <div className="code-snippet">{CUDA_LAUNCH_CMD}</div>
              <div className="btn-row">
                <button className="btn btn-sm" onClick={handleCopyCmd}>
                  {copiedCmd ? 'Copied' : 'Copy command'}
                </button>
              </div>
            </div>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'end', gap: 10, justifyContent: 'space-between' }}>
              <div className="inline-fields" style={{ flex: 1, maxWidth: 360 }}>
                <div className="field">
                  <span className="field-label">Target gens</span>
                  <input
                    type="number"
                    className="input"
                    min={1}
                    value={cudaTargetGens}
                    onChange={(e) => setCudaTargetGens(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <span className="field-label">Batch games</span>
                  <input
                    type="number"
                    className="input"
                    min={16}
                    step={16}
                    value={cudaBatchGames}
                    onChange={(e) => setCudaBatchGames(Number(e.target.value))}
                  />
                </div>
              </div>
              <div className="btn-row">
                {!cudaStatus?.running ? (
                  <button
                    className="btn btn-primary"
                    onClick={() =>
                      void onCudaControl('start', {
                        targetGenerations: cudaTargetGens,
                        batchGames: cudaBatchGames,
                      })
                    }
                  >
                    Start
                  </button>
                ) : cudaStatus.paused ? (
                  <button className="btn btn-primary" onClick={() => void onCudaControl('resume')}>
                    Resume
                  </button>
                ) : (
                  <button className="btn" onClick={() => void onCudaControl('pause')}>
                    Pause
                  </button>
                )}
                <button className="btn" onClick={() => void onCudaControl('reset')}>
                  Reset
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {source === 'browser' && (
        <div className="card" style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'end', justifyContent: 'space-between', gap: 12 }}>
          <div className="inline-fields" style={{ flex: 1, maxWidth: 340 }}>
            <div className="field">
              <span className="field-label">Population</span>
              <input
                type="number"
                className="input"
                min={12}
                max={48}
                step={4}
                disabled={workerRunning}
                value={workerPopSize}
                onChange={(e) => setWorkerPopSize(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <span className="field-label">Init σ</span>
              <input
                type="number"
                className="input"
                min={0.02}
                max={0.25}
                step={0.01}
                disabled={workerRunning}
                value={workerSigma}
                onChange={(e) => setWorkerSigma(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="btn-row">
            {!workerRunning ? (
              <button
                className="btn btn-primary"
                onClick={() =>
                  workerRef.current?.postMessage({
                    type: 'start',
                    config: { popSize: workerPopSize, initSigma: workerSigma },
                  })
                }
              >
                {workerHistory.length > 0 ? 'Resume' : 'Start'}
              </button>
            ) : (
              <button className="btn" onClick={() => workerRef.current?.postMessage({ type: 'pause' })}>
                Pause
              </button>
            )}
            <button
              className="btn"
              disabled={workerRunning}
              onClick={() =>
                workerRef.current?.postMessage({
                  type: 'step',
                  config: { popSize: workerPopSize, initSigma: workerSigma },
                })
              }
            >
              Step 1 Gen
            </button>
            <button
              className="btn"
              onClick={() =>
                workerRef.current?.postMessage({
                  type: 'reset',
                  config: { popSize: workerPopSize, initSigma: workerSigma },
                })
              }
            >
              Reset
            </button>
          </div>
        </div>
      )}

      {source === 'replay' && (
        <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div className="muted">
            {replayError
              ? replayError
              : `Loaded ${replayHistory.length} generations from public/models/training_history.json`}
          </div>
          <div className="btn-row">
            <button className="btn btn-sm" onClick={() => fileRef.current?.click()}>
              Load history .json
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".json,application/json"
              style={{ display: 'none' }}
              onChange={handleUploadHistory}
            />
          </div>
        </div>
      )}

      <div className="metrics-strip">
        <div className="metric-card">
          <div className="metric-label">Generation</div>
          <div className="metric-value">{latest?.generation ?? 0}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Best Elo</div>
          <div className="metric-value">{latest ? Math.round(latest.championElo) : '—'}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">vs Random</div>
          <div className="metric-value" style={{ color: 'var(--good)' }}>
            {latest?.winRateVsRandom !== null && latest?.winRateVsRandom !== undefined
              ? `${Math.round(latest.winRateVsRandom * 100)}%`
              : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">vs Heuristic</div>
          <div className="metric-value" style={{ color: 'var(--accent-strong)' }}>
            {latest?.winRateVsHeuristic !== null && latest?.winRateVsHeuristic !== undefined
              ? `${Math.round(latest.winRateVsHeuristic * 100)}%`
              : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Throughput</div>
          <div className="metric-value">
            {latest ? `${Math.round(latest.gamesPerSec)} g/s` : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Total Games</div>
          <div className="metric-value">
            {source === 'cuda'
              ? (cudaStatus?.totalGames ?? 0).toLocaleString()
              : source === 'browser'
                ? workerTotalGames.toLocaleString()
                : activeHistory.reduce((s, h) => s + h.gamesPlayed, 0).toLocaleString()}
          </div>
        </div>
      </div>

      <div className="train-grid">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <TrainingCharts
            history={activeHistory}
            selectedGen={selectedGen}
            onSelectGen={setSelectedGen}
          />
          {inspected && (
            <PopulationGrid
              generation={inspected.generation}
              population={inspected.population}
              diversityScore={inspected.diversityScore}
              avgSigma={inspected.avgSigma}
            />
          )}
        </div>
        <ShowcasePlayer
          history={activeHistory}
          selectedGen={selectedGen}
          onSelectGen={setSelectedGen}
        />
      </div>
    </div>
  );
}
