import { useCallback, useEffect, useRef, useState } from 'react';
import type { GenerationSnapshot, ModelWeightsJSON, TrainerStatus } from './engine/types';
import PlayView from './components/PlayView';
import TrainView from './components/TrainView';

type AppTab = 'play' | 'train';

export default function App() {
  const [tab, setTab] = useState<AppTab>('play');
  const [modelJson, setModelJson] = useState<ModelWeightsJSON | null>(null);
  const [modelSource, setModelSource] = useState<string>('Classic fallback');

  const [cudaUrl, setCudaUrl] = useState('http://localhost:8765');
  const [cudaConnected, setCudaConnected] = useState(false);
  const [cudaStatus, setCudaStatus] = useState<TrainerStatus | null>(null);
  const [cudaHistory, setCudaHistory] = useState<GenerationSnapshot[]>([]);
  const [cudaChampion, setCudaChampion] = useState<ModelWeightsJSON | null>(null);
  const [connectAttempt, setConnectAttempt] = useState(0);
  const sseRef = useRef<EventSource | null>(null);

  useEffect(() => {
    let alive = true;
    fetch(`${import.meta.env.BASE_URL}models/champion.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ModelWeightsJSON | null) => {
        if (alive && data && data.format === 'checkers-evo-mlp-v1') {
          setModelJson(data);
          setModelSource('public/models/champion.json');
        }
      })
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, []);

  const connectToCuda = useCallback((baseUrl: string) => {
    sseRef.current?.close();
    sseRef.current = null;
    const cleanUrl = baseUrl.replace(/\/+$/, '');
    let cancelled = false;

    const upsertSnapshot = (list: GenerationSnapshot[], snap: GenerationSnapshot) => {
      const idx = list.findIndex((h) => h.generation === snap.generation);
      if (idx >= 0) {
        const next = list.slice();
        next[idx] = snap;
        return next;
      }
      return [...list, snap].sort((a, b) => a.generation - b.generation);
    };

    const mergeHistory = (existing: GenerationSnapshot[], incoming: GenerationSnapshot[]) => {
      const map = new Map<number, GenerationSnapshot>();
      for (const h of existing) map.set(h.generation, h);
      for (const h of incoming) map.set(h.generation, h);
      return Array.from(map.values()).sort((a, b) => a.generation - b.generation);
    };

    fetch(`${cleanUrl}/api/status`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error('offline'))))
      .then((status: TrainerStatus) => {
        if (cancelled) return;
        setCudaConnected(true);
        setCudaStatus(status);

        fetch(`${cleanUrl}/api/history`)
          .then((r) => (r.ok ? r.json() : []))
          .then((hist: GenerationSnapshot[]) => {
            if (!cancelled && Array.isArray(hist)) {
              setCudaHistory((prev) => mergeHistory(prev, hist));
            }
          })
          .catch(() => undefined);

        fetch(`${cleanUrl}/api/champion`)
          .then((r) => (r.ok ? r.json() : null))
          .then((champ: ModelWeightsJSON | null) => {
            if (!cancelled && champ) setCudaChampion(champ);
          })
          .catch(() => undefined);

        const es = new EventSource(`${cleanUrl}/api/stream`);
        es.addEventListener('status', (ev) => {
          if (cancelled) return;
          try {
            setCudaStatus(JSON.parse((ev as MessageEvent).data) as TrainerStatus);
          } catch {
            // ignore malformed event frame
          }
        });
        es.addEventListener('snapshot', (ev) => {
          if (cancelled) return;
          try {
            const snap = JSON.parse((ev as MessageEvent).data) as GenerationSnapshot;
            setCudaHistory((prev) => upsertSnapshot(prev, snap));
            fetch(`${cleanUrl}/api/champion`)
              .then((r) => (r.ok ? r.json() : null))
              .then((champ: ModelWeightsJSON | null) => {
                if (!cancelled && champ) setCudaChampion(champ);
              })
              .catch(() => undefined);
          } catch {
            // ignore malformed event frame
          }
        });
        es.onerror = () => {
          if (cancelled) return;
          setCudaConnected(false);
          es.close();
        };
        sseRef.current = es;
      })
      .catch(() => {
        if (cancelled) return;
        setCudaConnected(false);
        setCudaStatus(null);
      });

    return () => {
      cancelled = true;
      sseRef.current?.close();
      sseRef.current = null;
    };
  }, []);

  useEffect(() => {
    const isLocalHost =
      window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';
    if (connectAttempt === 0 && !isLocalHost) {
      return;
    }
    return connectToCuda(cudaUrl);
  }, [cudaUrl, connectAttempt, connectToCuda]);

  const handleCudaControl = async (
    action: 'start' | 'pause' | 'resume' | 'stop' | 'reset',
    config?: Record<string, number>,
  ) => {
    const cleanUrl = cudaUrl.replace(/\/+$/, '');
    const res = await fetch(`${cleanUrl}/api/control`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, config }),
    });
    if (res.ok) {
      const next = (await res.json()) as TrainerStatus;
      setCudaStatus(next);
      if (action === 'reset') {
        setCudaHistory([]);
        setCudaChampion(null);
      }
    }
  };

  const handlePullFromCuda = async () => {
    const cleanUrl = cudaUrl.replace(/\/+$/, '');
    const res = await fetch(`${cleanUrl}/api/champion`);
    if (res.ok) {
      const champ = (await res.json()) as ModelWeightsJSON;
      setModelJson(champ);
      setModelSource('CUDA Trainer (live)');
    }
  };

  const handlePlayChampion = (model: ModelWeightsJSON, label: string) => {
    setModelJson(model);
    setModelSource(label);
    setTab('play');
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" />
          <span>Checkers AI</span>
        </div>

        <nav className="nav-tabs" aria-label="Main navigation">
          <button
            className={`nav-tab${tab === 'play' ? ' active' : ''}`}
            onClick={() => setTab('play')}
          >
            Play
          </button>
          <button
            className={`nav-tab${tab === 'train' ? ' active' : ''}`}
            onClick={() => setTab('train')}
          >
            Train &amp; Visualize
          </button>
        </nav>

        <div className="topbar-meta">
          {modelJson && (
            <span className="pill">
              Gen {modelJson.generation ?? 0}
              {modelJson.elo !== undefined ? ` · Elo ${Math.round(modelJson.elo)}` : ''}
            </span>
          )}
          <span className="pill">
            <span className={`pill-dot${cudaConnected ? ' live' : ''}`} />
            {cudaConnected ? 'CUDA connected' : 'Local'}
          </span>
        </div>
      </header>

      <main className="main-content">
        {tab === 'play' ? (
          <PlayView
            modelJson={modelJson}
            modelSource={modelSource}
            onImportModel={(json, label) => {
              setModelJson(json);
              setModelSource(label);
            }}
            cudaConnected={cudaConnected}
            onPullFromCuda={handlePullFromCuda}
          />
        ) : (
          <TrainView
            cudaUrl={cudaUrl}
            onCudaUrlChange={setCudaUrl}
            cudaConnected={cudaConnected}
            cudaStatus={cudaStatus}
            cudaHistory={cudaHistory}
            cudaChampion={cudaChampion}
            onCudaControl={handleCudaControl}
            onReconnectCuda={() => setConnectAttempt((n) => n + 1)}
            onPlayChampion={handlePlayChampion}
          />
        )}
      </main>
    </div>
  );
}
