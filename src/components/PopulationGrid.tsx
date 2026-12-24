import { useState } from 'react';
import type { GenomeSummary } from '../engine/types';

interface PopulationGridProps {
  generation: number;
  population: GenomeSummary[];
  diversityScore: number;
  avgSigma: number;
}

export default function PopulationGrid({
  generation,
  population,
  diversityScore,
  avgSigma,
}: PopulationGridProps) {
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const active =
    population.find((g) => g.id === selectedId) ?? population[0] ?? null;

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <div style={{ fontWeight: 650, fontSize: 14 }}>
          Population Survival — Gen {generation} ({population.length} genomes)
        </div>
        <div className="model-stats">
          <span>Diversity {diversityScore.toFixed(3)}</span>
          <span>Avg σ {avgSigma.toFixed(4)}</span>
        </div>
      </div>

      <div className="legend" style={{ marginTop: 8 }}>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'rgba(231,177,106,0.55)' }} />
          Champion
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'rgba(110,192,136,0.45)' }} />
          Elite survived
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'rgba(120,168,216,0.4)' }} />
          Offspring
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: 'rgba(223,108,99,0.4)' }} />
          Culled
        </span>
      </div>

      <div className="pop-grid">
        {population.map((g) => (
          <button
            key={g.id}
            type="button"
            className={`genome-tile ${g.status}${active?.id === g.id ? ' selected' : ''}`}
            onMouseEnter={() => setSelectedId(g.id)}
            onClick={() => setSelectedId(g.id)}
            title={`#${g.id} rank ${g.rank} (${g.status}) fit ${g.fitness}`}
          >
            <span style={{ fontWeight: 700 }}>{g.rank}</span>
            <span style={{ opacity: 0.8, fontSize: 9 }}>{g.fitness.toFixed(1)}</span>
          </button>
        ))}
      </div>

      {active && (
        <div className="inspector">
          <span>
            <strong>Genome #{active.id}</strong> ({active.status})
          </span>
          <span>Rank {active.rank}</span>
          <span>Fit {active.fitness.toFixed(3)}</span>
          <span>
            W-D-L {active.wins}-{active.draws}-{active.losses}
          </span>
          <span>Age {active.age}</span>
          <span>σ {active.sigma.toFixed(4)}</span>
          <span>
            Parents: {active.parentIds.length > 0 ? active.parentIds.map((p) => `#${p}`).join(', ') : 'seed'}
          </span>
        </div>
      )}
    </div>
  );
}
