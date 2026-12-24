import fs from 'node:fs';
import { describe, expect, it } from 'vitest';
import { CheckersMLP, extractFeatures, heuristicEvaluateCanonical } from '../neuralNet';
import type { ModelWeightsJSON } from '../types';

interface ParityFixture {
  boards: number[][];
  model: ModelWeightsJSON;
  features: number[][];
  heuristic: number[];
  mlp: number[];
}

const fixturePath = process.env.CHECKERS_PARITY_FIXTURE;

describe.skipIf(!fixturePath)('Python <-> TypeScript parity', () => {
  it('matches 136 features, heuristic eval, and MLP outputs within 1e-5', () => {
    const raw = fs.readFileSync(fixturePath!, 'utf-8');
    const fx = JSON.parse(raw) as ParityFixture;
    const net = CheckersMLP.fromJSON(fx.model);

    let maxFeatDiff = 0;
    let maxHeurDiff = 0;
    let maxMlpDiff = 0;

    for (let i = 0; i < fx.boards.length; i++) {
      const board = Int8Array.from(fx.boards[i]);
      const tsFeat = extractFeatures(board);
      const pyFeat = fx.features[i];
      for (let j = 0; j < 136; j++) {
        maxFeatDiff = Math.max(maxFeatDiff, Math.abs(tsFeat[j] - pyFeat[j]));
      }

      const tsHeur = heuristicEvaluateCanonical(board);
      maxHeurDiff = Math.max(maxHeurDiff, Math.abs(tsHeur - fx.heuristic[i]));

      const tsMlp = net.evaluateCanonical(board);
      maxMlpDiff = Math.max(maxMlpDiff, Math.abs(tsMlp - fx.mlp[i]));
    }

    expect(maxFeatDiff).toBeLessThan(1e-5);
    expect(maxHeurDiff).toBeLessThan(1e-5);
    expect(maxMlpDiff).toBeLessThan(1e-5);
  });
});
