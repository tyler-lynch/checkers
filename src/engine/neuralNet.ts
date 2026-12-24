import { CENTER_SQUARES, sqToRowCol, toCanonical } from './checkers';
import type { Evaluator, GameState, ModelWeightsJSON } from './types';

export const NUM_FEATURES = 136;

/**
 * Shared 136-feature vector extracted from a canonical board (current player = +1/+2).
 * Matches trainer/env.py extract_features() bit-for-bit.
 */
export function extractFeatures(canonical: Int8Array | number[]): Float32Array {
  const f = new Float32Array(NUM_FEATURES);
  let myMen = 0;
  let myKings = 0;
  let oppMen = 0;
  let oppKings = 0;
  let myBackRow = 0;
  let oppBackRow = 0;

  for (let i = 0; i < 32; i++) {
    const p = canonical[i];
    if (p === 1) {
      f[i] = 1.0;
      myMen++;
      if (i >= 28) myBackRow++;
    } else if (p === 2) {
      f[32 + i] = 1.0;
      myKings++;
      if (i >= 28) myBackRow++;
    } else if (p === -1) {
      f[64 + i] = 1.0;
      oppMen++;
      if (i < 4) oppBackRow++;
    } else if (p === -2) {
      f[96 + i] = 1.0;
      oppKings++;
      if (i < 4) oppBackRow++;
    }
  }

  f[128] = myMen / 12.0;
  f[129] = myKings / 12.0;
  f[130] = oppMen / 12.0;
  f[131] = oppKings / 12.0;
  f[132] = (myMen + 1.5 * myKings - (oppMen + 1.5 * oppKings)) / 12.0;
  f[133] = myBackRow / 4.0;
  f[134] = oppBackRow / 4.0;
  f[135] = (myMen + myKings + oppMen + oppKings) / 24.0;

  return f;
}

/**
 * Shared classic positional/material heuristic evaluation from canonical board.
 * Returns value in [-1, 1] for the side to move. Matches trainer/env.py heuristic_eval().
 */
export function heuristicEvaluateCanonical(canonical: Int8Array | number[]): number {
  let myScore = 0;
  let oppScore = 0;

  for (let i = 0; i < 32; i++) {
    const p = canonical[i];
    if (p === 0) continue;
    const [row] = sqToRowCol(i);
    const inCenter = CENTER_SQUARES.has(i) ? 0.1 : 0.0;

    if (p === 1) {
      myScore += 1.0 + (7 - row) * 0.05 + inCenter + (i >= 28 ? 0.12 : 0.0);
    } else if (p === 2) {
      myScore += 1.65 + inCenter + (i >= 28 ? 0.05 : 0.0);
    } else if (p === -1) {
      oppScore += 1.0 + row * 0.05 + inCenter + (i < 4 ? 0.12 : 0.0);
    } else if (p === -2) {
      oppScore += 1.65 + inCenter + (i < 4 ? 0.05 : 0.0);
    }
  }

  return Math.tanh((myScore - oppScore) / 4.0);
}

export const heuristicEvaluator: Evaluator = {
  name: 'Classic Heuristic AI',
  evaluateCanonical: heuristicEvaluateCanonical,
};

function gaussianRandom(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function round5(x: number): number {
  return Math.round(x * 1e5) / 1e5;
}

export interface LayerBuffer {
  inDim: number;
  outDim: number;
  weights: Float32Array; // row-major [inDim * outDim]
  bias: Float32Array; // [outDim]
}

export class CheckersMLP implements Evaluator {
  public readonly architecture: number[];
  public readonly layers: LayerBuffer[];
  public readonly name: string;
  public metadata: Partial<Omit<ModelWeightsJSON, 'format' | 'architecture' | 'activation' | 'layers'>>;
  private readonly scratch: Float32Array[];

  constructor(
    architecture: number[] = [NUM_FEATURES, 64, 32, 1],
    layers?: LayerBuffer[],
    metadata: Partial<Omit<ModelWeightsJSON, 'format' | 'architecture' | 'activation' | 'layers'>> = {},
  ) {
    this.architecture = architecture.slice();
    this.metadata = { ...metadata };
    this.name = metadata.name ?? 'Evolved MLP';

    if (layers) {
      this.layers = layers;
    } else {
      this.layers = [];
      for (let l = 0; l < architecture.length - 1; l++) {
        const inDim = architecture[l];
        const outDim = architecture[l + 1];
        const limit = Math.sqrt(2.0 / (inDim + outDim));
        const weights = new Float32Array(inDim * outDim);
        for (let i = 0; i < weights.length; i++) {
          weights[i] = gaussianRandom() * limit;
        }
        this.layers.push({
          inDim,
          outDim,
          weights,
          bias: new Float32Array(outDim),
        });
      }
    }

    this.scratch = this.layers.map((layer) => new Float32Array(layer.outDim));
  }

  static fromJSON(json: ModelWeightsJSON): CheckersMLP {
    if (json.format !== 'checkers-evo-mlp-v1') {
      throw new Error(`Unsupported model format: ${String(json.format)}`);
    }
    if (!Array.isArray(json.layers) || json.layers.length === 0) {
      throw new Error('Model JSON contains no layers');
    }

    const architecture: number[] = [json.layers[0].weights.length];
    const layers: LayerBuffer[] = [];

    for (let l = 0; l < json.layers.length; l++) {
      const layer = json.layers[l];
      const inDim = layer.weights.length;
      const outDim = layer.bias.length;
      if (inDim === 0 || outDim === 0) {
        throw new Error(`Invalid dimensions in layer ${l}`);
      }
      if (layer.weights[0].length !== outDim) {
        throw new Error(`Layer ${l} weight width ${layer.weights[0].length} != bias length ${outDim}`);
      }
      const flat = new Float32Array(inDim * outDim);
      for (let r = 0; r < inDim; r++) {
        const row = layer.weights[r];
        const offset = r * outDim;
        for (let c = 0; c < outDim; c++) {
          flat[offset + c] = row[c];
        }
      }
      layers.push({
        inDim,
        outDim,
        weights: flat,
        bias: Float32Array.from(layer.bias),
      });
      architecture.push(outDim);
    }

    return new CheckersMLP(architecture, layers, {
      name: json.name,
      generation: json.generation,
      elo: json.elo,
      fitness: json.fitness,
      winRateRandom: json.winRateRandom,
      winRateHeuristic: json.winRateHeuristic,
      trainedOn: json.trainedOn,
      createdAt: json.createdAt,
    });
  }

  forwardFeatures(features: Float32Array): number {
    let input = features;
    for (let l = 0; l < this.layers.length; l++) {
      const { inDim, outDim, weights, bias } = this.layers[l];
      const out = this.scratch[l];

      for (let c = 0; c < outDim; c++) {
        out[c] = bias[c];
      }
      for (let r = 0; r < inDim; r++) {
        const x = input[r];
        if (x === 0) continue; // fast sparsity exploit for 128 binary board features
        const offset = r * outDim;
        for (let c = 0; c < outDim; c++) {
          out[c] += x * weights[offset + c];
        }
      }
      for (let c = 0; c < outDim; c++) {
        out[c] = Math.tanh(out[c]);
      }
      input = out;
    }
    return input[0];
  }

  evaluateCanonical(canonical: Int8Array | number[]): number {
    return this.forwardFeatures(extractFeatures(canonical));
  }

  evaluateState(state: GameState): number {
    return this.evaluateCanonical(toCanonical(state.board, state.turn));
  }

  clone(): CheckersMLP {
    const clonedLayers = this.layers.map((layer) => ({
      inDim: layer.inDim,
      outDim: layer.outDim,
      weights: new Float32Array(layer.weights),
      bias: new Float32Array(layer.bias),
    }));
    return new CheckersMLP(this.architecture, clonedLayers, this.metadata);
  }

  mutate(sigma: number, sparseProb = 0.25): CheckersMLP {
    const child = this.clone();
    for (const layer of child.layers) {
      for (let i = 0; i < layer.weights.length; i++) {
        if (Math.random() < sparseProb) {
          layer.weights[i] += gaussianRandom() * sigma * 1.5;
        } else {
          layer.weights[i] += gaussianRandom() * sigma * 0.35;
        }
      }
      for (let i = 0; i < layer.bias.length; i++) {
        layer.bias[i] += gaussianRandom() * sigma * 0.5;
      }
    }
    return child;
  }

  crossover(other: CheckersMLP): CheckersMLP {
    const child = this.clone();
    for (let l = 0; l < child.layers.length; l++) {
      const cw = child.layers[l].weights;
      const ow = other.layers[l].weights;
      for (let i = 0; i < cw.length; i++) {
        if (Math.random() < 0.5) cw[i] = ow[i];
      }
      const cb = child.layers[l].bias;
      const ob = other.layers[l].bias;
      for (let i = 0; i < cb.length; i++) {
        if (Math.random() < 0.5) cb[i] = ob[i];
      }
    }
    return child;
  }

  toJSON(
    overrideMeta: Partial<Omit<ModelWeightsJSON, 'format' | 'architecture' | 'activation' | 'layers'>> = {},
  ): ModelWeightsJSON {
    const meta = { ...this.metadata, ...overrideMeta };
    return {
      format: 'checkers-evo-mlp-v1',
      architecture: this.architecture.slice(),
      activation: 'tanh',
      name: meta.name ?? 'Evolved MLP',
      generation: meta.generation,
      elo: meta.elo,
      fitness: meta.fitness,
      winRateRandom: meta.winRateRandom,
      winRateHeuristic: meta.winRateHeuristic,
      trainedOn: meta.trainedOn,
      createdAt: meta.createdAt ?? new Date().toISOString(),
      layers: this.layers.map((layer) => {
        const weights: number[][] = [];
        for (let r = 0; r < layer.inDim; r++) {
          const row = new Array<number>(layer.outDim);
          const offset = r * layer.outDim;
          for (let c = 0; c < layer.outDim; c++) {
            row[c] = round5(layer.weights[offset + c]);
          }
          weights.push(row);
        }
        return {
          weights,
          bias: Array.from(layer.bias, round5),
        };
      }),
    };
  }
}

export const randomEvaluator: Evaluator = {
  name: 'Random AI',
  evaluateCanonical: () => Math.random() * 2 - 1,
};
