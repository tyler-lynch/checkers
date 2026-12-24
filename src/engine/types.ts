export type Player = 'black' | 'white';
export type Piece = -2 | -1 | 0 | 1 | 2;
export type Winner = 'black' | 'white' | 'draw' | null;

export interface Move {
  from: number; // real 0..31 square
  to: number; // real 0..31 square
  path: number[]; // full sequence of real 0..31 squares [from, ..., to]
  captured: number[]; // real 0..31 squares of jumped enemy pieces
  isPromotion: boolean;
  label?: string; // PDN notation like "11-15" or "23x14x7"
}

export interface MoveRecord {
  move: Move;
  player: Player;
  evalBlack: number;
  label: string;
}

export interface GameState {
  board: number[]; // length 32, real orientation (+1/+2 Black, -1/-2 White)
  turn: Player;
  noProgressPlies: number;
  positionCounts: Record<string, number>;
  moveHistory: MoveRecord[];
  winner: Winner;
  winReason: string | null;
  ply: number;
}

export interface LayerWeightsJSON {
  weights: number[][]; // shape [in_dim, out_dim]
  bias: number[]; // length [out_dim]
}

export interface ModelWeightsJSON {
  format: 'checkers-evo-mlp-v1';
  architecture: number[];
  activation: 'tanh';
  name?: string;
  generation?: number;
  elo?: number;
  fitness?: number;
  winRateRandom?: number;
  winRateHeuristic?: number;
  trainedOn?: string;
  createdAt?: string;
  layers: LayerWeightsJSON[];
}

export interface ShowcaseFrame {
  board: number[]; // real orientation length 32
  turn: Player;
  from: number | null;
  to: number | null;
  captured: number[];
  evalScore: number; // Black perspective [-1, 1]
  label?: string;
}

export interface ShowcaseGame {
  blackName: string;
  whiteName: string;
  winner: 'black' | 'white' | 'draw';
  winReason: string;
  frames: ShowcaseFrame[];
}

export type GenomeStatus = 'champion' | 'elite' | 'offspring' | 'culled' | 'immigrant';

export interface GenomeSummary {
  id: number;
  rank: number;
  fitness: number;
  wins: number;
  draws: number;
  losses: number;
  age: number;
  sigma: number;
  parentIds: number[];
  status: GenomeStatus;
}

export interface GenerationSnapshot {
  generation: number;
  timestamp: number;
  device: string;
  elapsedSec: number;
  gamesPlayed: number;
  gamesPerSec: number;
  bestFitness: number;
  meanFitness: number;
  medianFitness: number;
  minFitness: number;
  maxFitness: number;
  championId: number;
  championElo: number;
  championAge: number;
  avgSigma: number;
  winRateVsRandom: number | null;
  drawRateVsRandom: number | null;
  winRateVsHeuristic: number | null;
  drawRateVsHeuristic: number | null;
  hofSize: number;
  diversityScore: number;
  population: GenomeSummary[];
  showcaseGame?: ShowcaseGame | null;
}

export interface TrainerConfig {
  popSize: number;
  targetGenerations: number;
  batchGames: number;
  gamesPerGenome: number;
  eliteFraction: number;
  tournamentK: number;
  crossoverRate: number;
  initSigma: number;
  hiddenSizes: number[];
  maxPlies: number;
  openingPlies: number;
  evalInterval: number;
}

export interface TrainerStatus {
  running: boolean;
  paused: boolean;
  generation: number;
  targetGenerations: number;
  device: string;
  cudaAvailable: boolean;
  gamesPerSec: number;
  totalGames: number;
  bestElo: number;
  config: TrainerConfig;
}

export interface Evaluator {
  readonly name: string;
  evaluateCanonical(canonical: Int8Array | number[]): number;
}

export type GameMode = 'evolved' | 'heuristic' | 'local';
export type DifficultyDepth = 1 | 3 | 5;
export type TrainSource = 'cuda' | 'browser' | 'replay';
