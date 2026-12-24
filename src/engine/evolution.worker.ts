import {
  fromCanonical,
  getCanonicalLegalMoves,
  rotate180,
  formatMoveLabel,
} from './checkers';
import { CheckersMLP, heuristicEvaluateCanonical, NUM_FEATURES } from './neuralNet';
import type {
  Evaluator,
  GenerationSnapshot,
  GenomeStatus,
  GenomeSummary,
  ModelWeightsJSON,
  ShowcaseFrame,
  ShowcaseGame,
} from './types';

interface Individual {
  id: number;
  net: CheckersMLP;
  sigma: number;
  age: number;
  parentIds: number[];
  fitness: number;
  wins: number;
  draws: number;
  losses: number;
}

interface WorkerConfig {
  popSize: number;
  gamesPerGenome: number;
  initSigma: number;
  eliteFraction: number;
  crossoverRate: number;
  maxPlies: number;
  openingPlies: number;
  evalInterval: number;
  hiddenSizes: number[];
}

type WorkerInbound =
  | { type: 'start'; config?: Partial<WorkerConfig> }
  | { type: 'pause' }
  | { type: 'resume' }
  | { type: 'step'; config?: Partial<WorkerConfig> }
  | { type: 'reset'; config?: Partial<WorkerConfig> }
  | { type: 'getChampion' };

const DEFAULT_CONFIG: WorkerConfig = {
  popSize: 24,
  gamesPerGenome: 6,
  initSigma: 0.09,
  eliteFraction: 0.2,
  crossoverRate: 0.5,
  maxPlies: 120,
  openingPlies: 2,
  evalInterval: 2,
  hiddenSizes: [64, 32],
};

let config: WorkerConfig = { ...DEFAULT_CONFIG };
let population: Individual[] = [];
let hallOfFame: CheckersMLP[] = [];
let generation = 0;
let totalGames = 0;
let nextId = 1;
let running = false;
let timerId: ReturnType<typeof setTimeout> | null = null;
let bestChampionNet: CheckersMLP | null = null;
let bestChampionElo = 1000;
let bestChampionGen = 0;
let lastWinRandom = 0.5;
let lastDrawRandom = 0.0;
let lastWinHeuristic = 0.0;
let lastDrawHeuristic = 0.0;

function makeInitialBoard(): Int8Array {
  const b = new Int8Array(32);
  for (let i = 0; i < 12; i++) b[i] = -1;
  for (let i = 20; i < 32; i++) b[i] = 1;
  return b;
}

function createIndividual(net?: CheckersMLP, sigma = config.initSigma, parentIds: number[] = []): Individual {
  return {
    id: nextId++,
    net: net ?? new CheckersMLP([NUM_FEATURES, ...config.hiddenSizes, 1]),
    sigma,
    age: 0,
    parentIds,
    fitness: 0,
    wins: 0,
    draws: 0,
    losses: 0,
  };
}

function initPopulation(): void {
  generation = 0;
  totalGames = 0;
  nextId = 1;
  hallOfFame = [];
  bestChampionNet = null;
  bestChampionElo = 1000;
  bestChampionGen = 0;
  lastWinRandom = 0.5;
  lastDrawRandom = 0.0;
  lastWinHeuristic = 0.0;
  lastDrawHeuristic = 0.0;
  population = Array.from({ length: config.popSize }, () => createIndividual());
}

function randomOpening(plies: number): Int8Array {
  let b: Int8Array = makeInitialBoard();
  for (let i = 0; i < plies; i++) {
    const moves = getCanonicalLegalMoves(b);
    if (moves.length === 0) break;
    const picked = moves[Math.floor(Math.random() * moves.length)];
    b = picked.nextCanonical;
  }
  return b;
}

function chooseMoveFast(canonical: Int8Array, evaluator: Evaluator | 'random'): {
  nextCanonical: Int8Array;
  isCapture: boolean;
  isManMove: boolean;
  from: number;
  to: number;
  path: number[];
  captured: number[];
} | null {
  const moves = getCanonicalLegalMoves(canonical);
  if (moves.length === 0) return null;
  if (moves.length === 1) {
    const m = moves[0];
    return {
      nextCanonical: m.nextCanonical,
      isCapture: m.captured.length > 0,
      isManMove: m.isManMove,
      from: m.from,
      to: m.to,
      path: m.path,
      captured: m.captured,
    };
  }

  if (evaluator === 'random') {
    const m = moves[Math.floor(Math.random() * moves.length)];
    return {
      nextCanonical: m.nextCanonical,
      isCapture: m.captured.length > 0,
      isManMove: m.isManMove,
      from: m.from,
      to: m.to,
      path: m.path,
      captured: m.captured,
    };
  }

  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < moves.length; i++) {
    const val = -evaluator.evaluateCanonical(moves[i].nextCanonical) + (Math.random() - 0.5) * 1e-4;
    if (val > bestVal) {
      bestVal = val;
      bestIdx = i;
    }
  }
  const m = moves[bestIdx];
  return {
    nextCanonical: m.nextCanonical,
    isCapture: m.captured.length > 0,
    isManMove: m.isManMove,
    from: m.from,
    to: m.to,
    path: m.path,
    captured: m.captured,
  };
}

function materialDiff(canonical: Int8Array): number {
  let diff = 0;
  for (let i = 0; i < 32; i++) {
    const p = canonical[i];
    if (p === 1) diff += 1;
    else if (p === 2) diff += 1.5;
    else if (p === -1) diff -= 1;
    else if (p === -2) diff -= 1.5;
  }
  return diff;
}

/**
 * Returns +1 if p1 (first to move on opening) wins, -1 if p2 wins, 0 for draw.
 */
function playMatch(
  p1: Evaluator | 'random',
  p2: Evaluator | 'random',
  opening: Int8Array,
  maxPlies: number,
): { outcome: -1 | 0 | 1; ply: number; matDiffP1: number } {
  let board: Int8Array = new Int8Array(opening);
  let noProgress = 0;
  let ply = 0;

  while (ply < maxPlies) {
    const active = ply % 2 === 0 ? p1 : p2;
    const chosen = chooseMoveFast(board, active);
    if (!chosen) {
      // Current player loses
      const outcome = ply % 2 === 0 ? -1 : 1;
      const mat = ply % 2 === 0 ? materialDiff(board) : -materialDiff(board);
      return { outcome, ply, matDiffP1: mat };
    }
    noProgress = chosen.isCapture || chosen.isManMove ? 0 : noProgress + 1;
    board = chosen.nextCanonical;
    ply++;
    if (noProgress >= 80) {
      const mat = ply % 2 === 0 ? materialDiff(board) : -materialDiff(board);
      return { outcome: 0, ply, matDiffP1: mat };
    }
  }

  const mat = ply % 2 === 0 ? materialDiff(board) : -materialDiff(board);
  return { outcome: 0, ply, matDiffP1: mat };
}

function recordShowcaseGame(
  blackNet: Evaluator,
  whiteNet: Evaluator,
  blackName: string,
  whiteName: string,
): ShowcaseGame {
  let canonical: Int8Array = makeInitialBoard();
  let turn: 'black' | 'white' = 'black';
  let noProgress = 0;
  let ply = 0;
  const maxPlies = 120;

  const frames: ShowcaseFrame[] = [
    {
      board: fromCanonical(canonical, turn),
      turn,
      from: null,
      to: null,
      captured: [],
      evalScore: blackNet.evaluateCanonical(canonical),
    },
  ];

  let winner: 'black' | 'white' | 'draw' = 'draw';
  let winReason = 'Move limit reached';

  while (ply < maxPlies) {
    const active = turn === 'black' ? blackNet : whiteNet;
    const chosen = chooseMoveFast(canonical, active);
    if (!chosen) {
      winner = turn === 'black' ? 'white' : 'black';
      winReason = `${turn === 'black' ? 'Black' : 'White'} has no legal moves`;
      break;
    }

    const mapSq = turn === 'black' ? (s: number) => s : rotate180;
    const realPath = chosen.path.map(mapSq);
    const realCaptured = chosen.captured.map(mapSq);
    const realFrom = mapSq(chosen.from);
    const realTo = mapSq(chosen.to);
    const label = formatMoveLabel({ path: realPath, captured: realCaptured });

    noProgress = chosen.isCapture || chosen.isManMove ? 0 : noProgress + 1;
    canonical = chosen.nextCanonical;
    turn = turn === 'black' ? 'white' : 'black';
    ply++;

    const evalSide = blackNet.evaluateCanonical(canonical);
    const evalBlack = turn === 'black' ? evalSide : -evalSide;

    frames.push({
      board: fromCanonical(canonical, turn),
      turn,
      from: realFrom,
      to: realTo,
      captured: realCaptured,
      evalScore: evalBlack,
      label,
    });

    const oppHasPiece = canonical.some((v) => v > 0);
    if (!oppHasPiece) {
      winner = turn === 'black' ? 'white' : 'black';
      winReason = 'Captured all enemy pieces';
      break;
    }
    if (noProgress >= 80) {
      winner = 'draw';
      winReason = '40-move rule';
      break;
    }
  }

  return { blackName, whiteName, winner, winReason, frames };
}

function benchmark(
  net: CheckersMLP,
  opponent: Evaluator | 'random',
  pairs: number,
): { winRate: number; drawRate: number } {
  let wins = 0;
  let draws = 0;
  const total = pairs * 2;
  for (let p = 0; p < pairs; p++) {
    const opening = randomOpening(config.openingPlies);
    const r1 = playMatch(net, opponent, opening, config.maxPlies);
    if (r1.outcome === 1) wins++;
    else if (r1.outcome === 0) draws++;

    const r2 = playMatch(opponent, net, opening, config.maxPlies);
    if (r2.outcome === -1) wins++;
    else if (r2.outcome === 0) draws++;
  }
  return { winRate: wins / total, drawRate: draws / total };
}

function estimateElo(winRand: number, drawRand: number, winHeur: number, drawHeur: number): number {
  const sRand = Math.min(0.99, Math.max(0.01, winRand + 0.5 * drawRand));
  const sHeur = Math.min(0.99, Math.max(0.01, winHeur + 0.5 * drawHeur));
  const eloRand = 800 + 400 * Math.log10(sRand / (1 - sRand));
  const eloHeur = 1350 + 400 * Math.log10(sHeur / (1 - sHeur));
  return Math.round(0.45 * eloRand + 0.55 * eloHeur);
}

function tournamentSelect(pool: Individual[], k = 3): Individual {
  let best = pool[Math.floor(Math.random() * pool.length)];
  for (let i = 1; i < k; i++) {
    const cand = pool[Math.floor(Math.random() * pool.length)];
    if (cand.fitness > best.fitness) best = cand;
  }
  return best;
}

const heuristicEval: Evaluator = {
  name: 'Heuristic AI',
  evaluateCanonical: heuristicEvaluateCanonical,
};

function runGeneration(): void {
  if (population.length !== config.popSize) {
    initPopulation();
  }

  const start = performance.now();
  generation++;
  let genGames = 0;

  for (const ind of population) {
    ind.fitness = 0;
    ind.wins = 0;
    ind.draws = 0;
    ind.losses = 0;
  }

  const pairsPerGenome = Math.max(1, Math.floor(config.gamesPerGenome / 2));

  for (let i = 0; i < population.length; i++) {
    const ind = population[i];
    for (let g = 0; g < pairsPerGenome; g++) {
      const opening = randomOpening(config.openingPlies);
      const roll = Math.random();
      let opp: Evaluator | 'random';
      let oppInd: Individual | null = null;

      if (hallOfFame.length > 0 && roll < 0.25) {
        opp = hallOfFame[Math.floor(Math.random() * hallOfFame.length)];
      } else if (roll < 0.40) {
        opp = Math.random() < 0.5 ? heuristicEval : 'random';
      } else {
        let j = Math.floor(Math.random() * (population.length - 1));
        if (j >= i) j++;
        oppInd = population[j];
        opp = oppInd.net;
      }

      const rA = playMatch(ind.net, opp, opening, config.maxPlies);
      const rB = playMatch(opp, ind.net, opening, config.maxPlies);
      genGames += 2;

      const scorePair = (target: Individual, res: { outcome: -1 | 0 | 1; ply: number; matDiffP1: number }, isP1: boolean) => {
        const myOutcome = isP1 ? res.outcome : -res.outcome;
        const myMat = isP1 ? res.matDiffP1 : -res.matDiffP1;
        if (myOutcome === 1) {
          target.wins++;
          target.fitness += 3.0 + 0.3 * (1 - res.ply / config.maxPlies);
        } else if (myOutcome === 0) {
          target.draws++;
          target.fitness += 0.4 * Math.tanh(myMat / 4.0);
        } else {
          target.losses++;
          target.fitness += -3.0 + 0.2 * (res.ply / config.maxPlies);
        }
      };

      scorePair(ind, rA, true);
      scorePair(ind, rB, false);
      if (oppInd) {
        scorePair(oppInd, rA, false);
        scorePair(oppInd, rB, true);
      }
    }
  }

  for (const ind of population) {
    const games = ind.wins + ind.draws + ind.losses;
    if (games > 0) ind.fitness /= games;
  }

  population.sort((a, b) => b.fitness - a.fitness);
  totalGames += genGames;

  const champ = population[0];
  const eliteCount = Math.max(2, Math.round(config.popSize * config.eliteFraction));

  if (generation % config.evalInterval === 0 || generation === 1) {
    const randBench = benchmark(champ.net, 'random', 6);
    const heurBench = benchmark(champ.net, heuristicEval, 6);
    lastWinRandom = randBench.winRate;
    lastDrawRandom = randBench.drawRate;
    lastWinHeuristic = heurBench.winRate;
    lastDrawHeuristic = heurBench.drawRate;
    genGames += 24;
    totalGames += 24;
  }

  const elo = estimateElo(lastWinRandom, lastDrawRandom, lastWinHeuristic, lastDrawHeuristic);
  if (!bestChampionNet || elo >= bestChampionElo || generation === 1) {
    bestChampionNet = champ.net.clone();
    bestChampionElo = elo;
    bestChampionGen = generation;
  }

  if (generation % 4 === 0 || hallOfFame.length === 0) {
    hallOfFame.push(champ.net.clone());
    if (hallOfFame.length > 16) hallOfFame.shift();
  }

  const fitnessValues = population.map((p) => p.fitness);
  const meanFitness = fitnessValues.reduce((s, v) => s + v, 0) / fitnessValues.length;
  const minFitness = fitnessValues[fitnessValues.length - 1];
  const maxFitness = fitnessValues[0];
  const medianFitness = fitnessValues[Math.floor(fitnessValues.length / 2)];
  const variance = fitnessValues.reduce((s, v) => s + (v - meanFitness) ** 2, 0) / fitnessValues.length;
  const diversityScore = Math.sqrt(variance);
  const avgSigma = population.reduce((s, p) => s + p.sigma, 0) / population.length;

  const summary: GenomeSummary[] = population.map((ind, rank) => {
    let status: GenomeStatus;
    if (rank === 0) status = 'champion';
    else if (rank < eliteCount) status = 'elite';
    else if (rank >= config.popSize - Math.ceil(config.popSize * 0.45)) status = 'culled';
    else status = 'offspring';

    return {
      id: ind.id,
      rank: rank + 1,
      fitness: Number(ind.fitness.toFixed(3)),
      wins: ind.wins,
      draws: ind.draws,
      losses: ind.losses,
      age: ind.age,
      sigma: Number(ind.sigma.toFixed(4)),
      parentIds: ind.parentIds.slice(),
      status,
    };
  });

  const showcaseGame = recordShowcaseGame(
    champ.net,
    heuristicEval,
    `Champion #${champ.id} (Gen ${generation})`,
    'Heuristic Baseline',
  );

  const elapsedSec = (performance.now() - start) / 1000;
  const snapshot: GenerationSnapshot = {
    generation,
    timestamp: Date.now(),
    device: 'Browser Web Worker (CPU)',
    elapsedSec: Number(elapsedSec.toFixed(3)),
    gamesPlayed: genGames,
    gamesPerSec: Number((genGames / Math.max(0.001, elapsedSec)).toFixed(1)),
    bestFitness: Number(maxFitness.toFixed(3)),
    meanFitness: Number(meanFitness.toFixed(3)),
    medianFitness: Number(medianFitness.toFixed(3)),
    minFitness: Number(minFitness.toFixed(3)),
    maxFitness: Number(maxFitness.toFixed(3)),
    championId: champ.id,
    championElo: elo,
    championAge: champ.age,
    avgSigma: Number(avgSigma.toFixed(4)),
    winRateVsRandom: Number(lastWinRandom.toFixed(3)),
    drawRateVsRandom: Number(lastDrawRandom.toFixed(3)),
    winRateVsHeuristic: Number(lastWinHeuristic.toFixed(3)),
    drawRateVsHeuristic: Number(lastDrawHeuristic.toFixed(3)),
    hofSize: hallOfFame.length,
    diversityScore: Number(diversityScore.toFixed(3)),
    population: summary,
    showcaseGame,
  };

  const nextPop: Individual[] = [];
  for (let i = 0; i < eliteCount; i++) {
    const elite = population[i];
    elite.age += 1;
    nextPop.push(elite);
  }

  const injectImmigrants = diversityScore < 0.12 ? 1 : 0;
  while (nextPop.length < config.popSize - injectImmigrants) {
    const p1 = tournamentSelect(population, 3);
    const tau = 0.18;
    const newSigma = Math.min(0.25, Math.max(0.015, p1.sigma * Math.exp(tau * (Math.random() * 2 - 1))));
    let childNet: CheckersMLP;
    let parentIds: number[];

    if (Math.random() < config.crossoverRate) {
      const p2 = tournamentSelect(population, 3);
      childNet = p1.net.crossover(p2.net).mutate(newSigma);
      parentIds = [p1.id, p2.id];
    } else {
      childNet = p1.net.mutate(newSigma);
      parentIds = [p1.id];
    }
    nextPop.push(createIndividual(childNet, newSigma, parentIds));
  }

  while (nextPop.length < config.popSize) {
    nextPop.push(createIndividual());
  }

  population = nextPop;

  self.postMessage({
    type: 'snapshot',
    snapshot,
    totalGames,
    champion: bestChampionNet.toJSON({
      name: `Browser Champion (Gen ${bestChampionGen})`,
      generation: bestChampionGen,
      elo: bestChampionElo,
      fitness: snapshot.bestFitness,
      winRateRandom: snapshot.winRateVsRandom ?? undefined,
      winRateHeuristic: snapshot.winRateVsHeuristic ?? undefined,
      trainedOn: 'Browser Web Worker',
    }),
  });
}

function scheduleNext(): void {
  if (!running) return;
  timerId = setTimeout(() => {
    if (!running) return;
    runGeneration();
    scheduleNext();
  }, 40);
}

function stopLoop(): void {
  running = false;
  if (timerId !== null) {
    clearTimeout(timerId);
    timerId = null;
  }
}

self.onmessage = (event: MessageEvent<WorkerInbound>) => {
  const msg = event.data;
  if (msg.type === 'reset') {
    stopLoop();
    if (msg.config) config = { ...config, ...msg.config };
    initPopulation();
    self.postMessage({ type: 'reset_done' });
  } else if (msg.type === 'start') {
    if (msg.config) {
      const needsReset =
        msg.config.popSize !== undefined && msg.config.popSize !== config.popSize;
      config = { ...config, ...msg.config };
      if (needsReset || population.length === 0) initPopulation();
    } else if (population.length === 0) {
      initPopulation();
    }
    if (!running) {
      running = true;
      self.postMessage({ type: 'state', running: true });
      scheduleNext();
    }
  } else if (msg.type === 'pause') {
    stopLoop();
    self.postMessage({ type: 'state', running: false });
  } else if (msg.type === 'resume') {
    if (population.length === 0) initPopulation();
    if (!running) {
      running = true;
      self.postMessage({ type: 'state', running: true });
      scheduleNext();
    }
  } else if (msg.type === 'step') {
    stopLoop();
    if (msg.config) config = { ...config, ...msg.config };
    if (population.length === 0) initPopulation();
    runGeneration();
    self.postMessage({ type: 'state', running: false });
  } else if (msg.type === 'getChampion') {
    if (bestChampionNet) {
      const json: ModelWeightsJSON = bestChampionNet.toJSON({
        name: `Browser Champion (Gen ${bestChampionGen})`,
        generation: bestChampionGen,
        elo: bestChampionElo,
        trainedOn: 'Browser Web Worker',
      });
      self.postMessage({ type: 'champion', champion: json });
    }
  }
};
