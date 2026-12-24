"""Survival-of-the-Fittest co-evolutionary trainer for American Checkers.

Supports NVIDIA CUDA (TF32 + cuBLAS batched GEMM), Apple Silicon MPS, and CPU.
Exports champion.json and training_history.json directly consumable by the React UI.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import torch

from .env import VectorizedCheckersEnv, play_showcase_game, segmented_argmax
from .model import (
    PopulationNet,
    evaluate_weight_dict,
    export_weights_dict,
)


@dataclass
class EvolutionConfig:
    device: str = "auto"
    pop_size: int = 64
    hidden_sizes: tuple[int, int] = (64, 32)
    batch_games: int = 512
    games_per_genome: int = 12
    elite_fraction: float = 0.15
    tournament_k: int = 4
    crossover_rate: float = 0.5
    init_sigma: float = 0.08
    hof_size: int = 24
    hof_interval: int = 5
    eval_interval: int = 2
    max_plies: int = 160
    opening_plies: int = 2
    target_generations: int = 200
    export_dir: str = "public/models"
    checkpoint_dir: str = "trainer/runs/latest"
    seed: int = 42

    def to_camel_dict(self) -> dict:
        return {
            "popSize": self.pop_size,
            "targetGenerations": self.target_generations,
            "batchGames": self.batch_games,
            "gamesPerGenome": self.games_per_genome,
            "eliteFraction": self.elite_fraction,
            "tournamentK": self.tournament_k,
            "crossoverRate": self.crossover_rate,
            "initSigma": self.init_sigma,
            "hiddenSizes": list(self.hidden_sizes),
            "maxPlies": self.max_plies,
            "openingPlies": self.opening_plies,
            "evalInterval": self.eval_interval,
        }


def resolve_device(requested: str = "auto") -> tuple[torch.device, str, bool]:
    cuda_ok = torch.cuda.is_available()
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if requested == "cuda":
        if not cuda_ok:
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        dev = torch.device("cuda")
    elif requested == "mps":
        if not mps_ok:
            raise RuntimeError("MPS requested but not available")
        dev = torch.device("mps")
    elif requested == "cpu":
        dev = torch.device("cpu")
    else:
        if cuda_ok:
            dev = torch.device("cuda")
        elif mps_ok:
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
        label = f"cuda: {gpu_name}"
    elif dev.type == "mps":
        label = "mps: Apple Silicon"
    else:
        label = "cpu"

    return dev, label, cuda_ok


def estimate_elo(win_rand: float, draw_rand: float, win_heur: float, draw_heur: float) -> float:
    s_rand = min(0.99, max(0.01, win_rand + 0.5 * draw_rand))
    s_heur = min(0.99, max(0.01, win_heur + 0.5 * draw_heur))
    elo_rand = 800.0 + 400.0 * math.log10(s_rand / (1.0 - s_rand))
    elo_heur = 1350.0 + 400.0 * math.log10(s_heur / (1.0 - s_heur))
    return round(0.45 * elo_rand + 0.55 * elo_heur, 1)


# Policy code encoding for batched simulation:
# >= 0 : population genome index
# -1   : random policy
# -2   : classic heuristic policy
# <= -100 : Hall-of-Fame index = -(code + 100)
POLICY_RANDOM = -1
POLICY_HEURISTIC = -2
HOF_OFFSET = -100


class EvolutionTrainer:
    """Runs vectorized Survival-of-the-Fittest Checkers evolution."""

    def __init__(self, config: EvolutionConfig) -> None:
        self.config = config
        self.device, self.device_label, self.cuda_available = resolve_device(config.device)
        self.rng = random.Random(config.seed)
        torch.manual_seed(config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)

        self.env = VectorizedCheckersEnv(self.device)
        self.pop = PopulationNet(
            pop_size=config.pop_size,
            hidden_sizes=config.hidden_sizes,
            init_sigma=config.init_sigma,
            device=self.device,
            seed=config.seed,
        )

        self.generation = 0
        self.total_games = 0
        self.last_games_per_sec = 0.0
        self.hall_of_fame: list[dict[str, torch.Tensor]] = []
        self.history: list[dict] = []

        self.best_champion_weights: Optional[dict[str, torch.Tensor]] = None
        self.best_champion_elo = 1000.0
        self.best_champion_gen = 0
        self.best_champion_fitness = 0.0
        self.best_champion_win_rand = 0.5
        self.best_champion_win_heur = 0.0
        self.last_win_rand = 0.5
        self.last_draw_rand = 0.0
        self.last_win_heur = 0.0
        self.last_draw_heur = 0.0

        self.export_dir = Path(config.export_dir)
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def _eval_policies(
        self,
        cand_next_boards: torch.Tensor,
        cand_policy: torch.Tensor,
    ) -> torch.Tensor:
        """Return candidate move scores (-value(next_canonical)) for mixed policy codes."""
        M = cand_next_boards.shape[0]
        scores = torch.empty(M, dtype=torch.float32, device=self.device)
        if M == 0:
            return scores

        # Only compute neural features if any neural policy is active
        need_features = bool(((cand_policy >= 0) | (cand_policy <= HOF_OFFSET)).any().item())
        features = self.env.extract_features(cand_next_boards) if need_features else None

        pop_mask = cand_policy >= 0
        if pop_mask.any():
            assert features is not None
            scores[pop_mask] = -self.pop.evaluate_candidates(features[pop_mask], cand_policy[pop_mask])

        rand_mask = cand_policy == POLICY_RANDOM
        if rand_mask.any():
            scores[rand_mask] = torch.rand(int(rand_mask.sum().item()), device=self.device)

        heur_mask = cand_policy == POLICY_HEURISTIC
        if heur_mask.any():
            scores[heur_mask] = -self.env.heuristic_eval(cand_next_boards[heur_mask])

        hof_mask = cand_policy <= HOF_OFFSET
        if hof_mask.any() and self.hall_of_fame:
            assert features is not None
            hof_slots = -(cand_policy[hof_mask] + 100)
            scores[hof_mask] = -self.pop.evaluate_external_weights(
                self.hall_of_fame, features[hof_mask], hof_slots
            )

        # Tiny jitter breaks exact ties cleanly
        scores = scores + (torch.rand(M, device=self.device) - 0.5) * 1e-4
        return scores

    @torch.inference_mode()
    def _play_batch(
        self,
        openings: torch.Tensor,
        p1_codes: torch.Tensor,
        p2_codes: torch.Tensor,
        max_plies: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Play B games concurrently on GPU.

        Returns:
            outcomes_p1: int8 [B] (+1 P1 win, -1 P2 win, 0 draw)
            plies: int32 [B]
            mat_diff_p1: float32 [B] (P1 material - P2 material at termination)
        """
        B = openings.shape[0]
        boards = openings.clone()
        no_progress = torch.zeros(B, dtype=torch.int32, device=self.device)
        plies = torch.zeros(B, dtype=torch.int32, device=self.device)
        active = torch.ones(B, dtype=torch.bool, device=self.device)
        outcomes_p1 = torch.zeros(B, dtype=torch.int8, device=self.device)
        mat_diff_p1 = torch.zeros(B, dtype=torch.float32, device=self.device)

        for ply in range(max_plies):
            active_idx = active.nonzero(as_tuple=False).squeeze(1)
            A = active_idx.numel()
            if A == 0:
                break

            active_boards = boards[active_idx]
            active_policy = p1_codes[active_idx] if (ply % 2 == 0) else p2_codes[active_idx]

            cand_g, cand_next, cand_cap, cand_man = self.env.generate_moves(active_boards)
            cand_policy = active_policy[cand_g] if cand_g.numel() > 0 else torch.empty(0, dtype=torch.long, device=self.device)
            scores = self._eval_policies(cand_next, cand_policy)
            chosen_idx = segmented_argmax(cand_g, scores, A)

            has_move = chosen_idx >= 0
            if (~has_move).any():
                # Side to move has no legal moves -> loses
                lost_games = active_idx[~has_move]
                outcomes_p1[lost_games] = -1 if (ply % 2 == 0) else 1
                plies[lost_games] = ply
                md = self.env.material_diff(active_boards[~has_move])
                mat_diff_p1[lost_games] = md if (ply % 2 == 0) else -md
                active[lost_games] = False

            if has_move.any():
                cont_games = active_idx[has_move]
                pick = chosen_idx[has_move]
                next_b = cand_next[pick]
                is_progress = cand_cap[pick] | cand_man[pick]

                boards[cont_games] = next_b
                no_progress[cont_games] = torch.where(
                    is_progress,
                    torch.zeros_like(no_progress[cont_games]),
                    no_progress[cont_games] + 1,
                )
                plies[cont_games] = ply + 1

                # Immediate win if next player has no pieces left
                opp_has_piece = (next_b > 0).any(dim=1)
                if (~opp_has_piece).any():
                    won_games = cont_games[~opp_has_piece]
                    outcomes_p1[won_games] = 1 if (ply % 2 == 0) else -1
                    md = self.env.material_diff(next_b[~opp_has_piece])
                    # After flip, next_b is from next player's perspective
                    mat_diff_p1[won_games] = -md if (ply % 2 == 0) else md
                    active[won_games] = False

                # 40-move (80-ply) no-progress draw
                drawn = opp_has_piece & (no_progress[cont_games] >= 80)
                if drawn.any():
                    d_games = cont_games[drawn]
                    outcomes_p1[d_games] = 0
                    md = self.env.material_diff(next_b[drawn])
                    mat_diff_p1[d_games] = -md if (ply % 2 == 0) else md
                    active[d_games] = False

        # Any remaining games hit max_plies -> draw with material tie-break signal
        if active.any():
            rem = active.nonzero(as_tuple=False).squeeze(1)
            outcomes_p1[rem] = 0
            plies[rem] = max_plies
            md = self.env.material_diff(boards[rem])
            mat_diff_p1[rem] = md if (max_plies % 2 == 0) else -md

        return outcomes_p1, plies, mat_diff_p1

    def _build_generation_matchups(self) -> tuple[list[int], list[int]]:
        """Return paired matchup lists (p1_codes, p2_codes). Each pair appears twice with swapped colors."""
        P = self.config.pop_size
        pairs_per_genome = max(1, self.config.games_per_genome // 2)
        p1: list[int] = []
        p2: list[int] = []

        for i in range(P):
            for _ in range(pairs_per_genome):
                r = self.rng.random()
                if self.hall_of_fame and r < 0.25:
                    hof_i = self.rng.randrange(len(self.hall_of_fame))
                    opp = HOF_OFFSET - hof_i
                elif r < 0.40:
                    opp = POLICY_HEURISTIC if self.rng.random() < 0.5 else POLICY_RANDOM
                else:
                    j = self.rng.randrange(P - 1)
                    if j >= i:
                        j += 1
                    opp = j

                # Swap colors on identical opening
                p1.extend([i, opp])
                p2.extend([opp, i])

        return p1, p2

    @torch.inference_mode()
    def _benchmark_genome(
        self, genome_idx: int, opp_code: int, num_pairs: int = 32
    ) -> tuple[float, float]:
        openings = self.env.random_openings(num_pairs, self.config.opening_plies)
        # Duplicate each opening for paired Black/White evaluation
        paired_openings = openings.repeat_interleave(2, dim=0)
        p1 = torch.empty(num_pairs * 2, dtype=torch.long, device=self.device)
        p2 = torch.empty(num_pairs * 2, dtype=torch.long, device=self.device)
        p1[0::2] = genome_idx
        p2[0::2] = opp_code
        p1[1::2] = opp_code
        p2[1::2] = genome_idx

        outcomes, _, _ = self._play_batch(paired_openings, p1, p2, self.config.max_plies)
        g_wins = ((outcomes[0::2] == 1).sum() + (outcomes[1::2] == -1).sum()).item()
        draws = (outcomes == 0).sum().item()
        total = float(num_pairs * 2)
        return g_wins / total, draws / total

    def _tournament_select(self, fitness: list[float], k: int) -> int:
        P = len(fitness)
        best = self.rng.randrange(P)
        for _ in range(k - 1):
            cand = self.rng.randrange(P)
            if fitness[cand] > fitness[best]:
                best = cand
        return best

    @torch.inference_mode()
    def step_generation(self) -> dict:
        t0 = time.perf_counter()
        self.generation += 1
        P = self.config.pop_size
        max_plies = self.config.max_plies

        p1_list, p2_list = self._build_generation_matchups()
        total_match_games = len(p1_list)
        num_pairs = total_match_games // 2

        # Shared random openings per pair
        all_openings = self.env.random_openings(num_pairs, self.config.opening_plies).repeat_interleave(2, dim=0)
        p1_all = torch.tensor(p1_list, dtype=torch.long, device=self.device)
        p2_all = torch.tensor(p2_list, dtype=torch.long, device=self.device)

        fitness_sum = [0.0] * P
        wins = [0] * P
        draws = [0] * P
        losses = [0] * P
        game_counts = [0] * P

        # Execute games in GPU batches
        batch_size = max(2, (self.config.batch_games // 2) * 2)
        for start in range(0, total_match_games, batch_size):
            end = min(total_match_games, start + batch_size)
            outcomes, plies, mat_diff = self._play_batch(
                all_openings[start:end], p1_all[start:end], p2_all[start:end], max_plies
            )
            o_cpu = outcomes.tolist()
            p_cpu = plies.tolist()
            m_cpu = mat_diff.tolist()
            g1_cpu = p1_list[start:end]
            g2_cpu = p2_list[start:end]

            for g1, g2, out, ply, md in zip(g1_cpu, g2_cpu, o_cpu, p_cpu, m_cpu):
                if g1 >= 0:
                    game_counts[g1] += 1
                    if out == 1:
                        wins[g1] += 1
                        fitness_sum[g1] += 3.0 + 0.3 * (1.0 - ply / max_plies)
                    elif out == 0:
                        draws[g1] += 1
                        fitness_sum[g1] += 0.4 * math.tanh(md / 4.0)
                    else:
                        losses[g1] += 1
                        fitness_sum[g1] += -3.0 + 0.2 * (ply / max_plies)
                if g2 >= 0:
                    game_counts[g2] += 1
                    if out == -1:
                        wins[g2] += 1
                        fitness_sum[g2] += 3.0 + 0.3 * (1.0 - ply / max_plies)
                    elif out == 0:
                        draws[g2] += 1
                        fitness_sum[g2] += 0.4 * math.tanh(-md / 4.0)
                    else:
                        losses[g2] += 1
                        fitness_sum[g2] += -3.0 + 0.2 * (ply / max_plies)

        fitness = [
            (fitness_sum[i] / game_counts[i]) if game_counts[i] > 0 else 0.0
            for i in range(P)
        ]

        ranked_indices = sorted(range(P), key=lambda i: fitness[i], reverse=True)
        champ_idx = ranked_indices[0]
        elite_count = max(2, round(P * self.config.elite_fraction))

        gen_games = total_match_games

        if self.generation == 1 or self.generation % self.config.eval_interval == 0:
            bench_pairs = 32
            wr_r, dr_r = self._benchmark_genome(champ_idx, POLICY_RANDOM, bench_pairs)
            wr_h, dr_h = self._benchmark_genome(champ_idx, POLICY_HEURISTIC, bench_pairs)
            self.last_win_rand, self.last_draw_rand = wr_r, dr_r
            self.last_win_heur, self.last_draw_heur = wr_h, dr_h
            gen_games += bench_pairs * 4

        elo = estimate_elo(
            self.last_win_rand, self.last_draw_rand, self.last_win_heur, self.last_draw_heur
        )

        if (
            self.best_champion_weights is None
            or elo >= self.best_champion_elo
            or (self.generation == 1)
        ):
            self.best_champion_weights = self.pop.clone_genome(champ_idx)
            self.best_champion_elo = elo
            self.best_champion_gen = self.generation
            self.best_champion_fitness = fitness[champ_idx]
            self.best_champion_win_rand = self.last_win_rand
            self.best_champion_win_heur = self.last_win_heur

        if self.generation == 1 or self.generation % self.config.hof_interval == 0:
            self.hall_of_fame.append(self.pop.clone_genome(champ_idx))
            if len(self.hall_of_fame) > self.config.hof_size:
                self.hall_of_fame.pop(0)

        champ_wd = self.pop.clone_genome(champ_idx)
        showcase = play_showcase_game(
            self.env,
            lambda b: evaluate_weight_dict(champ_wd, self.env.extract_features(b)),
            lambda b: self.env.heuristic_eval(b),
            f"Champion #{self.pop.genome_ids[champ_idx]} (Gen {self.generation})",
            "Heuristic Baseline",
            max_plies=min(120, max_plies),
            seed=self.config.seed + self.generation,
        )

        sorted_f = [fitness[i] for i in ranked_indices]
        mean_f = sum(sorted_f) / P
        median_f = sorted_f[P // 2]
        variance = sum((v - mean_f) ** 2 for v in sorted_f) / P
        diversity = math.sqrt(variance)
        avg_sigma = float(self.pop.sigma.mean().item())

        cull_start = P - math.ceil(P * 0.45)
        pop_summary: list[dict] = []
        for rank, idx in enumerate(ranked_indices):
            if rank == 0:
                status = "champion"
            elif rank < elite_count:
                status = "elite"
            elif rank >= cull_start:
                status = "culled"
            else:
                status = "offspring"

            pop_summary.append(
                {
                    "id": self.pop.genome_ids[idx],
                    "rank": rank + 1,
                    "fitness": round(fitness[idx], 3),
                    "wins": wins[idx],
                    "draws": draws[idx],
                    "losses": losses[idx],
                    "age": int(self.pop.ages[idx].item()),
                    "sigma": round(float(self.pop.sigma[idx].item()), 4),
                    "parentIds": list(self.pop.parent_ids[idx]),
                    "status": status,
                }
            )

        self.total_games += gen_games
        elapsed = max(0.001, time.perf_counter() - t0)
        gps = gen_games / elapsed
        self.last_games_per_sec = gps

        snapshot = {
            "generation": self.generation,
            "timestamp": int(time.time() * 1000),
            "device": self.device_label,
            "elapsedSec": round(elapsed, 3),
            "gamesPlayed": gen_games,
            "gamesPerSec": round(gps, 1),
            "bestFitness": round(sorted_f[0], 3),
            "meanFitness": round(mean_f, 3),
            "medianFitness": round(median_f, 3),
            "minFitness": round(sorted_f[-1], 3),
            "maxFitness": round(sorted_f[0], 3),
            "championId": self.pop.genome_ids[champ_idx],
            "championElo": elo,
            "championAge": int(self.pop.ages[champ_idx].item()),
            "avgSigma": round(avg_sigma, 4),
            "winRateVsRandom": round(self.last_win_rand, 3),
            "drawRateVsRandom": round(self.last_draw_rand, 3),
            "winRateVsHeuristic": round(self.last_win_heur, 3),
            "drawRateVsHeuristic": round(self.last_draw_heur, 3),
            "hofSize": len(self.hall_of_fame),
            "diversityScore": round(diversity, 3),
            "population": pop_summary,
            "showcaseGame": showcase,
        }

        self.history.append(snapshot)
        self._reproduce(fitness, ranked_indices, elite_count, diversity)
        self.save_artifacts()
        return snapshot

    @torch.inference_mode()
    def _reproduce(
        self,
        fitness: list[float],
        ranked_indices: list[int],
        elite_count: int,
        diversity: float,
    ) -> None:
        P = self.config.pop_size
        dev = self.device

        new_W1 = torch.empty_like(self.pop.W1)
        new_b1 = torch.empty_like(self.pop.b1)
        new_W2 = torch.empty_like(self.pop.W2)
        new_b2 = torch.empty_like(self.pop.b2)
        new_W3 = torch.empty_like(self.pop.W3)
        new_b3 = torch.empty_like(self.pop.b3)
        new_sigma = torch.empty_like(self.pop.sigma)
        new_ages = torch.zeros_like(self.pop.ages)
        new_ids: list[int] = []
        new_parents: list[list[int]] = []

        for dst, src in enumerate(ranked_indices[:elite_count]):
            new_W1[dst] = self.pop.W1[src]
            new_b1[dst] = self.pop.b1[src]
            new_W2[dst] = self.pop.W2[src]
            new_b2[dst] = self.pop.b2[src]
            new_W3[dst] = self.pop.W3[src]
            new_b3[dst] = self.pop.b3[src]
            new_sigma[dst] = self.pop.sigma[src]
            new_ages[dst] = self.pop.ages[src] + 1
            new_ids.append(self.pop.genome_ids[src])
            new_parents.append(list(self.pop.parent_ids[src]))

        immigrants = 2 if (diversity < 0.12 and P >= 16) else 0
        child_end = P - immigrants
        tau = 0.18

        for dst in range(elite_count, child_end):
            p1 = self._tournament_select(fitness, self.config.tournament_k)
            sig = float(self.pop.sigma[p1].item()) * math.exp(tau * self.rng.uniform(-1.0, 1.0))
            sig = max(0.012, min(0.25, sig))

            if self.rng.random() < self.config.crossover_rate:
                p2 = self._tournament_select(fitness, self.config.tournament_k)
                new_W1[dst] = torch.where(torch.rand_like(self.pop.W1[p1]) < 0.5, self.pop.W1[p1], self.pop.W1[p2])
                new_b1[dst] = torch.where(torch.rand_like(self.pop.b1[p1]) < 0.5, self.pop.b1[p1], self.pop.b1[p2])
                new_W2[dst] = torch.where(torch.rand_like(self.pop.W2[p1]) < 0.5, self.pop.W2[p1], self.pop.W2[p2])
                new_b2[dst] = torch.where(torch.rand_like(self.pop.b2[p1]) < 0.5, self.pop.b2[p1], self.pop.b2[p2])
                new_W3[dst] = torch.where(torch.rand_like(self.pop.W3[p1]) < 0.5, self.pop.W3[p1], self.pop.W3[p2])
                new_b3[dst] = torch.where(torch.rand_like(self.pop.b3[p1]) < 0.5, self.pop.b3[p1], self.pop.b3[p2])
                new_parents.append([self.pop.genome_ids[p1], self.pop.genome_ids[p2]])
            else:
                new_W1[dst] = self.pop.W1[p1]
                new_b1[dst] = self.pop.b1[p1]
                new_W2[dst] = self.pop.W2[p1]
                new_b2[dst] = self.pop.b2[p1]
                new_W3[dst] = self.pop.W3[p1]
                new_b3[dst] = self.pop.b3[p1]
                new_parents.append([self.pop.genome_ids[p1]])

            new_sigma[dst] = sig
            new_ids.append(self.pop.next_id)
            self.pop.next_id += 1

        if child_end > elite_count:
            # Vectorized sparse + dense Gaussian mutation across all children in one GPU pass
            s_vec = new_sigma[elite_count:child_end]
            for W, b in ((new_W1, new_b1), (new_W2, new_b2), (new_W3, new_b3)):
                w_slice = W[elite_count:child_end]
                sparse = (torch.rand_like(w_slice) < 0.25).float()
                scale = (sparse * 1.5 + (1.0 - sparse) * 0.35) * s_vec.view(-1, 1, 1)
                w_slice.add_(torch.randn_like(w_slice) * scale)

                b_slice = b[elite_count:child_end]
                b_slice.add_(torch.randn_like(b_slice) * (0.5 * s_vec.view(-1, 1)))

        if immigrants > 0:
            h1, h2 = self.config.hidden_sizes
            s1 = math.sqrt(2.0 / (136 + h1))
            s2 = math.sqrt(2.0 / (h1 + h2))
            s3 = math.sqrt(2.0 / (h2 + 1))
            for dst in range(child_end, P):
                new_W1[dst] = torch.randn((136, h1), device=dev) * s1
                new_b1[dst] = 0.0
                new_W2[dst] = torch.randn((h1, h2), device=dev) * s2
                new_b2[dst] = 0.0
                new_W3[dst] = torch.randn((h2, 1), device=dev) * s3
                new_b3[dst] = 0.0
                new_sigma[dst] = self.config.init_sigma
                new_ids.append(self.pop.next_id)
                new_parents.append([])
                self.pop.next_id += 1

        self.pop.W1 = new_W1
        self.pop.b1 = new_b1
        self.pop.W2 = new_W2
        self.pop.b2 = new_b2
        self.pop.W3 = new_W3
        self.pop.b3 = new_b3
        self.pop.sigma = new_sigma
        self.pop.ages = new_ages
        self.pop.genome_ids = new_ids
        self.pop.parent_ids = new_parents

    def get_champion_json(self) -> dict:
        if self.best_champion_weights is None:
            return self.pop.export_genome_dict(0, name="Untrained MLP", trained_on=self.device_label)
        return export_weights_dict(
            self.best_champion_weights,
            architecture=self.pop.architecture,
            name=f"Evolved Champion (Gen {self.best_champion_gen})",
            generation=self.best_champion_gen,
            elo=self.best_champion_elo,
            fitness=self.best_champion_fitness,
            win_rate_random=self.best_champion_win_rand,
            win_rate_heuristic=self.best_champion_win_heur,
            trained_on=self.device_label,
        )

    def _compact_history(self) -> list[dict]:
        """Keep showcaseGame frames only for milestone gens and the latest 12 gens."""
        n = len(self.history)
        keep_from = max(0, n - 12)
        compact = []
        for i, snap in enumerate(self.history):
            gen = snap["generation"]
            keep_showcase = i >= keep_from or gen == 1 or gen % 10 == 0
            if keep_showcase or "showcaseGame" not in snap:
                compact.append(snap)
            else:
                copy = dict(snap)
                copy["showcaseGame"] = None
                compact.append(copy)
        return compact

    def save_artifacts(self, save_checkpoint: bool = True) -> None:
        self.export_dir.mkdir(parents=True, exist_ok=True)
        champ_path = self.export_dir / "champion.json"
        with open(champ_path, "w", encoding="utf-8") as f:
            json.dump(self.get_champion_json(), f)

        hist_path = self.export_dir / "training_history.json"
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(self._compact_history(), f)

        if save_checkpoint:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt = {
                "config": asdict(self.config),
                "generation": self.generation,
                "total_games": self.total_games,
                "pop": self.pop.state_dict(),
                "hall_of_fame": [
                    {k: v.cpu() for k, v in wd.items()} for wd in self.hall_of_fame
                ],
                "best_champion_weights": (
                    {k: v.cpu() for k, v in self.best_champion_weights.items()}
                    if self.best_champion_weights is not None
                    else None
                ),
                "best_champion_elo": self.best_champion_elo,
                "best_champion_gen": self.best_champion_gen,
                "best_champion_fitness": self.best_champion_fitness,
                "best_champion_win_rand": self.best_champion_win_rand,
                "best_champion_win_heur": self.best_champion_win_heur,
                "last_win_rand": self.last_win_rand,
                "last_draw_rand": self.last_draw_rand,
                "last_win_heur": self.last_win_heur,
                "last_draw_heur": self.last_draw_heur,
                "history": self._compact_history(),
            }
            torch.save(ckpt, self.checkpoint_dir / "checkpoint.pt")

    def load_checkpoint(self, path: Optional[str | Path] = None) -> bool:
        ckpt_path = Path(path) if path else (self.checkpoint_dir / "checkpoint.pt")
        if not ckpt_path.exists():
            return False
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.generation = int(ckpt["generation"])
        self.total_games = int(ckpt["total_games"])
        self.pop.load_state_dict(ckpt["pop"])
        self.hall_of_fame = [
            {k: v.to(self.device) for k, v in wd.items()} for wd in ckpt.get("hall_of_fame", [])
        ]
        bcw = ckpt.get("best_champion_weights")
        self.best_champion_weights = (
            {k: v.to(self.device) for k, v in bcw.items()} if bcw is not None else None
        )
        self.best_champion_elo = float(ckpt.get("best_champion_elo", 1000.0))
        self.best_champion_gen = int(ckpt.get("best_champion_gen", 0))
        self.best_champion_fitness = float(ckpt.get("best_champion_fitness", 0.0))
        self.best_champion_win_rand = float(ckpt.get("best_champion_win_rand", 0.5))
        self.best_champion_win_heur = float(ckpt.get("best_champion_win_heur", 0.0))
        self.last_win_rand = float(ckpt.get("last_win_rand", 0.5))
        self.last_draw_rand = float(ckpt.get("last_draw_rand", 0.0))
        self.last_win_heur = float(ckpt.get("last_win_heur", 0.0))
        self.last_draw_heur = float(ckpt.get("last_draw_heur", 0.0))
        self.history = list(ckpt.get("history", []))
        return True
