"""GPU-batched MLP population for Survival-of-the-Fittest neuroevolution.

Stores all P genomes as stacked tensors on device and evaluates heterogeneous
candidate boards across multiple genomes using bucket-padded torch.bmm calls
(cuBLAS batched GEMM on NVIDIA CUDA).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch

from .env import NUM_FEATURES


def _round5(x: float) -> float:
    return round(float(x), 5)


class PopulationNet:
    """Stacked 3-layer tanh MLP population [136, h1, h2, 1] on GPU/MPS/CPU."""

    def __init__(
        self,
        pop_size: int,
        hidden_sizes: tuple[int, int] = (64, 32),
        init_sigma: float = 0.08,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.pop_size = int(pop_size)
        self.h1, self.h2 = int(hidden_sizes[0]), int(hidden_sizes[1])
        self.architecture = [NUM_FEATURES, self.h1, self.h2, 1]
        self.device = device or torch.device("cpu")
        self.init_sigma = float(init_sigma)

        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        s1 = math.sqrt(2.0 / (NUM_FEATURES + self.h1))
        s2 = math.sqrt(2.0 / (self.h1 + self.h2))
        s3 = math.sqrt(2.0 / (self.h2 + 1))

        self.W1 = torch.randn((self.pop_size, NUM_FEATURES, self.h1), device=self.device, generator=gen) * s1
        self.b1 = torch.zeros((self.pop_size, self.h1), device=self.device)
        self.W2 = torch.randn((self.pop_size, self.h1, self.h2), device=self.device, generator=gen) * s2
        self.b2 = torch.zeros((self.pop_size, self.h2), device=self.device)
        self.W3 = torch.randn((self.pop_size, self.h2, 1), device=self.device, generator=gen) * s3
        self.b3 = torch.zeros((self.pop_size, 1), device=self.device)

        self.sigma = torch.full((self.pop_size,), self.init_sigma, dtype=torch.float32, device=self.device)
        self.ages = torch.zeros((self.pop_size,), dtype=torch.long, device=self.device)
        self.genome_ids = list(range(1, self.pop_size + 1))
        self.parent_ids: list[list[int]] = [[] for _ in range(self.pop_size)]
        self.next_id = self.pop_size + 1

    @torch.inference_mode()
    def evaluate_single(self, idx: int, features: torch.Tensor) -> torch.Tensor:
        """Evaluate a batch of [N, 136] features using a single genome `idx`."""
        if features.shape[0] == 0:
            return torch.empty(0, dtype=torch.float32, device=self.device)
        x = torch.tanh(features @ self.W1[idx] + self.b1[idx])
        x = torch.tanh(x @ self.W2[idx] + self.b2[idx])
        x = torch.tanh(x @ self.W3[idx] + self.b3[idx])
        return x.squeeze(1)

    @torch.inference_mode()
    def evaluate_candidates(
        self,
        cand_features: torch.Tensor,
        cand_genome_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate M candidate boards where candidate i belongs to genome cand_genome_idx[i].

        Uses grouped bucket-padding and 3 torch.bmm calls for fast GPU throughput.
        Returns float32 tensor [M] in [-1, 1].
        """
        M = cand_features.shape[0]
        if M == 0:
            return torch.empty(0, dtype=torch.float32, device=self.device)

        # Fast path when all candidates share one genome
        first_g = cand_genome_idx[0]
        if bool((cand_genome_idx == first_g).all().item()):
            return self.evaluate_single(int(first_g.item()), cand_features)

        # Sort by genome ID so each active genome occupies a contiguous slice
        order = torch.argsort(cand_genome_idx)
        g_sorted = cand_genome_idx[order]
        f_sorted = cand_features[order]

        unique_g, counts = torch.unique_consecutive(g_sorted, return_counts=True)
        G = unique_g.shape[0]
        max_k = int(counts.max().item())

        # Compute within-group slot indices [0..count_g-1] without Python loops
        group_starts = torch.zeros_like(counts)
        if G > 1:
            group_starts[1:] = torch.cumsum(counts[:-1], dim=0)
        group_pos = torch.repeat_interleave(group_starts, counts)
        slot_idx = torch.arange(M, device=self.device) - group_pos
        bucket_idx = torch.repeat_interleave(torch.arange(G, device=self.device), counts)

        padded = torch.zeros((G, max_k, NUM_FEATURES), dtype=cand_features.dtype, device=self.device)
        padded[bucket_idx, slot_idx] = f_sorted

        W1 = self.W1.index_select(0, unique_g)
        b1 = self.b1.index_select(0, unique_g).unsqueeze(1)
        W2 = self.W2.index_select(0, unique_g)
        b2 = self.b2.index_select(0, unique_g).unsqueeze(1)
        W3 = self.W3.index_select(0, unique_g)
        b3 = self.b3.index_select(0, unique_g).unsqueeze(1)

        h = torch.tanh(torch.bmm(padded, W1) + b1)
        h = torch.tanh(torch.bmm(h, W2) + b2)
        y = torch.tanh(torch.bmm(h, W3) + b3).squeeze(-1)  # [G, max_k]

        out_sorted = y[bucket_idx, slot_idx]
        out = torch.empty_like(out_sorted)
        out[order] = out_sorted
        return out

    @torch.inference_mode()
    def clone_genome(self, idx: int) -> dict[str, torch.Tensor]:
        """Snapshot a single genome's weights as a detached dict (for Hall of Fame)."""
        return {
            "W1": self.W1[idx].clone(),
            "b1": self.b1[idx].clone(),
            "W2": self.W2[idx].clone(),
            "b2": self.b2[idx].clone(),
            "W3": self.W3[idx].clone(),
            "b3": self.b3[idx].clone(),
        }

    @torch.inference_mode()
    def evaluate_external_weights(
        self,
        weight_dicts: list[dict[str, torch.Tensor]],
        cand_features: torch.Tensor,
        cand_slot_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate candidates against a list of external snapshots (e.g., Hall of Fame)."""
        M = cand_features.shape[0]
        if M == 0:
            return torch.empty(0, dtype=torch.float32, device=self.device)
        if len(weight_dicts) == 1:
            wd = weight_dicts[0]
            h = torch.tanh(cand_features @ wd["W1"] + wd["b1"])
            h = torch.tanh(h @ wd["W2"] + wd["b2"])
            return torch.tanh(h @ wd["W3"] + wd["b3"]).squeeze(1)

        order = torch.argsort(cand_slot_idx)
        g_sorted = cand_slot_idx[order]
        f_sorted = cand_features[order]
        unique_g, counts = torch.unique_consecutive(g_sorted, return_counts=True)
        G = unique_g.shape[0]
        max_k = int(counts.max().item())

        group_starts = torch.zeros_like(counts)
        if G > 1:
            group_starts[1:] = torch.cumsum(counts[:-1], dim=0)
        slot_in_group = torch.arange(M, device=self.device) - torch.repeat_interleave(group_starts, counts)
        bucket_idx = torch.repeat_interleave(torch.arange(G, device=self.device), counts)

        padded = torch.zeros((G, max_k, NUM_FEATURES), dtype=cand_features.dtype, device=self.device)
        padded[bucket_idx, slot_in_group] = f_sorted

        sel_idx = unique_g.tolist()
        W1 = torch.stack([weight_dicts[i]["W1"] for i in sel_idx], dim=0)
        b1 = torch.stack([weight_dicts[i]["b1"] for i in sel_idx], dim=0).unsqueeze(1)
        W2 = torch.stack([weight_dicts[i]["W2"] for i in sel_idx], dim=0)
        b2 = torch.stack([weight_dicts[i]["b2"] for i in sel_idx], dim=0).unsqueeze(1)
        W3 = torch.stack([weight_dicts[i]["W3"] for i in sel_idx], dim=0)
        b3 = torch.stack([weight_dicts[i]["b3"] for i in sel_idx], dim=0).unsqueeze(1)

        h = torch.tanh(torch.bmm(padded, W1) + b1)
        h = torch.tanh(torch.bmm(h, W2) + b2)
        y = torch.tanh(torch.bmm(h, W3) + b3).squeeze(-1)

        out = torch.empty(M, dtype=torch.float32, device=self.device)
        out[order] = y[bucket_idx, slot_in_group]
        return out

    @torch.inference_mode()
    def export_genome_dict(
        self,
        idx: int,
        *,
        name: str = "Evolved MLP",
        generation: int = 0,
        elo: Optional[float] = None,
        fitness: Optional[float] = None,
        win_rate_random: Optional[float] = None,
        win_rate_heuristic: Optional[float] = None,
        trained_on: Optional[str] = None,
    ) -> dict:
        """Export genome `idx` in exact checkers-evo-mlp-v1 schema."""
        return export_weights_dict(
            self.clone_genome(idx),
            architecture=self.architecture,
            name=name,
            generation=generation,
            elo=elo,
            fitness=fitness,
            win_rate_random=win_rate_random,
            win_rate_heuristic=win_rate_heuristic,
            trained_on=trained_on,
        )

    def state_dict(self) -> dict:
        return {
            "pop_size": self.pop_size,
            "hidden_sizes": (self.h1, self.h2),
            "init_sigma": self.init_sigma,
            "W1": self.W1.cpu(),
            "b1": self.b1.cpu(),
            "W2": self.W2.cpu(),
            "b2": self.b2.cpu(),
            "W3": self.W3.cpu(),
            "b3": self.b3.cpu(),
            "sigma": self.sigma.cpu(),
            "ages": self.ages.cpu(),
            "genome_ids": self.genome_ids,
            "parent_ids": self.parent_ids,
            "next_id": self.next_id,
        }

    def load_state_dict(self, data: dict) -> None:
        self.pop_size = int(data["pop_size"])
        self.h1, self.h2 = int(data["hidden_sizes"][0]), int(data["hidden_sizes"][1])
        self.architecture = [NUM_FEATURES, self.h1, self.h2, 1]
        self.init_sigma = float(data["init_sigma"])
        self.W1 = data["W1"].to(self.device)
        self.b1 = data["b1"].to(self.device)
        self.W2 = data["W2"].to(self.device)
        self.b2 = data["b2"].to(self.device)
        self.W3 = data["W3"].to(self.device)
        self.b3 = data["b3"].to(self.device)
        self.sigma = data["sigma"].to(self.device)
        self.ages = data["ages"].to(self.device)
        self.genome_ids = list(data["genome_ids"])
        self.parent_ids = [list(p) for p in data["parent_ids"]]
        self.next_id = int(data["next_id"])


def export_weights_dict(
    wd: dict[str, torch.Tensor],
    *,
    architecture: list[int],
    name: str = "Evolved MLP",
    generation: int = 0,
    elo: Optional[float] = None,
    fitness: Optional[float] = None,
    win_rate_random: Optional[float] = None,
    win_rate_heuristic: Optional[float] = None,
    trained_on: Optional[str] = None,
) -> dict:
    layers = []
    for k in (1, 2, 3):
        W = wd[f"W{k}"].detach().cpu().tolist()
        b = wd[f"b{k}"].detach().cpu().tolist()
        layers.append(
            {
                "weights": [[_round5(v) for v in row] for row in W],
                "bias": [_round5(v) for v in b],
            }
        )

    out: dict = {
        "format": "checkers-evo-mlp-v1",
        "architecture": architecture,
        "activation": "tanh",
        "name": name,
        "generation": generation,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "layers": layers,
    }
    if elo is not None:
        out["elo"] = round(float(elo), 1)
    if fitness is not None:
        out["fitness"] = round(float(fitness), 3)
    if win_rate_random is not None:
        out["winRateRandom"] = round(float(win_rate_random), 3)
    if win_rate_heuristic is not None:
        out["winRateHeuristic"] = round(float(win_rate_heuristic), 3)
    if trained_on is not None:
        out["trainedOn"] = trained_on
    return out


def load_genome_json(path: str | Path, device: torch.device) -> tuple[dict[str, torch.Tensor], dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != "checkers-evo-mlp-v1":
        raise ValueError(f"Unsupported format: {data.get('format')}")
    wd: dict[str, torch.Tensor] = {}
    for i, layer in enumerate(data["layers"], start=1):
        wd[f"W{i}"] = torch.tensor(layer["weights"], dtype=torch.float32, device=device)
        wd[f"b{i}"] = torch.tensor(layer["bias"], dtype=torch.float32, device=device)
    return wd, data


def evaluate_weight_dict(
    wd: dict[str, torch.Tensor], features: torch.Tensor
) -> torch.Tensor:
    if features.shape[0] == 0:
        return torch.empty(0, dtype=torch.float32, device=features.device)
    h = torch.tanh(features @ wd["W1"] + wd["b1"])
    h = torch.tanh(h @ wd["W2"] + wd["b2"])
    return torch.tanh(h @ wd["W3"] + wd["b3"]).squeeze(1)
