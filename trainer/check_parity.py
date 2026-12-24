"""Verify numerical parity between Python (trainer/) and TypeScript (src/engine/)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trainer.env import VectorizedCheckersEnv
from trainer.model import PopulationNet, evaluate_weight_dict, load_genome_json


def _rc(r: int, c: int) -> int:
    return r * 4 + (c >> 1)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    env = VectorizedCheckersEnv(torch.device("cpu"))

    boards: list[list[int]] = []
    # 1. Initial board
    boards.append([-1] * 12 + [0] * 8 + [1] * 12)
    # 2. Midgame with kings and center control
    b2 = [0] * 32
    b2[_rc(0, 1)] = -1
    b2[_rc(1, 2)] = -2
    b2[_rc(3, 2)] = 1
    b2[_rc(4, 3)] = 2
    b2[_rc(5, 4)] = -1
    b2[_rc(7, 2)] = 1
    boards.append(b2)
    # 3. Asymmetric endgame
    b3 = [0] * 32
    b3[_rc(2, 5)] = 2
    b3[_rc(4, 1)] = 2
    b3[_rc(6, 3)] = 1
    b3[_rc(1, 6)] = -2
    boards.append(b3)

    net = PopulationNet(pop_size=1, hidden_sizes=(32, 16), device=torch.device("cpu"), seed=123)
    model_dict = net.export_genome_dict(0, name="parity-fixture")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        model_path = tmp_path / "model.json"
        model_path.write_text(json.dumps(model_dict), encoding="utf-8")
        # Reload rounded JSON weights so Python uses exact same 5-decimal values as TS
        wd, _ = load_genome_json(model_path, torch.device("cpu"))

        t_boards = torch.tensor(boards, dtype=torch.int8)
        feats = env.extract_features(t_boards)
        heur = env.heuristic_eval(t_boards)
        mlp = evaluate_weight_dict(wd, feats)

        fixture = {
            "boards": boards,
            "model": model_dict,
            "features": feats.tolist(),
            "heuristic": heur.tolist(),
            "mlp": mlp.tolist(),
        }
        fixture_path = tmp_path / "parity.json"
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

        result = subprocess.run(
            ["npx", "vitest", "run", "src/engine/__tests__/parity.test.ts"],
            cwd=repo_root,
            env={**dict(__import__("os").environ), "CHECKERS_PARITY_FIXTURE": str(fixture_path)},
            capture_output=True,
            text=True,
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
