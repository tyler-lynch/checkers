# AGENTS.md

Playable American Checkers web app (Vite + React + TypeScript) paired with a PyTorch survival-of-the-fittest neuroevolution trainer (`trainer/`) supporting CUDA, MPS, and CPU.

## Repo Layout

- `src/engine/` — TypeScript rules engine, 136-feature extractor, MLP inference, negamax alpha-beta AI, browser Web Worker trainer, and Vitest tests.
- `src/components/` — React UI for playing (`PlayView`), board/pieces (`CheckersBoard`, `CheckerPiece`, `EvalBar`), and visualizing training (`TrainView`, `TrainingCharts`, `PopulationGrid`, `ShowcasePlayer`).
- `trainer/` — Vectorized PyTorch environment (`env.py`), GPU-batched population MLP (`model.py`), evolution loop (`evolution.py`), HTTP/SSE server (`server.py`), CLI (`train.py`), tests (`test_trainer.py`), and cross-language parity script (`check_parity.py`).
- `public/models/` — Committed starter `champion.json` and `training_history.json` loaded by the browser on startup.
- `docs/` — Shared architecture spec (`architecture.md`) and algorithm comparison (`training-algorithms.md`).
- `.agents/skills/` — Task runbooks for CUDA training and TS/Python parity changes.

## Commands

- Frontend dev: `npm run dev`
- Frontend tests: `npm test`
- Typecheck + production build: `npm run build`
- Python tests: `trainer/.venv/bin/python -m unittest discover -s trainer -v`
- TS <-> Python parity check: `trainer/.venv/bin/python trainer/check_parity.py`
- Train (auto device): `trainer/.venv/bin/python -m trainer.train --device auto --serve`
- Lint Python (if ruff installed): `ruff check trainer`

## Invariants

- **32-square indexing:** Only dark squares `(row + col) % 2 === 1` are stored (`0..31`, top-to-bottom left-to-right). `a1=(7,0)` is dark (`sq=28`), `b8=(0,1)` is `sq=0`, `h1=(7,7)` is light. `rotate180(sq) === 31 - sq`.
- **Canonical orientation:** Side-to-move pieces are `+1` (man) / `+2` (king) moving up toward `0..3`. Flip after a move via `-board[31 - i]`.
- **American Checkers rules:** Forced captures, mandatory multi-jumps, `-3` sentinel on jumped squares during a turn (prevents re-jumping/landing), crowning during a jump immediately ends the turn, 80-ply no-progress draw.
- **TS/Python parity:** Any change to board encoding, the 136-feature vector, `heuristic_eval`, or the `checkers-evo-mlp-v1` JSON schema must be applied in both `src/engine/` and `trainer/` and verified with `trainer/check_parity.py`.
- **Eval sign:** `evaluateCanonical()` scores for the side to move. In 1-ply selection, maximize `-eval(nextCanonical)`. UI `EvalBar` always displays Black's perspective (`+1` Black, `-1` White).
- **Git artifacts:** Keep `public/models/champion.json` and `public/models/training_history.json` trackable; keep `trainer/.venv/`, `trainer/runs/`, and `*.pt` ignored.

## Code Style

- Write self-documenting code. Do not add narrating comments (`// loop over moves`, `# Stats`), ASCII section banners, or docstrings that just restate a function name.
- Comment only non-obvious invariants, edge cases, sign conventions, or backend quirks.
- Keep zero unused imports/locals/parameters (`tsconfig.json` enforces `noUnusedLocals` and `noUnusedParameters`; `trainer/pyproject.toml` configures `ruff`).
- Do not introduce dead wrappers, placeholder exports, or speculative fallbacks.
