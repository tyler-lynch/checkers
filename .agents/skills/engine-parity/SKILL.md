---
name: engine-parity
description: >-
  Use this skill when modifying Checkers rules, board indexing, the 136-feature
  vector, heuristic evaluation, or the checkers-evo-mlp-v1 model format so that
  TypeScript (src/engine/) and Python (trainer/) stay strictly identical.
---

# Maintain Engine & Model Parity

TypeScript (`src/engine/`) and Python (`trainer/`) must agree on every board encoding, legal move rule, feature value, heuristic score, and exported weight tensor.

## Files to Update Together

- Rules & coordinates: `src/engine/checkers.ts` <-> `trainer/env.py`
- Features & heuristic eval: `src/engine/neuralNet.ts` <-> `trainer/env.py`
- Model JSON format: `src/engine/types.ts` + `src/engine/neuralNet.ts` <-> `trainer/model.py`
- Telemetry schema: `src/engine/types.ts` <-> `trainer/evolution.py` + `src/engine/evolution.worker.ts`

Reference spec: [docs/architecture.md](../../../docs/architecture.md).

## Verification Steps

Run all three after any change to the files above:

1. `npm test`
2. `trainer/.venv/bin/python -m unittest discover -s trainer -v`
3. `trainer/.venv/bin/python trainer/check_parity.py`

All tests must pass and parity must stay below `1e-5` max absolute error across features, heuristic eval, and MLP output.
