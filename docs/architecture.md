# Architecture

Shared contract between the browser app (`src/engine/`) and the PyTorch trainer (`trainer/`).

## 32-Square Board

Only dark squares `(row + col) % 2 == 1` are stored, indexed `0..31` top-to-bottom, left-to-right (`row` 0 is rank 8, `col` 0 is file `a`):

- `sq = row * 4 + (col >> 1)`
- `row = sq >> 2`, `col = (sq % 4) * 2 + (row % 2 == 0 ? 1 : 0)`
- `b8=(0,1)` -> `0`, `h8=(0,7)` -> `3`, `a1=(7,0)` -> `28`, `g1=(7,6)` -> `31` (`h1` is light)
- 180-degree rotation: `rotate180(sq) = 31 - sq`

Real board values: `0` empty, `+1` Black man (starts `20..31`), `+2` Black king, `-1` White man (starts `0..11`), `-2` White king. Black moves first.

Canonical side-to-move board:
- Black's turn: `canonical[i] = real[i]`
- White's turn: `canonical[i] = -real[31 - i]`
- After moving: `next_canonical[i] = -after[31 - i]`

## Rules

- Men move/jump diagonally forward (`up-left`, `up-right` in canonical view); kings use all 4 diagonals.
- Forced captures and mandatory multi-jumps.
- During a multi-jump, captured pieces are marked `-3` until the turn ends so they cannot be jumped again or landed on.
- Reaching squares `0..3` as a man promotes to king and immediately ends the turn.
- 80 consecutive plies (40 moves) without a capture or man move is a draw (interactive UI also checks threefold repetition).

## 136-Feature Vector

Computed from `canonical[0..31]`:
- `0..31`: my men (`== 1`)
- `32..63`: my kings (`== 2`)
- `64..95`: opp men (`== -1`)
- `96..127`: opp kings (`== -2`)
- `128..131`: `myMen/12`, `myKings/12`, `oppMen/12`, `oppKings/12`
- `132`: `((myMen + 1.5*myKings) - (oppMen + 1.5*oppKings)) / 12`
- `133`: `count(canonical[28..31] > 0) / 4`
- `134`: `count(canonical[0..3] < 0) / 4`
- `135`: total pieces `/ 24`

## Model Format (`checkers-evo-mlp-v1`)

MLP with `tanh` activations on every layer (default `[136, 64, 32, 1]`). Weights are `[in_dim, out_dim]` (`x @ W + b`), rounded to 5 decimals in JSON. Output is in `[-1, 1]` for the side to move. At 1-ply, pick the move maximizing `-eval(next_canonical)`.

The browser reads layer dimensions dynamically, so larger models trained on GPU (e.g. `--hidden 128 64`) load without frontend changes.

## Trainer Parallelization & API

`trainer/env.py` simulates `B` games simultaneously as `int8[B, 32]` tensors on CUDA/MPS/CPU. `trainer/model.py` buckets candidate moves by genome ID and runs three `torch.bmm` calls (cuBLAS batched GEMM on CUDA with TF32 enabled).

When started with `--serve`, `trainer/server.py` exposes (default `http://127.0.0.1:8765`, CORS enabled):
- `GET /api/status` — device, running/paused state, generation, throughput, config
- `GET /api/history` — generation snapshots
- `GET /api/champion` — best `checkers-evo-mlp-v1` JSON
- `GET /api/stream` — SSE stream of `status` and `snapshot` events
- `POST /api/control` — `{ action: "start" | "pause" | "resume" | "stop" | "reset", config?: {...} }`
