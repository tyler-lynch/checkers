---
name: train-cuda
description: >-
  Use this skill when installing PyTorch for CUDA/MPS, running or resuming
  neuroevolution training in trainer/, tuning GPU batch sizes, connecting the
  browser visualizer to the live trainer server, or exporting champion models.
---

# Train Checkers AI (CUDA / MPS / CPU)

## 1. Environment Setup

Create `trainer/.venv` and install PyTorch matching the machine:

- **NVIDIA GPU (Linux / Windows PowerShell):**
  Install the CUDA wheel from pytorch.org, then `numpy`:
  `uv venv trainer/.venv --python 3.12`
  `uv pip install --python trainer/.venv/bin/python torch numpy --index-url https://download.pytorch.org/whl/cu124`
  (On Windows, use `trainer\.venv\Scripts\python.exe`.)
- **macOS (MPS / CPU) or CPU-only:**
  `uv venv trainer/.venv --python 3.12`
  `uv pip install --python trainer/.venv/bin/python -r trainer/requirements.txt`

Verify device detection:
`trainer/.venv/bin/python -c "import torch; print('cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"`

## 2. Launch Training with Live Browser Streaming

- **NVIDIA GPU:**
  `trainer/.venv/bin/python -m trainer.train --device cuda --pop-size 128 --batch-games 1024 --games-per-genome 12 --generations 500 --serve`
- **Resume an interrupted run:**
  Add `--resume` (reads `trainer/runs/latest/checkpoint.pt`).
- **Start paused until browser clicks Start:**
  Add `--paused`.
- **Larger network on strong GPUs:**
  Add `--hidden 128 64` (frontend loads layer dimensions dynamically from JSON).

## 3. Tuning GPU Throughput

- Increase `--batch-games` (e.g., `1024`–`4096` on 8–24 GB VRAM) to saturate cuBLAS `torch.bmm` calls.
- Keep `--pop-size` modest (`64`–`192`) so co-evolution selects quickly without spending too many games per generation.
- Keep `--eval-interval 2` or `5` for fast runs; benchmarking runs 128 paired GPU games per eval step.

## 4. Verify & Export

1. Check `/api/status` returns `cudaAvailable: true` (on NVIDIA) and rising `generation` / `gamesPerSec`.
2. In the browser, open **Train & Visualize -> CUDA Trainer (Live)** and click **Play This Champion** when satisfied.
3. Confirm `public/models/champion.json` and `public/models/training_history.json` updated cleanly.
