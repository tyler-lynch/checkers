# Checkers

Playable American Checkers in the browser with a survival-of-the-fittest neural net AI and a live training visualizer. The trainer runs on PyTorch and parallelizes game simulation across NVIDIA CUDA GPUs (also works on Apple MPS and CPU).

Play online: https://tyler-lynch.github.io/checkers/

![Checkers gameplay and live training visualizer](docs/demo.gif)

## Run the web app

```bash
npm install
npm run dev
```

Open `http://localhost:5173`. A starter model in `public/models/` loads automatically so you can play immediately or inspect its run under **Train & Visualize**.

## Train on an NVIDIA GPU

Set up a Python venv and install PyTorch with CUDA support:

```bash
python -m venv trainer/.venv
# Linux / macOS: source trainer/.venv/bin/activate
# Windows:       trainer\.venv\Scripts\activate
pip install torch numpy --index-url https://download.pytorch.org/whl/cu124
```

Start training with the live browser visualizer enabled:

```bash
python -m trainer.train --device cuda --pop-size 128 --batch-games 1024 --generations 500 --serve
```

In the browser, go to **Train & Visualize -> CUDA Trainer (Live)** to watch fitness, Elo, win rates, population survival, and champion games update live. Add `--resume` to continue from `trainer/runs/latest/checkpoint.pt`.

On macOS or CPU, install `trainer/requirements.txt` and pass `--device auto`.

## Tests & docs

- `npm test` / `npm run build` — frontend tests and production build
- `trainer/.venv/bin/python -m unittest discover -s trainer -v` — Python trainer tests
- `trainer/.venv/bin/python trainer/check_parity.py` — checks TS/Python feature and MLP parity
- [docs/architecture.md](docs/architecture.md) — shared board format, features, model JSON, and API
- [docs/training-algorithms.md](docs/training-algorithms.md) — other training algorithms to consider
