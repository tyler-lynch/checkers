"""CLI entrypoint for Survival-of-the-Fittest Checkers AI training."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from trainer.evolution import EvolutionConfig, EvolutionTrainer
    from trainer.server import TrainingController, create_server
else:
    from .evolution import EvolutionConfig, EvolutionTrainer
    from .server import TrainingController, create_server


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Checkers AI with GPU-parallelized neuroevolution.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--pop-size", type=int, default=64)
    p.add_argument("--generations", type=int, default=100)
    p.add_argument("--batch-games", type=int, default=512)
    p.add_argument("--games-per-genome", type=int, default=12)
    p.add_argument("--hidden", type=int, nargs=2, default=[64, 32], metavar=("H1", "H2"))
    p.add_argument("--max-plies", type=int, default=160)
    p.add_argument("--opening-plies", type=int, default=2)
    p.add_argument("--eval-interval", type=int, default=2)
    p.add_argument("--export-dir", default="public/models")
    p.add_argument("--checkpoint-dir", default="trainer/runs/latest")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--paused", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = EvolutionConfig(
        device=args.device,
        pop_size=args.pop_size,
        hidden_sizes=(args.hidden[0], args.hidden[1]),
        batch_games=args.batch_games,
        games_per_genome=args.games_per_genome,
        max_plies=args.max_plies,
        opening_plies=args.opening_plies,
        eval_interval=args.eval_interval,
        target_generations=args.generations,
        export_dir=args.export_dir,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )

    trainer = EvolutionTrainer(cfg)
    if args.resume and trainer.load_checkpoint():
        print(f"Resumed checkpoint at gen {trainer.generation} ({trainer.total_games} total games).")

    print(f"Device: {trainer.device_label}")
    print(f"Pop={cfg.pop_size} Hidden={cfg.hidden_sizes} BatchGames={cfg.batch_games} TargetGens={cfg.target_generations}")

    if args.serve:
        controller = TrainingController(trainer, auto_start=not args.paused)
        server = create_server(controller, port=args.port, host=args.host)
        controller.start_background()
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        print(f"Visualizer API: http://{args.host}:{args.port}")

        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda _s, _f: stop.set())
        signal.signal(signal.SIGTERM, lambda _s, _f: stop.set())

        try:
            while not stop.is_set():
                stop.wait(0.25)
        finally:
            controller.stop_background()
            server.shutdown()
            trainer.save_artifacts()
        return 0

    try:
        while trainer.generation < cfg.target_generations:
            snap = trainer.step_generation()
            print(
                f"Gen {snap['generation']:>4}/{cfg.target_generations} | "
                f"Elo {snap['championElo']:>6.1f} | "
                f"Fit {snap['bestFitness']:+.3f} (mean {snap['meanFitness']:+.3f}) | "
                f"vsRand {snap['winRateVsRandom']*100:5.1f}% | "
                f"vsHeur {snap['winRateVsHeuristic']*100:5.1f}% | "
                f"{snap['gamesPerSec']:6.1f} g/s"
            )
    except KeyboardInterrupt:
        trainer.save_artifacts()
        return 0

    print(f"Saved champion and history to {cfg.export_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
