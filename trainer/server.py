"""Zero-dependency HTTP + SSE server for streaming live CUDA training to the browser."""

from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .evolution import EvolutionConfig, EvolutionTrainer


class TrainingController:
    """Coordinates background evolution loop and SSE subscribers."""

    def __init__(self, trainer: EvolutionTrainer, auto_start: bool = True) -> None:
        self.trainer = trainer
        self._lock = threading.Lock()
        self._running = auto_start
        self._paused = False
        self._stop_event = threading.Event()
        self._subscribers: list[queue.Queue[str]] = []
        self._worker: threading.Thread | None = None

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "paused": self._paused,
                "generation": self.trainer.generation,
                "targetGenerations": self.trainer.config.target_generations,
                "device": self.trainer.device_label,
                "cudaAvailable": self.trainer.cuda_available,
                "gamesPerSec": round(self.trainer.last_games_per_sec, 1),
                "totalGames": self.trainer.total_games,
                "bestElo": self.trainer.best_champion_elo,
                "config": self.trainer.config.to_camel_dict(),
            }

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=128)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event: str, payload: dict) -> None:
        data = f"event: {event}\ndata: {json.dumps(payload)}\n\n"
        with self._lock:
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def start_background(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._running = False
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def handle_control(self, body: dict) -> dict:
        action = body.get("action")
        cfg_update = body.get("config") or {}

        with self._lock:
            if action == "start":
                self._apply_config(cfg_update)
                self._running = True
                self._paused = False
            elif action == "pause":
                self._paused = True
            elif action == "resume":
                self._running = True
                self._paused = False
            elif action == "stop":
                self._running = False
                self._paused = False
            elif action == "reset":
                old = self.trainer.config
                new_cfg = EvolutionConfig(
                    device=old.device,
                    pop_size=int(cfg_update.get("popSize", old.pop_size)),
                    hidden_sizes=tuple(cfg_update.get("hiddenSizes", old.hidden_sizes)),  # type: ignore[arg-type]
                    batch_games=int(cfg_update.get("batchGames", old.batch_games)),
                    games_per_genome=int(cfg_update.get("gamesPerGenome", old.games_per_genome)),
                    elite_fraction=float(cfg_update.get("eliteFraction", old.elite_fraction)),
                    tournament_k=int(cfg_update.get("tournamentK", old.tournament_k)),
                    crossover_rate=float(cfg_update.get("crossoverRate", old.crossover_rate)),
                    init_sigma=float(cfg_update.get("initSigma", old.init_sigma)),
                    max_plies=int(cfg_update.get("maxPlies", old.max_plies)),
                    opening_plies=int(cfg_update.get("openingPlies", old.opening_plies)),
                    eval_interval=int(cfg_update.get("evalInterval", old.eval_interval)),
                    target_generations=int(cfg_update.get("targetGenerations", old.target_generations)),
                    export_dir=old.export_dir,
                    checkpoint_dir=old.checkpoint_dir,
                    seed=old.seed,
                )
                self.trainer = EvolutionTrainer(new_cfg)
                self._running = False
                self._paused = False

        status = self.status_dict()
        self._broadcast("status", status)
        return status

    def _apply_config(self, cfg_update: dict) -> None:
        if not cfg_update:
            return
        c = self.trainer.config
        if "targetGenerations" in cfg_update:
            c.target_generations = int(cfg_update["targetGenerations"])
        if "batchGames" in cfg_update:
            c.batch_games = int(cfg_update["batchGames"])
        if "gamesPerGenome" in cfg_update:
            c.games_per_genome = int(cfg_update["gamesPerGenome"])
        if "evalInterval" in cfg_update:
            c.eval_interval = int(cfg_update["evalInterval"])
        if "maxPlies" in cfg_update:
            c.max_plies = int(cfg_update["maxPlies"])

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                should_step = (
                    self._running
                    and not self._paused
                    and self.trainer.generation < self.trainer.config.target_generations
                )
                trainer = self.trainer

            if not should_step:
                with self._lock:
                    if (
                        self._running
                        and not self._paused
                        and self.trainer.generation >= self.trainer.config.target_generations
                    ):
                        self._running = False
                        self._broadcast("status", self.status_dict())
                time.sleep(0.1)
                continue

            snapshot = trainer.step_generation()
            self._broadcast("snapshot", snapshot)
            self._broadcast("status", self.status_dict())


def _make_handler(controller: TrainingController):
    class Handler(BaseHTTPRequestHandler):
        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # keep console clean during fast training

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/api/status":
                self._send_json(200, controller.status_dict())
            elif path == "/api/history":
                self._send_json(200, controller.trainer._compact_history())
            elif path == "/api/champion":
                self._send_json(200, controller.trainer.get_champion_json())
            elif path == "/api/stream":
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                q = controller.subscribe()
                try:
                    init_msg = f"event: status\ndata: {json.dumps(controller.status_dict())}\n\n"
                    self.wfile.write(init_msg.encode("utf-8"))
                    self.wfile.flush()

                    while not controller._stop_event.is_set():
                        try:
                            msg = q.get(timeout=5.0)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    controller.unsubscribe(q)
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/api/control":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return
                status = controller.handle_control(body)
                self._send_json(200, status)
            else:
                self._send_json(404, {"error": "Not found"})

    return Handler


def create_server(controller: TrainingController, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler(controller))
