import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import torch

from trainer.env import VectorizedCheckersEnv, sq_to_row_col
from trainer.evolution import EvolutionConfig, EvolutionTrainer
from trainer.model import PopulationNet, evaluate_weight_dict, load_genome_json
from trainer.server import TrainingController, create_server


def rc_to_sq(row: int, col: int) -> int:
    assert (row + col) % 2 == 1
    return row * 4 + (col >> 1)


def available_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


class TestVectorizedEnv(unittest.TestCase):
    def test_rules_across_devices(self) -> None:
        for dev in available_devices():
            with self.subTest(device=str(dev)):
                env = VectorizedCheckersEnv(dev)
                init = env.initial_boards(1)
                g, nxt, cap, man = env.generate_moves(init)
                self.assertEqual(g.numel(), 7)
                self.assertTrue(bool((~cap).all().item()))
                self.assertTrue(bool(man.all().item()))
                self.assertEqual(nxt.shape, (7, 32))

                b_forced = torch.zeros((1, 32), dtype=torch.int8, device=dev)
                b_forced[0, rc_to_sq(5, 2)] = 1
                b_forced[0, rc_to_sq(4, 3)] = -1
                b_forced[0, rc_to_sq(6, 5)] = 1
                _, nxt, cap, _ = env.generate_moves(b_forced)
                self.assertEqual(nxt.shape[0], 1)
                self.assertTrue(bool(cap.all().item()))

                b_multi = torch.zeros((1, 32), dtype=torch.int8, device=dev)
                b_multi[0, rc_to_sq(6, 1)] = 1
                b_multi[0, rc_to_sq(5, 2)] = -1
                b_multi[0, rc_to_sq(3, 4)] = -1
                b_multi[0, rc_to_sq(3, 2)] = -1
                _, nxt, cap, _ = env.generate_moves(b_multi)
                self.assertEqual(nxt.shape[0], 2)
                self.assertTrue(bool(cap.all().item()))
                # Each branch captures 2 of the 3 enemy pieces, leaving 2 pieces on the board
                self.assertTrue(bool(((nxt != 0).sum(dim=1) == 2).all().item()))

                # King cannot re-jump a captured enemy piece in a 4-piece loop
                b_loop = torch.zeros((1, 32), dtype=torch.int8, device=dev)
                b_loop[0, rc_to_sq(4, 3)] = 2
                b_loop[0, rc_to_sq(3, 2)] = -1
                b_loop[0, rc_to_sq(3, 4)] = -1
                b_loop[0, rc_to_sq(5, 2)] = -1
                b_loop[0, rc_to_sq(5, 4)] = -1
                _, nxt, cap, _ = env.generate_moves(b_loop)
                self.assertGreater(nxt.shape[0], 0)
                self.assertTrue(bool(cap.all().item()))
                self.assertFalse(bool((nxt == -3).any().item()))
                self.assertFalse(bool((nxt == 3).any().item()))

                # Crowning during a jump immediately ends turn (cannot jump backward on same turn)
                b_crown = torch.zeros((1, 32), dtype=torch.int8, device=dev)
                b_crown[0, rc_to_sq(2, 3)] = 1
                b_crown[0, rc_to_sq(1, 2)] = -1
                b_crown[0, rc_to_sq(1, 0)] = -1
                _, nxt, cap, _ = env.generate_moves(b_crown)
                self.assertEqual(nxt.shape[0], 1)
                self.assertTrue(bool(cap[0].item()))
                # Promoted king ends on b8=sq 0, flipped to sq 31 with value -2; a7=sq 4 stays flipped to sq 27 with value +1
                self.assertEqual(int(nxt[0, 31].item()), -2)
                self.assertEqual(int(nxt[0, 27].item()), 1)

    def test_features_and_heuristic_symmetry(self) -> None:
        env = VectorizedCheckersEnv(torch.device("cpu"))
        init = env.initial_boards(1)
        feat = env.extract_features(init)
        self.assertEqual(feat.shape, (1, 136))
        self.assertAlmostEqual(float(feat[0, 128].item()), 1.0, places=5)
        self.assertAlmostEqual(float(feat[0, 129].item()), 0.0, places=5)
        self.assertAlmostEqual(float(feat[0, 130].item()), 1.0, places=5)
        self.assertAlmostEqual(float(feat[0, 132].item()), 0.0, places=5)
        self.assertAlmostEqual(float(feat[0, 133].item()), 1.0, places=5)
        self.assertAlmostEqual(float(feat[0, 134].item()), 1.0, places=5)
        self.assertAlmostEqual(float(feat[0, 135].item()), 1.0, places=5)
        self.assertAlmostEqual(float(env.heuristic_eval(init)[0].item()), 0.0, places=5)

    def test_rotate_invariants(self) -> None:
        for sq in range(32):
            r, c = sq_to_row_col(sq)
            rr, rc = sq_to_row_col(31 - sq)
            self.assertEqual(rr, 7 - r)
            self.assertEqual(rc, 7 - c)


class TestPopulationNet(unittest.TestCase):
    def test_batched_matches_single(self) -> None:
        for dev in available_devices():
            with self.subTest(device=str(dev)):
                net = PopulationNet(pop_size=8, hidden_sizes=(32, 16), device=dev, seed=7)
                feats = torch.randn((37, 136), device=dev)
                g_idx = torch.randint(0, 8, (37,), device=dev)
                batched = net.evaluate_candidates(feats, g_idx)

                for i in range(37):
                    single = net.evaluate_single(int(g_idx[i].item()), feats[i : i + 1])[0]
                    self.assertAlmostEqual(float(batched[i].item()), float(single.item()), places=4)

                empty_out = net.evaluate_candidates(
                    torch.empty((0, 136), device=dev),
                    torch.empty((0,), dtype=torch.long, device=dev),
                )
                self.assertEqual(empty_out.shape, (0,))

    def test_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            net = PopulationNet(pop_size=2, hidden_sizes=(16, 8), device=torch.device("cpu"), seed=3)
            data = net.export_genome_dict(0, name="roundtrip", generation=1)
            path.write_text(json.dumps(data), encoding="utf-8")

            wd, loaded = load_genome_json(path, torch.device("cpu"))
            self.assertEqual(loaded["format"], "checkers-evo-mlp-v1")
            x = torch.randn((5, 136))
            y1 = net.evaluate_single(0, x)
            y2 = evaluate_weight_dict(wd, x)
            self.assertLess(float((y1 - y2).abs().max().item()), 5e-4)


class TestEvolutionAndServer(unittest.TestCase):
    def test_smoke_checkpoint_and_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = EvolutionConfig(
                device="cpu",
                pop_size=12,
                hidden_sizes=(16, 8),
                batch_games=32,
                games_per_genome=4,
                eval_interval=1,
                max_plies=60,
                target_generations=3,
                export_dir=str(tmp_path / "models"),
                checkpoint_dir=str(tmp_path / "ckpt"),
            )
            trainer = EvolutionTrainer(cfg)
            s1 = trainer.step_generation()
            s2 = trainer.step_generation()
            self.assertEqual(s1["generation"], 1)
            self.assertEqual(s2["generation"], 2)
            self.assertTrue((tmp_path / "models" / "champion.json").exists())
            self.assertTrue((tmp_path / "models" / "training_history.json").exists())
            self.assertIn("showcaseGame", s2)
            self.assertGreater(len(s2["population"]), 0)

            resumed = EvolutionTrainer(cfg)
            self.assertTrue(resumed.load_checkpoint())
            self.assertEqual(resumed.generation, 2)

            ctrl = TrainingController(resumed, auto_start=False)
            srv = create_server(ctrl, port=0, host="127.0.0.1")
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status") as r:
                    status = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(status["generation"], 2)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/history") as r:
                    hist = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(len(hist), 2)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/champion") as r:
                    champ = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(champ["format"], "checkers-evo-mlp-v1")

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/control",
                    data=json.dumps({"action": "pause"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(body["paused"])
            finally:
                ctrl.stop_background()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
