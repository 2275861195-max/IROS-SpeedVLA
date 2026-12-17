import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from collect_tve2 import collect
from p1_rules import P1Executor
from train_tve2 import fit, pair
from tve2 import MODES, SegmentExecutor, choose, inputs, physical_state

CFG = dict(close_window=7, open_window=11)


def episode(config, n=16, ok=True):
    ex = SegmentExecutor(**config)
    steps, queries = [], []
    sign = -1
    for i in range(n):
        if ex.needs_query():
            raw = np.ones((10, 7))
            ex.new_chunk(raw)
            queries.append(
                dict(
                    observation_input_hash="obs", raw_chunk_hash="chunk", policy_seed=5
                )
            )
        physical = None
        if ex.needs_physical:
            physical = physical_state(
                [0, 0, i / 100], [0, 0, 0, 1], [0, 0, 0.05], 0.03, 0.04
            )
        step = ex.next_step(sign, physical)
        steps.append(dict(executed_action_hash=str(step.u1)))
        ex.history = (ex.history + [step.action])[-8:]
        ex.after_step(step, sign != 1, 1)
        sign = 1
    return dict(
        round=dict(p1_events=ex.events),
        condition="tve2",
        physical_latency={"requested_steps_per_query": 0},
        termination_reason="success" if ok else "timeout",
        suite="demo",
        task_id=0,
        init_idx=0,
        seed=7,
        active_step_deadline=50,
        checkpoint_hash="test",
        controller_config_hash="test",
        evaluator_sha256="test",
        server_fingerprint="test",
        future_key={"key_id": 0},
        state_hash_trace=list(range(n)),
        execution_steps=n,
        step_records=steps,
        query_records=queries,
        success=ok,
        simulated_seconds=n * 0.05,
    )


class Tests(unittest.TestCase):
    def test_fixed_matches_original(self):
        for rate, arm in [(2, "e2p0"), (2.5, "e2p5"), (3, "p1e"), (4, "e4p0")]:
            a = P1Executor(arm)
            b = SegmentExecutor(
                open_window=11, close_window=11, open_rate=rate, closed_rate=rate
            )
            rng = np.random.default_rng(11)
            sign = -1
            for i in range(150):
                self.assertEqual(a.needs_query(), b.needs_query())
                if a.needs_query():
                    raw = rng.normal(size=(10, 7))
                    raw[:, 6] = 1 if i // 18 % 2 else -1
                    a.new_chunk(raw)
                    b.new_chunk(raw)
                x, y = a.next_step(sign), b.next_step(sign)
                np.testing.assert_array_equal(x.action, y.action)
                new = np.sign(x.action[6])
                for ex, step in [(a, x), (b, y)]:
                    ex.after_step(step, new != sign, new)
                sign = new

    def test_restart_and_cross_chunk(self):
        ex = SegmentExecutor(**CFG, open_rate=2, closed_rate=3)
        sign = -1
        for i in range(21):
            if ex.needs_query():
                ex.new_chunk(np.ones((10, 7)))
            ex.raw[:, 6] = 1 if i < 4 else -1
            step = ex.next_step(sign)
            if 1 <= i <= 15:
                self.assertEqual(step.u1 - step.u0, 1)
            new = int(step.gripper)
            ex.after_step(step, new != sign, new)
            sign = new
        self.assertEqual(
            [(e["step"], e["rate"]) for e in ex.events if e["kind"] == "tve_decision"],
            [(0, 2), (16, 2)],
        )

    def test_fork(self):
        r = episode(CFG)
        a = episode(dict(CFG, force=[1, 2]), ok=False)
        self.assertEqual(pair(r, a, 1, 2)[1:], (-1, False, None))
        a["state_hash_trace"][0] = -1
        with self.assertRaisesRegex(ValueError, "state mismatch"):
            pair(r, a, 1, 2)
        with self.assertRaises(ValueError):
            pair(r, a, 2, 2)

    def test_collect_fit_and_predict(self):
        def fake_run(command, env, check):
            cfg = json.loads(Path(env["TVE_CONFIG"]).read_text())
            out = Path(command[command.index("--output") + 1])
            out.write_text(json.dumps(episode(cfg, n=20 if cfg.get("force") else 16)))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("collect_tve2.subprocess.run", fake_run),
        ):
            root = Path(tmp) / "start0"
            collect(root, CFG, [])
            label_hashes = set()
            for mode in MODES:
                model = fit(root, mode)
                label_hashes.add(model["paired_labels_sha256"])
                self.assertEqual(model["mode"], mode)
                self.assertEqual(model["pairs_per_rate"], 2)
                self.assertEqual(model["heads"]["2.0"]["joint_count"], 2)
                ex = SegmentExecutor(**CFG, model=model, cost=0.1)
                ex.new_chunk(np.ones((10, 7)))
                self.assertEqual(ex.needs_physical, mode != "action")
                if mode != "action":
                    with self.assertRaisesRegex(ValueError, "missing pre-action"):
                        ex.next_step(-1)
                state = physical_state(
                    [0, 0, 0], [0, 0, 0, 1], [0, 0, 0.05], 0.03, 0.04
                )
                step = ex.next_step(-1, state if ex.needs_physical else None)
                self.assertEqual(step.speed, 3)
                self.assertAlmostEqual(ex.events[1]["scores"][0]["seconds"], 0.2)
            self.assertEqual(len(label_hashes), 1)
            model = fit(Path(tmp))
            del model["mode"]  # compatibility with pre-ablation weights
            self.assertEqual(model["pairs_per_rate"], 2)
            x = next(
                e["x"]
                for e in episode(CFG)["round"]["p1_events"]
                if e["kind"] == "tve_decision"
            )
            self.assertEqual(choose(model, x, 0.1)[0], 3)
            self.assertAlmostEqual(choose(model, x, 0.1)[1][0]["seconds"], 0.2)
            model["heads"]["2.0"]["success"]["bias"] = 0.2
            config = root / "test.json"
            config.write_text(json.dumps(dict(CFG, model="model.json", cost=0.1)))
            (root / "model.json").write_text(json.dumps(model))
            with patch.dict("os.environ", TVE_CONFIG=str(config)):
                ex = SegmentExecutor.from_env()
                ex.new_chunk(np.ones((10, 7)))
                first = ex.next_step(-1)
                self.assertEqual(first.u1, 2)
                ex.after_step(first, True, 1)
                self.assertEqual(ex.next_step(1).speed, 1)

    def test_physical_sample(self):
        state = physical_state([1, 2, 3], [0, 0, 0, 1], [1.03, 1.96, 3], 0.02, 0.03)
        self.assertAlmostEqual(state["err_norm"], 0.05)
        self.assertAlmostEqual(state["err_y"], -0.04)
        self.assertAlmostEqual(state["delta_width"], -0.01)
        self.assertEqual(inputs([1], state, "action"), [1])
        self.assertEqual(inputs([1], state, "physical"), inputs([7], state, "physical"))
        self.assertEqual(
            inputs([1], state, "combined"), [1] + inputs([], state, "physical")
        )
        with self.assertRaises(ValueError):
            physical_state([1, 2, 3], [0, 0, 0, 1], [0, 0, np.nan], 0.02, 0.03)
        with self.assertRaises(ValueError):
            inputs([1], None, "combined")

    def test_sensor_pair(self):
        ref = episode(dict(CFG, record_physical=True))
        alt = episode(dict(CFG, record_physical=True, force=[1, 2]))
        events = [e for e in alt["round"]["p1_events"] if e["kind"] == "tve_decision"]
        self.assertEqual([e["step"] for e in events], [0, 8])
        self.assertEqual(events[1]["physical"]["z"], 0.08)
        events[1]["physical"]["z"] = 0.01
        with self.assertRaisesRegex(ValueError, "did not match"):
            pair(ref, alt, 1, 2, "physical")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            SegmentExecutor(**CFG, force=[1, 3])
        with self.assertRaises(ValueError):
            SegmentExecutor(**CFG, open_rate=1.8)
        with self.assertRaises(ValueError):
            SegmentExecutor(**CFG, model={}, cost=-1)
