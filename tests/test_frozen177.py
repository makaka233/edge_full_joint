"""Frozen evaluation accounting and common-random-number checks."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training import frozen177 as frozen


def _result(seed, variant, n, total):
    return dict(seed=seed, variant=variant, periods=1, complete=True, fingerprint=seed,
                mean_s=total/n, request_s=total, cpu_s=total-1, wire_s=1, access_s=0,
                tail_s=1, arrived=n, peak_pending=3)


class _MockStream:
    def __init__(self, dll, seed, periods):
        self.seed = seed
        self.n = periods
        self.i = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def observe(self):
        return dict(carry=np.zeros((22, 136, 4)))

    def fingerprint(self):
        return (self.seed*10+self.i, 0, 0, 0)

    def step(self, x):
        self.i += 1
        terminal = self.i == self.n
        d = np.zeros(3024)
        d[0] = 10
        before = d.copy()
        if terminal:
            d[-1] = 5
        return dict(done=terminal, tail=5 if terminal else 0, cost=d.sum(),
                    arrived=self.i*10, completed=self.i*10, pending=0,
                    boundary_pending=int(terminal), od=np.zeros((22, 32, 32)),
                    completed_stage=np.zeros((22, 32)), dwell=d, boundary_dwell=before,
                    served=np.zeros((22, 136)), feedback=np.zeros(3296))


def _mock_path(self, s, seed, pairs):
    assert not torch.is_grad_enabled() and not self.training and pairs == 0
    return dict(x=np.ones((1, 22, 32)), ids=np.zeros((1, 32), int),
                order=np.random.default_rng(seed).permutation(32),
                lp=torch.zeros(1, 32), entropy=torch.ones(1, 32),
                legal_count=np.ones((1, 32), int))


class TestFrozen177(unittest.TestCase):
    def test_pool_by_arrivals_and_count_wins_by_scenario(self):
        episodes = [_result(1, "initial", 100, 400), _result(1, "trained", 100, 200),
                    _result(2, "initial", 10, 10), _result(2, "trained", 10, 30)]
        result = frozen.summarize(episodes)
        self.assertAlmostEqual(result["aggregate"]["trained"]["mean_s"], 230/110)
        self.assertEqual(result["paired"]["wins"], 1)
        self.assertEqual(result["paired"]["losses"], 1)
        self.assertAlmostEqual(frozen._binomial_upper(0, 3), 1-.025**(1/3))
        episodes[0]["fingerprint"] += 1
        with self.assertRaises(RuntimeError):
            frozen.summarize(episodes)

    def test_unfinished_is_never_an_evaluation(self):
        incomplete = frozen._trial(Path("."), None, None, "initial", 1, 3, 0.)
        report = frozen.summarize([_result(1, "trained", 10, 1), incomplete])
        self.assertFalse(report["complete"])
        self.assertFalse(report["aggregate"])
        self.assertIsNone(report["paired"])

    def test_paired_eval_uses_same_seeds_and_includes_tail(self):
        args = Namespace(run="eval", source="run", step=3, seeds=[41, 73],
                         periods=2, threads=1, workers=2, seconds=30., variant="both")
        with TemporaryDirectory() as tmp, patch.object(frozen, "ROOT", Path(tmp)), \
                patch.object(frozen, "build", return_value=Path("test.dll")), \
                patch.object(frozen, "Stream", _MockStream), \
                patch.object(frozen.Actor177, "path", _mock_path), \
                patch.object(frozen.torch, "set_num_threads"), \
                patch("builtins.print"):
            source = Path(tmp)/"run"
            source.mkdir()
            with torch.random.fork_rng(devices=[]):
                for file in ("init.pt", "step_0003.pt"):
                    torch.save({"actor": frozen.Actor177().state_dict()}, source/file)
                result = frozen.evaluate(args)
            self.assertTrue(result["complete"])
            self.assertEqual(result["paired"]["ties"], 2)
            self.assertAlmostEqual(result["aggregate"]["trained"]["mean_s"], 25/20)
            self.assertEqual(result["aggregate"]["trained"]["tail_s"], 10)
            logs = [json.loads((Path(tmp)/"eval"/f"{v}_41.jsonl").read_text().splitlines()[0])
                    for v in ("initial", "trained")]
            self.assertEqual(logs[0]["draw"], logs[1]["draw"])
            with np.load(Path(tmp)/"eval"/logs[0]["trace"]) as a, \
                    np.load(Path(tmp)/"eval"/logs[1]["trace"]) as b:
                np.testing.assert_array_equal(a["order"], b["order"])
            with self.assertRaises(FileExistsError):
                frozen.evaluate(args)
            with self.assertRaises(ValueError):
                frozen._run("../other")


if __name__ == "__main__":
    unittest.main()
