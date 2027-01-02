"""Regression of the training call path through the actual native simulator.

Only the online generator is replaced. No optimizer step or trained model
uses this low-rate fixture. Build the library with python -m simulation.build207.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.joint207 import Policy
from simulation.build207 import ROOT
from simulation.physical205 import META
from training import learn207, physical207


def _fixture(seed, days):
    """One short chain on a directed mesh with independent endpoint ports."""
    n = 6
    frames = 288 * days
    src, dst = np.where(~np.eye(n, dtype=bool))
    links = 2*n + len(src)
    routes = np.zeros((n, n, links), np.int32)
    routes[src, dst, src] = routes[src, dst, n+dst] = 1
    routes[src, dst, 2*n + np.arange(len(src))] = 1
    rates = np.full((n, 1), .005)
    demand = np.tile(rates, (frames//3, 1, 1))
    cpu = np.tile(np.linspace(.65, .95, n), (frames, 1))
    cpu[1::2] *= .9
    return dict(
        ram=np.full(n, 4.), ssd=np.full(n, 8.), r=np.ones(2), s=np.ones(2),
        routes=routes, edge=np.column_stack([src, dst]), prop=.0001 * (1.-np.eye(n)),
        nominal_bw=np.full(links, 120.), bw=np.full((frames, links), 100.), cpu=cpu,
        work=np.array([np.linspace(.01, .04, n), np.linspace(.04, .08, n)]),
        inputs=np.array([.05]), data=np.array([.8, 0.]), offset=np.array([0, 2], np.int32),
        demand=demand, base=rates, scale=np.ones_like(demand), biz=np.zeros(2, int),
        region=np.arange(n), names=np.array(["regression"]),
        users=np.ones(n, int), subs=np.ones((n, 1), int))


class TestJointIntegration(unittest.TestCase):
    def test_native_episode_scores_and_ledgers(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(207)
        policy = Policy()
        before = torch.nn.utils.parameters_to_vector(policy.parameters()).detach()
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            with patch.object(physical207, "generate", side_effect=_fixture) as generate:
                row, scores, probes = learn207._run(
                    folder, "fixture-only", policy, "DST", 2, 207, "train", 1, 0)
            generate.assert_called_once_with(row["system"], 1)
            path = folder / row["folder"]
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            ledger = json.loads((folder / "episodes.jsonl").read_text(encoding="utf-8"))
            requests = np.load(path / "requests.npy")
            q = len(requests)
            self.assertGreater(q, 0)
            self.assertEqual(q, ledger["all_requests"])
            self.assertEqual(ledger["tape"], report["tape"])
            self.assertEqual(ledger["horizon"], 14400)
            self.assertEqual([r["start_s"] for r in ledger["decisions"]], [0, 7200])
            self.assertEqual(ledger["calls"], dict(
                D=sum(r["requested"] for r in ledger["decisions"]), T=1, S=2*q))
            self.assertEqual(report["meta"]["stages_choices"], 2*q)
            self.assertTrue(report["meta"]["numeric_pass"])
            self.assertEqual(report["meta"]["open"], 0)
            np.testing.assert_array_equal(np.sort(requests[:, 0]), np.arange(q))
            elapsed = requests[:, 7] - requests[:, 2]
            np.testing.assert_allclose(elapsed, requests[:, 3:7].sum(1), atol=2e-10)
            self.assertAlmostEqual(ledger["raw_reward"], -elapsed.sum(), places=7)
            self.assertAlmostEqual(ledger["delay_ms"], 1000 * elapsed.mean(), places=7)
            with np.load(path / "account.npz") as account:
                np.testing.assert_allclose(account["meta"][:-1, META.index("time")],
                                           np.arange(900., 14401., 900.))
                self.assertFalse(account["refs"][-1].any())
                self.assertEqual(account["visits"][-1].sum(), 2*q)
                np.testing.assert_allclose(account["traffic"][-1], account["sent"][-1])
                np.testing.assert_allclose(account["offered"][-1], account["served"][-1])
            self.assertEqual(set(probes), set("DST"))
            for a in "DST":
                self.assertTrue(torch.isfinite(scores[a]).all())
                self.assertGreater(scores[a].norm().item(), 0.)
                self.assertLess(ledger["logp"][a], 0.)
            self.assertTrue(torch.equal(
                before, torch.nn.utils.parameters_to_vector(policy.parameters()).detach()))


if __name__ == "__main__":
    unittest.main()
