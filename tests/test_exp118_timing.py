import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from edge_joint.constrained_timing import Network, double_dqn_value
from edge_joint.lifecycle_learning import (
    PlannedTiming,
    TIMING_KEEP_PRESSURE_INDEX,
    TIMING_REDEPLOY_PRESSURE_INDEX,
)
from edge_joint.matched_service import Learners
from edge_joint.runtime import digest_state, placeholder_scales
from edge_joint.timing_physics import compact48, slog
from edge_joint.versioned_timing import VersionedTransition


def learner(prior='none'):
    return PlannedTiming(1, 2, 3, 'B', placeholder_scales(), prior=prior)


def observation(keep, redeploy):
    raw = np.zeros(764)
    stages = raw[92:372].reshape(28, 10)
    stages[5, 4] = keep
    stages[21, 5] = redeploy
    return torch.from_numpy(np.r_[compact48(slog(raw)), np.zeros(26, dtype=np.float32)])


class TestPressureTimingPrior(unittest.TestCase):
    def test_actual_compact_fields_and_online_target_outputs(self):
        baseline, candidate = learner(), learner('pressure')
        batch = torch.stack([observation(1.5, .75), observation(.70, 1.3), observation(.9, .6)])
        self.assertAlmostEqual(torch.expm1(batch[0, TIMING_KEEP_PRESSURE_INDEX]).item(), 1.5, places=6)
        self.assertAlmostEqual(torch.expm1(batch[0, TIMING_REDEPLOY_PRESSURE_INDEX]).item(), .75, places=6)
        self.assertEqual(batch.shape[-1], 74)
        expected = torch.tensor([[-.25, .25], [.15, -.15], [0., 0.]])
        for plain, prior in ((baseline.online, candidate.online), (baseline.target, candidate.target)):
            self.assertEqual(digest_state(plain.state_dict()), digest_state(prior.state_dict()))
            torch.testing.assert_close(prior(batch) - plain(batch), expected)
            torch.testing.assert_close(prior(batch[0]) - plain(batch[0]), expected[0])

    def test_legacy_default_and_learned_override(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            reference = Network()
            reference.encoder[0] = nn.Linear(74, 32)
        legacy = learner()
        x = observation(1.9, .25)
        self.assertTrue(torch.equal(legacy.online(x), reference(x)))
        self.assertNotIn('prior', legacy.state())
        self.assertNotIn('objective', legacy.state())
        legacy.restore(legacy.state())

        candidate = learner('pressure')
        with torch.no_grad():
            for parameter in candidate.online.parameters():
                parameter.zero_()
        self.assertEqual(candidate.act(x.tolist())[0], 1)
        with torch.no_grad():
            candidate.online.advantage.bias.copy_(torch.tensor([1., -1.]))
        self.assertEqual(candidate.act(x.tolist())[0], 0)

    def test_ddqn_update_uses_prior_and_snapshot_restores_it(self):
        candidate = Learners(20261208, arm='multi', timing_prior='pressure')
        agent = candidate.t
        version = agent.bind({'D': 'fixed-D', 'S': 'fixed-S'})
        x, nx = observation(1.6, .5), observation(.8, 1.2)
        transition = VersionedTransition(x.tolist(), 1, nx.tolist(), False, 2, 167,
                                         .1, 1.0, 3, .2, 'test', 'factual', 2., 2., 1, ds_version=version)
        agent.add([transition])
        with torch.no_grad():
            next_q = double_dqn_value(agent.online(nx[None]), agent.target(nx[None]), torch.ones((1, 2), dtype=torch.bool))
        expected = agent.utilities([transition])[0] - agent.b + next_q.item()
        before = digest_state(agent.online.state_dict())
        log = agent.update()
        self.assertAlmostEqual(log['centered_target'], expected, places=6)
        self.assertTrue(math.isfinite(log['gradient']))
        self.assertGreater(log['gradient'], 0)
        self.assertNotEqual(before, digest_state(agent.online.state_dict()))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            torch.save(candidate.state(), path)
            state = torch.load(path, weights_only=False)
        self.assertEqual(state['t']['prior'], 'pressure')
        restored = Learners.from_state(candidate.seed, state)
        self.assertEqual(digest_state(restored.state()), digest_state(state))
        self.assertEqual(restored.t.act(x.tolist()), agent.act(x.tolist()))
        with self.assertRaisesRegex(ValueError, 'prior mismatch'):
            learner().restore(state['t'])
