"""PPO contracts for the executed score policy; no solver or simulator calls."""
from unittest import TestCase

import numpy as np
import torch
from torch import nn

from agents.deployment.actor import SolverAgentD, State
from training.environment import load_library, read_catalog, read_routes
from training.learning import solver_update159


class ScorePolicy(nn.Module):
    """Independent means make the expected score-gradient direction inspectable."""
    def __init__(self):
        super().__init__()
        self.quantity159 = nn.Linear(1, 22, bias=False)
        self.location159 = nn.Linear(1, 704, bias=False)
        nn.init.zeros_(self.quantity159.weight)
        nn.init.zeros_(self.location159.weight)
        self.value159 = nn.Parameter(torch.tensor(-1.))
        self.register_buffer("std", torch.cat((torch.full((22,), .3), torch.full((704,), .5))))

    def forward(self, states):
        feature = torch.ones(len(states), 1)
        return torch.cat((self.quantity159(feature), self.location159(feature)), -1), self.value159.expand(len(states))


def transitions(model, states):
    """Two retained raw draws with opposite perturbations and known rewards."""
    with torch.no_grad():
        means, values = model(states)
        noise = torch.stack((torch.ones(726), -torch.ones(726))).double()
        raw = means.double() + model.std.double()*noise
        logp = torch.distributions.Normal(means.double(), model.std.double()).log_prob(raw).sum(-1)
    return [dict(state=state, episode=i, raw=raw[i].clone(), old_mean=means[i].clone(),
                 old_logp=float(logp[i].detach()), old_value=float(values[i].detach()), **{"return": reward})
            for i, (state, reward) in enumerate(zip(states, (-.2, -1.8), strict=True))]


class TestSolverLearning159(TestCase):
    cfg = dict(ppo_epochs=2, target_kl=.02, clip=.2, value_weight=.5, max_grad_norm=1000.)

    def test_saved_raw_draws_replay_exactly_without_resampling_or_quantization(self):
        model = ScorePolicy()
        data = transitions(model, [None, None])
        saved = [row["raw"].clone() for row in data]
        result = solver_update159(model, torch.optim.SGD(model.parameters(), lr=0.), data, self.cfg)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(len(result["updates"]), 2)
        self.assertEqual(result["joint_kl_mean"], 0.)
        self.assertEqual(result["joint_kl_max"], 0.)
        for epoch in result["updates"]:
            self.assertEqual(epoch["joint_kl_before"], 0.)
            self.assertEqual(epoch["clip_fraction"], 0.)
        for current, before in zip(data, saved, strict=True):
            torch.testing.assert_close(current["raw"], before, rtol=0, atol=0)

    def test_wrong_saved_joint_density_rejects_batch_before_any_parameter_change(self):
        model = ScorePolicy()
        data = transitions(model, [None, None])
        data[0]["old_logp"] += .01
        before = [p.detach().clone() for p in model.parameters()]
        with self.assertRaises(AssertionError):
            solver_update159(model, torch.optim.SGD(model.parameters(), lr=.002), data, self.cfg)
        for parameter, old in zip(model.parameters(), before, strict=True):
            torch.testing.assert_close(parameter, old, rtol=0, atol=0)

    def test_reward_sign_and_joint_kl_stop_update_not_average_per_dimension(self):
        model = ScorePolicy()
        data = transitions(model, [None, None])
        result = solver_update159(model, torch.optim.SGD(model.parameters(), lr=.002),
                                  data, self.cfg | {"ppo_epochs": 4})
        # This update has joint KL about .028, but mean coordinate KL < .00004.
        # A per-coordinate average would incorrectly permit all four epochs.
        self.assertEqual(len(result["updates"]), 1)
        with torch.no_grad():
            mean, _ = model([None, None])
            expected_kl = .5*(mean.double()/model.std.double()).square().sum(-1)
            logp = torch.distributions.Normal(mean.double(), model.std.double()).log_prob(
                torch.stack([row["raw"] for row in data])).sum(-1)
        self.assertGreater(float(logp[0]), data[0]["old_logp"])
        self.assertLess(float(logp[1]), data[1]["old_logp"])
        self.assertTrue((model.quantity159.weight > 0).all())
        self.assertTrue((model.location159.weight > 0).all())
        self.assertAlmostEqual(result["joint_kl_mean"], float(expected_kl.mean()), places=10)
        self.assertAlmostEqual(result["joint_kl_max"], float(expected_kl.max()), places=10)
        self.assertGreater(result["joint_kl_mean"], self.cfg["target_kl"])
        self.assertLess(result["joint_kl_mean"]/726, self.cfg["target_kl"])

    def test_actual_graph_actor_quantity_and_location_parameters_both_update(self):
        dll = load_library()
        catalog, routes = read_catalog(dll), read_routes(dll)
        model = SolverAgentD(catalog, routes, 15915)
        caps = np.column_stack(([24]*16 + [32]*16, [256]*9 + [424]*23))
        nodes = np.column_stack((catalog.nodes[:, 0]/25, caps/[32, 400], np.zeros((32, 2))))
        state = State(np.zeros((24, 32, 8, 2), np.float32), 0,
                      np.zeros((22, 32), np.float32), nodes.astype(np.float32),
                      np.zeros(104, np.float32), (catalog.stages[:, [3, 4]]/[1, 100]).astype(np.float32), caps)
        data = transitions(model, [state, state])
        quantity, location = model.quantity159.weight.detach().clone(), model.location159.weight.detach().clone()
        result = solver_update159(model, torch.optim.SGD(model.parameters(), lr=.00001),
                                  data, self.cfg | {"ppo_epochs": 1})
        self.assertFalse(torch.equal(quantity, model.quantity159.weight))
        self.assertFalse(torch.equal(location, model.location159.weight))
        self.assertGreater(result["updates"][0]["head_gradient_norm"]["quantity"], 0.)
        self.assertGreater(result["updates"][0]["head_gradient_norm"]["location"], 0.)
        with torch.no_grad():
            mean, _ = model([state, state])
            raw = torch.stack([row["raw"] for row in data])
            logp = torch.distributions.Normal(mean.double(), model.std.double()).log_prob(raw).sum(-1)
        self.assertGreater(float(logp[0]), data[0]["old_logp"])
        self.assertLess(float(logp[1]), data[1]["old_logp"])

    def test_unknown_nonfinite_positive_or_out_of_range_returns_are_rejected(self):
        for invalid in (None, float("nan"), .1, -2.1):
            model = ScorePolicy()
            data = transitions(model, [None, None])
            data[0]["return"] = invalid
            with self.assertRaises(ValueError):
                solver_update159(model, torch.optim.SGD(model.parameters(), lr=.002), data, self.cfg)
