"""Neural score policy contracts; no environment advance or solver search."""
from dataclasses import replace
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.actor import SolverAgentD, State
from training.environment import load_library, read_catalog, read_routes


class TestSolverActor159(TestCase):
    @classmethod
    def setUpClass(cls):
        dll = load_library()
        cls.catalog, cls.routes = read_catalog(dll), read_routes(dll)

    def model(self, seed=15911):
        return SolverAgentD(self.catalog, self.routes, seed)

    def state(self, valid=8):
        history = np.zeros((24, 32, 8, 2), np.float32)
        if valid:
            rate = np.linspace(.05, 1., 32*8).reshape(32, 8)
            history[:valid, :, :, 0] = np.log1p(rate)
            history[:valid, :, :, 1] = np.log1p(rate * .7)
        caps = np.column_stack(([24]*16 + [32]*16, [256]*9 + [424]*23))
        nodes = np.column_stack((self.catalog.nodes[:, 0]/25, caps/[32, 400], np.zeros((32, 2))))
        return State(history, valid, np.zeros((22, 32), np.float32), nodes.astype(np.float32),
                     np.zeros(104, np.float32),
                     (self.catalog.stages[:, [3, 4]]/[1, 100]).astype(np.float32), caps)

    def test_fresh_seed_and_same_training_inference_joint_density(self):
        model, same, other = self.model(), self.model(), self.model(15912)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), same.parameters())))
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(model.parameters(), other.parameters())))
        self.assertFalse(any(name in ("endpoint_logits", "coverage_logits") for name, _ in model.named_parameters()))
        states = [self.state(), self.state(0)]
        train_mean, value = model.train()(states)
        infer_mean, infer_value = model.eval()(states)
        torch.testing.assert_close(train_mean, infer_mean, rtol=0, atol=0)
        torch.testing.assert_close(value, infer_value, rtol=0, atol=0)
        self.assertEqual(tuple(train_mean.shape), (2, 726))
        self.assertEqual(tuple(value.shape), (2,))
        noise = torch.randn((2, 726), generator=torch.Generator().manual_seed(15913))
        raw = (train_mean + model.std*noise).detach()
        actual = model.log_prob(raw, train_mean)
        expected = torch.distributions.Normal(train_mean.double(), model.std.double()).log_prob(raw.double()).sum(-1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(model.log_prob(raw, infer_mean), actual, rtol=0, atol=0)
        torch.testing.assert_close((actual-expected).exp(), torch.ones(2, dtype=torch.float64))
        self.assertEqual(tuple(actual.shape), (2,))

    def test_score_gradient_treats_raw_sample_as_fixed_and_reaches_both_heads(self):
        model = self.model()
        means, _ = model([self.state(), self.state(0)])
        noise = torch.randn((2, 726), generator=torch.Generator().manual_seed(15914))
        # Even an accidentally attached sample must not cancel the score gradient.
        raw = means + model.std*noise
        objective = (model.log_prob(raw, means) * torch.tensor([1., -.7])).mean()
        expected = ((raw.detach().double()-means.detach().double()) / model.std.double().square()).float()
        observed = torch.autograd.grad(model.log_prob(raw, means).sum(), means, retain_graph=True)[0]
        torch.testing.assert_close(observed, expected)
        objective.backward()
        self.assertGreater(float(model.quantity159.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.location159.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.network159.src.weight.grad.abs().sum()), 0.)

    def test_critic_fitting_does_not_update_actor_encoder(self):
        model = self.model()
        _, value = model([self.state()])
        (value + 1).square().mean().backward()
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if not name.startswith("value159.")))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.value159.parameters()), 0.)

    def test_policy_responds_to_spatial_workload_resources_previous_and_paths(self):
        model, base = self.model(), self.state()
        moved = base.history.copy()
        moved[:base.valid, [0, 31]] = moved[:base.valid, [31, 0]]
        cpu = base.nodes.copy()
        cpu[0, 0] *= .5
        cpu[1, 3:] += 2.
        previous = base.previous.copy()
        previous[:, 7] = 1
        links = base.links.copy()
        links[:8] = 2.
        states = [base, replace(base, history=moved), replace(base, nodes=cpu),
                  replace(base, previous=previous), replace(base, links=links),
                  replace(base, work=base.work*1.5), self.state(0)]
        with torch.no_grad():
            means, _ = model(states)
        for i in range(1, len(states)):
            self.assertGreater(float((means[i, 22:]-means[0, 22:]).abs().max()), 1e-7,
                               f"state variant {i} did not affect location scores")
        # The spatial intervention preserved total arrival rates for each service.
        np.testing.assert_allclose(np.expm1(base.history[0, :, :, 0]).sum(0),
                                   np.expm1(moved[0, :, :, 0]).sum(0), rtol=1e-6)

    def test_demand_uses_last_eight_raw_rate_bins_current_work_and_cold_prior(self):
        model, warm, cold = self.model(), self.state(12), self.state(0)
        history = warm.history.copy()
        history[:4, :, :, 0] = np.log1p(100.)
        history[4:12, :, :, 0] = np.log1p(np.arange(1, 9)[None, :] / 32)
        warm = replace(warm, history=history, work=warm.work*1.25)
        result = model.demand([warm, cold])
        expected_warm = torch.arange(1., 9.)[model.service] * torch.from_numpy(warm.work[:, 0])
        expected_cold = model.nominal_rates159[model.service] * torch.from_numpy(cold.work[:, 0])
        torch.testing.assert_close(result, torch.stack((expected_warm, expected_cold)))
        self.assertFalse(result.requires_grad)
        padding = warm.history.copy()
        padding[warm.valid:] = np.nan
        cold_padding = cold.history.copy()
        cold_padding[:] = np.nan
        padded = [replace(warm, history=padding), replace(cold, history=cold_padding)]
        torch.testing.assert_close(model.demand(padded), result, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(model(padded)[0], model([warm, cold])[0], rtol=0, atol=0)

    def test_invalid_standard_deviation_or_history_is_rejected(self):
        for std in (0., -1., float("nan")):
            with self.assertRaises(ValueError):
                SolverAgentD(self.catalog, self.routes, 15911, quantity_std=std)
        with self.assertRaises(ValueError):
            self.model()([replace(self.state(), valid=25)])
