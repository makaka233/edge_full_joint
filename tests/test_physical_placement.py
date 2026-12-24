"""Physical position policy tests; no solver, native step, or saved weights."""
from dataclasses import replace
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.actor import PhysicalPlacement, State
from training.environment import load_library, read_catalog, read_routes


class TestPhysicalPlacement(TestCase):
    @classmethod
    def setUpClass(cls):
        dll = load_library()
        cls.catalog, cls.routes = read_catalog(dll), read_routes(dll)

    def model(self):
        torch.manual_seed(16021)
        return PhysicalPlacement(self.catalog, self.routes)

    def state(self, valid=8):
        history = np.zeros((24, 32, 8, 2), np.float32)
        if valid:
            rate = np.linspace(.02, 1., 256).reshape(32, 8)
            history[:valid, :, :, 0] = np.log1p(rate)
            history[:valid, :, :, 1] = np.log1p(rate*.4)
        caps = np.column_stack(([24]*16+[32]*16, [424]*32))
        nodes = np.column_stack((self.catalog.nodes[:, 0]/25, caps/[32, 400], np.zeros((32, 2))))
        return State(history, valid, np.zeros((22, 32), np.float32), nodes.astype(np.float32),
                     np.zeros(104, np.float32), (self.catalog.stages[:, [3, 4]]/[1, 100]).astype(np.float32), caps)

    def test_same_law_all_hosts_and_gradients_through_actual_prefix(self):
        model = self.model()
        states, counts = [self.state(), self.state(0)], torch.full((2, 22), 2)
        prefix = torch.eye(22, 32)[None].repeat(2, 1, 1).requires_grad_()
        original = prefix.detach().clone()
        context = model.train()(states, counts)
        scores = model.logits(context, torch.tensor([4, 7]), prefix)
        self.assertEqual(tuple(scores.shape), (2, 32))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(torch.isfinite(scores[0, 4]))
        evaluated = model.eval().logits(model(states, counts), torch.tensor([4, 7]), prefix)
        torch.testing.assert_close(scores, evaluated, rtol=0, atol=0)
        scores.log_softmax(-1)[:, 3].sum().backward()
        self.assertTrue(torch.isfinite(prefix.grad).all())
        self.assertGreater(float(prefix.grad.abs().sum()), 0.)
        self.assertGreater(float(model.score[-1].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.network.src.weight.grad.abs().sum()), 0.)
        torch.testing.assert_close(prefix.detach(), original, rtol=0, atol=0)

    def test_location_preferences_respond_to_spatial_cpu_link_and_count_inputs(self):
        model, base = self.model(), self.state()
        spatial = base.history.copy()
        spatial[:base.valid, [0, 31]] = spatial[:base.valid, [31, 0]]
        nodes = base.nodes.copy()
        nodes[7, 0] *= .5
        nodes[8, 3:] = 2.
        links = base.links.copy()
        links[:10] = 2.
        previous = base.previous.copy()
        previous[1, 6] = 1.
        states = [base, replace(base, history=spatial), replace(base, nodes=nodes),
                  replace(base, links=links), replace(base, previous=previous), base]
        counts = torch.full((6, 22), 2)
        counts[-1, 1] = 4
        with torch.no_grad():
            scores = model.logits(model(states, counts), torch.ones(6, dtype=torch.long), torch.zeros(6, 22, 32))
        for i in range(1, len(states)):
            self.assertGreater(float((scores[i]-scores[0]).abs().max()), 1e-7, f"input variant {i} ignored")
        np.testing.assert_allclose(np.expm1(base.history[0, :, :, 0]).sum(0),
                                   np.expm1(spatial[0, :, :, 0]).sum(0), rtol=1e-6)

    def test_chain_direction_and_other_services_use_actual_physical_prefix(self):
        model = self.model()
        states, counts = [self.state()]*4, torch.full((4, 22), 2)
        prefix = torch.zeros(4, 22, 32)
        prefix[1, 0, 0] = 1.
        prefix[2, 0, 31] = 1.
        prefix[3, 5, 12] = 1.
        with torch.no_grad():
            scores = model.logits(model(states, counts), torch.ones(4, dtype=torch.long), prefix)
        for left, right in ((0, 1), (1, 2), (0, 3)):
            self.assertGreater(float((scores[left]-scores[right]).abs().max()), 1e-7)

    def test_recent_history_padding_and_cold_missing_demand(self):
        model, warm, cold = self.model(), self.state(12), self.state(0)
        history = warm.history.copy()
        history[:4] = 100.
        history[12:] = np.nan
        missing = cold.history.copy()
        missing[:] = np.nan
        states = [warm, replace(warm, history=history), cold, replace(cold, history=missing)]
        with torch.no_grad():
            context = model(states, torch.ones(4, 22))
            scores = model.logits(context, torch.ones(4, dtype=torch.long), torch.zeros(4, 22, 32))
            reference = model([warm, warm, cold, cold], torch.ones(4, 22))
            expected = model.logits(reference, torch.ones(4, dtype=torch.long), torch.zeros(4, 22, 32))
        # Compare the same SIMD lane before and after replacing unused padding.
        torch.testing.assert_close(scores, expected, rtol=0, atol=0)
        torch.testing.assert_close(context["demand"][2:], torch.zeros(2, 22))

    def test_incomplete_plan_and_nonbinary_prefix_are_rejected(self):
        model, states = self.model(), [self.state()]
        for count in (0., 1.5, 33.):
            with self.assertRaises(ValueError):
                model(states, torch.full((1, 22), count))
        context = model(states, torch.ones(1, 22))
        with self.assertRaises(ValueError):
            model.logits(context, torch.tensor([0]), torch.full((1, 22, 32), .5))
