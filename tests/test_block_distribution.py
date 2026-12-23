"""Synthetic block-action tests: no simulation, model loading or training."""
import math
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.distribution import block_certificate, block_sample


class SyntheticPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(15601)
        self.endpoint_logits = torch.nn.Parameter(torch.randn(2, 22, 32))
        self.gate = torch.nn.Parameter(torch.linspace(-.8, .7, 16))
        self.rank = torch.nn.Parameter(torch.linspace(-.7, .5, 32))
        self.caps = np.repeat(np.array([[3, 10], [5, 20], [7, 30], [9, 40]]), 8, axis=0)
        self.need = np.ones((22, 2), dtype=np.int64)

    def forward(self, states):
        n = len(states)
        return self.gate.expand(n, -1), self.rank.expand(n, -1), self.rank.new_zeros(n)


class BlockDistributionTests(TestCase):
    def test_certificate_covers_every_gate_combination(self):
        base = np.eye(22, 32, dtype=np.uint8)
        alternate = base.copy()
        alternate[:, :22] = alternate[:, :22].reshape(22, 11, 2)[:, :, ::-1].reshape(22, 22)
        alternate[0, 22:] = 1
        endpoints = np.stack((base, alternate))
        need = np.ones((22, 2), dtype=np.int64)
        caps = np.ones((32, 2), dtype=np.int64)
        before = endpoints.tobytes()
        result = block_certificate(endpoints, need, caps)
        self.assertTrue(result["legal"])
        self.assertEqual(before, endpoints.tobytes())
        # Exhaust all 2^16 gates in small batches, independently of the certificate.
        for start in range(0, 65536, 256):
            gates = ((np.arange(start, start+256)[:, None] >> np.arange(16)) & 1).astype(bool)
            matrices = np.where(np.repeat(gates, 2, axis=1)[:, None], alternate, base)
            self.assertTrue((matrices.sum(2) >= 1).all())
            self.assertTrue(((matrices.transpose(0, 2, 1).astype(np.int64) @ need) <= caps).all())

    def test_individually_legal_endpoints_can_fail_joint_coverage(self):
        a = np.eye(22, 32, dtype=np.uint8)
        b = a.copy()
        b[0, 0], b[0, 2] = 0, 1
        result = block_certificate(np.stack((a, b)), np.ones((22, 2), int), np.full((32, 2), 3))
        self.assertFalse(result["legal"])
        self.assertEqual(result["missing_stages"], [0])
        self.assertEqual(result["resource_violations"], [])
        b[0, 0] = 1
        result = block_certificate(np.stack((a, b)), np.ones((22, 2), int), np.ones((32, 2), int))
        self.assertFalse(result["legal"])
        self.assertTrue(result["resource_violations"])

    def test_output_is_exact_one_draw_with_keywise_batch_independence(self):
        model = SyntheticPolicy()
        states = [SimpleNamespace(caps=model.caps[np.roll(np.arange(32), i)]) for i in (5, 13)]
        actions, d = block_sample(model, states, [[156, 1], [156, 2]])
        for lane in range(2):
            single, one = block_sample(model, states[lane:lane+1], [[156, lane+1]])
            np.testing.assert_array_equal(actions[lane].action, single[0].action)
            torch.testing.assert_close(d.logp[lane], one.logp[0])
            np.testing.assert_array_equal(d.canon_matrix[lane].numpy(),
                                          actions[lane].action[:, d.slot_to_node[lane].numpy()])
            np.testing.assert_array_equal(model.caps, states[lane].caps[d.slot_to_node[lane].numpy()])
            self.assertFalse(actions[lane].action.flags.writeable)
            self.assertEqual(actions[lane].action.dtype, np.uint8)
        # Illegal outputs are retained; a sampler must never repair or retry them.
        with torch.no_grad():
            model.endpoint_logits.fill_(100.)
        full, _ = block_sample(model, states[:1], [[9]], frozen=True)
        self.assertTrue((full[0].action == 1).all())

    def test_path_probability_and_gradients(self):
        model = SyntheticPolicy()
        with torch.no_grad():
            model.endpoint_logits.zero_()
            model.gate.zero_()
            model.rank.zero_()
        state = SimpleNamespace(caps=model.caps)
        _, d = block_sample(model, [state], [[11]])
        expected = -(2*22*32+16)*math.log(2)-4*math.lgamma(9)
        self.assertAlmostEqual(d.logp.item(), expected, places=3)
        d.logp.sum().backward()
        torch.testing.assert_close(model.endpoint_logits.grad, d.bits[0].float()-.5)
        torch.testing.assert_close(model.gate.grad, d.gates[0].float()-.5)
        self.assertGreater(model.rank.grad.abs().sum().item(), 0.)
        _, frozen = block_sample(model, [state], [[11]], frozen=True)
        self.assertTrue(frozen.bits.all())  # Explicit threshold tie is >= 0.
        self.assertEqual(frozen.endpoint_logp_per_bit.count_nonzero(), 0)
        self.assertAlmostEqual(frozen.logp.item(), -16*math.log(2)-4*math.lgamma(9), places=5)
        torch.testing.assert_close(frozen.gates, d.gates)
        torch.testing.assert_close(frozen.slot_to_node, d.slot_to_node)

    def test_wrong_quota_multiset_and_nonbinary_certificate_are_rejected(self):
        model = SyntheticPolicy()
        bad = model.caps.copy()
        bad[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "multiset"):
            block_sample(model, [SimpleNamespace(caps=bad)], [[1]])
        with self.assertRaisesRegex(ValueError, "binary"):
            block_certificate(np.full((2, 22, 32), 2), model.need, model.caps)
