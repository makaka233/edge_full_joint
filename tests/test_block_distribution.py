"""Synthetic block-action tests: no simulation, model loading or training."""
import math
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from agents.deployment.distribution import block_certificate, block_sample
from agents.deployment.actor import BlockAgentD


class SyntheticPolicy(torch.nn.Module):
    def __init__(self, *, coverage=False):
        super().__init__()
        torch.manual_seed(15601)
        self.endpoint_logits = torch.nn.Parameter(torch.randn(2, 22, 32))
        self.gate = torch.nn.Parameter(torch.linspace(-.8, .7, 16))
        self.rank = torch.nn.Parameter(torch.linspace(-.7, .5, 32))
        self.caps = np.repeat(np.array([[3, 10], [5, 20], [7, 30], [9, 40]]), 8, axis=0)
        self.need = np.ones((22, 2), dtype=np.int64)
        if coverage:
            self.coverage_logits = torch.nn.Parameter(torch.randn(22, 32) * .25)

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

    def test_coverage_augmented_probability_and_raw_bit_gradients(self):
        model = SyntheticPolicy(coverage=True)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        state = SimpleNamespace(caps=model.caps)
        _, d = block_sample(model, [state], [[157, 11]])
        expected = -(2*22*32+16)*math.log(2)-4*math.lgamma(9)-22*math.log(32)
        self.assertAlmostEqual(d.logp.item(), expected, places=3)
        base = torch.nn.functional.one_hot(d.coverage, 32).bool()
        self.assertTrue(torch.equal(d.bits, d.optional_bits | base[:, None]))
        self.assertTrue(torch.equal(d.rawbit, d.optional_bits))
        self.assertTrue((d.bits != d.optional_bits).any())
        d.logp.sum().backward()
        torch.testing.assert_close(model.endpoint_logits.grad, d.optional_bits[0].float()-.5)
        torch.testing.assert_close(model.coverage_logits.grad, base[0].float()-1/32)
        torch.testing.assert_close(model.gate.grad, d.gates[0].float()-.5)
        self.assertGreater(model.rank.grad.abs().sum().item(), 0.)
        # The trace has redundant latent outcomes when base OR optional is one.
        # Its log probability is deliberately not the final matrix marginal.
        categorical = torch.distributions.Categorical(logits=model.coverage_logits)
        torch.testing.assert_close(d.coverage_logp[0], categorical.log_prob(d.coverage[0]).double())

    def test_shared_base_guarantees_coverage_without_resource_repair(self):
        model = SyntheticPolicy(coverage=True)
        state = SimpleNamespace(caps=model.caps)
        _, d = block_sample(model, [state] * 8, [[157, j] for j in range(8)])
        base = torch.nn.functional.one_hot(d.coverage, 32).bool()
        self.assertTrue((d.bits | base[:, None]).equal(d.bits))
        self.assertTrue((d.matrices.sum(2) >= 1).all())
        for endpoints in d.bits:
            certificate = block_certificate(endpoints, model.need, model.caps)
            self.assertEqual(certificate["missing_stages"], [])
        # Every one of all 32 slots can be the atomic base. Oversubscription is
        # retained verbatim, not hidden by a resource mask or placement repair.
        with torch.no_grad():
            model.endpoint_logits.fill_(-100.)
            for slot in range(32):
                model.coverage_logits.zero_()
                model.coverage_logits[:, slot] = 1.
                actions, one = block_sample(model, [state], [[157, 1]], frozen=True)
                self.assertTrue((one.coverage == slot).all())
                self.assertTrue((one.canon_matrix.sum(2) == 1).all())
                physical = int(one.slot_to_node[0, slot])
                self.assertTrue((actions[0].action[:, physical] == 1).all())
                self.assertEqual(int(actions[0].action.sum()), 22)
                self.assertFalse(block_certificate(one.bits[0], model.need, model.caps)["legal"])

    def test_coverage_keys_frozen_draws_and_legacy_stream_are_stable(self):
        legacy = SyntheticPolicy()
        model = SyntheticPolicy(coverage=True)
        states = [SimpleNamespace(caps=model.caps[np.roll(np.arange(32), i)]) for i in (5, 13)]
        keys = [[157, 4], [157, 9]]
        actions, joint = block_sample(model, states, keys)
        _, old = block_sample(legacy, states, keys)
        self.assertIsNone(old.coverage)
        self.assertIsNone(old.coverage_logp)
        self.assertIsNone(old.optional_bits)
        torch.testing.assert_close(old.rawbit, old.bits)
        torch.testing.assert_close(joint.optional_bits, old.bits)
        torch.testing.assert_close(joint.gates, old.gates)
        torch.testing.assert_close(joint.slot_to_node, old.slot_to_node)
        for lane in range(2):
            one_action, one = block_sample(model, states[lane:lane+1], keys[lane:lane+1])
            np.testing.assert_array_equal(actions[lane].action, one_action[0].action)
            torch.testing.assert_close(joint.coverage[lane], one.coverage[0])
            torch.testing.assert_close(joint.logp[lane], one.logp[0])
        with torch.no_grad():
            model.coverage_logits.zero_()
            model.endpoint_logits.zero_()
        _, train = block_sample(model, states, keys)
        _, frozen = block_sample(model, states, keys, frozen=True)
        self.assertTrue((frozen.coverage == 0).all())  # Explicit first-slot tie.
        self.assertTrue(frozen.optional_bits.all())  # Explicit >= 0 tie.
        self.assertEqual(frozen.coverage_logp.count_nonzero(), 0)
        self.assertEqual(frozen.endpoint_logp_per_bit.count_nonzero(), 0)
        torch.testing.assert_close(train.gates, frozen.gates)
        torch.testing.assert_close(train.slot_to_node, frozen.slot_to_node)
        torch.testing.assert_close(frozen.logp, frozen.gate_logp.sum(1)+frozen.rank_logp)

    def test_nonuniform_coverage_trace_likelihood(self):
        model = SyntheticPolicy(coverage=True)
        state = SimpleNamespace(caps=model.caps)
        _, d = block_sample(model, [state], [[157, 31]])
        cat = torch.distributions.Categorical(logits=model.coverage_logits.double())
        bits = torch.distributions.Bernoulli(logits=model.endpoint_logits)
        gates = torch.distributions.Bernoulli(logits=model.gate)
        expected = (cat.log_prob(d.coverage[0]).sum()
                    + bits.log_prob(d.optional_bits[0].float()).sum()
                    + gates.log_prob(d.gates[0].float()).sum() + d.rank_logp[0])
        torch.testing.assert_close(d.logp[0], expected)
        # Reconstruct separate uniform draws to audit independence and key
        # consumption; this is an RNG check, not an extra deployment proposal.
        rng = np.random.default_rng([157, 31])
        optional_u = rng.random((2, 22, 32))
        rng.random(16)
        rng.random(32)
        base_u = rng.random((22, 32))
        expected_base = (model.coverage_logits.detach().double().log_softmax(-1).numpy()
                         - np.log(-np.log(base_u))).argmax(-1)
        np.testing.assert_array_equal(d.coverage[0].numpy(), expected_base)
        np.testing.assert_array_equal(d.optional_bits[0].numpy(),
                                      optional_u < model.endpoint_logits.detach().sigmoid().numpy())

    def test_invalid_coverage_logits_fail_before_sampling(self):
        model = SyntheticPolicy(coverage=True)
        state = SimpleNamespace(caps=model.caps)
        with torch.no_grad():
            model.coverage_logits[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "coverage logits"):
            block_sample(model, [state], [[157]])
        model.coverage_logits = torch.nn.Parameter(torch.zeros(22, 31))
        with self.assertRaisesRegex(ValueError, "coverage logits"):
            block_sample(model, [state], [[157]])

    def test_actor_coverage_switch_preserves_legacy_initialization(self):
        stages = np.ones((22, 8), dtype=float)
        stages[:, 0] = np.arange(22) % 8
        catalog = SimpleNamespace(stages=stages, links=np.ones((104, 3)))
        routes = np.zeros((32, 32, 104))
        caps = np.full((32, 2), 100)
        default = BlockAgentD(catalog, routes, caps, 157, dim=4)
        explicit = BlockAgentD(catalog, routes, caps, 157, dim=4, coverage=False)
        self.assertFalse(hasattr(default, "coverage_logits"))
        self.assertEqual(default.state_dict().keys(), explicit.state_dict().keys())
        for name, tensor in default.state_dict().items():
            torch.testing.assert_close(tensor, explicit.state_dict()[name], rtol=0, atol=0)
        covered = BlockAgentD(catalog, routes, caps, 157, dim=4, coverage=True)
        repeated = BlockAgentD(catalog, routes, caps, 157, dim=4, coverage=True)
        self.assertEqual(covered.coverage_logits.shape, (22, 32))
        self.assertTrue((covered.coverage_logits < 0).any())
        self.assertTrue((covered.coverage_logits > 0).any())
        for name, tensor in covered.state_dict().items():
            torch.testing.assert_close(tensor, repeated.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(default.endpoint_logits, covered.endpoint_logits, rtol=0, atol=0)
