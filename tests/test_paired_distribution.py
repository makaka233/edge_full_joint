"""Small exhaustive checks are test-only; the deployed sampler never enumerates."""
import itertools
import json
import math
import unittest

import numpy as np
import torch

from agents.deployment.paired_distribution import (
    CATEGORY_BITS, PairGeometry, PositionRecord, counts_feasible,
    draw_positions, mixture_log_prob, replay_positions,
)


def legal_paths(geometry, counts=None):
    """Independent tiny reference over complete matrices, only for tests."""
    for categories in itertools.product(range(4), repeat=geometry.nodes):
        matrix = CATEGORY_BITS[list(categories)].T
        used = matrix.T @ geometry.needs
        if np.any(used > geometry.free):
            continue
        if counts is None or np.array_equal(matrix.sum(axis=1), counts):
            yield categories, matrix


def contextual_logits(parameter):
    def callback(node, partial, remaining):
        context = parameter.new_tensor((
            0.03 * node,
            0.11 * partial[1].sum() + 0.02 * remaining[0],
            -0.07 * partial[0].sum() + 0.04 * remaining[1],
            0.05 * (partial[0] * partial[1]).sum() - 0.02 * node,
        ))
        return parameter + context
    return callback


class PairedGeometryTests(unittest.TestCase):
    needs = np.array(((2, 1), (1, 2)), dtype=np.int64)
    capacities = ((3, 3), (2, 2), (2, 1), (1, 2), (0, 0))

    def test_three_inequalities_match_all_tiny_resource_assignments(self):
        # All 125 three-node type combinations, all 64 complete assignments.
        for types in itertools.product(range(5), repeat=3):
            geometry = PairGeometry(np.array([self.capacities[t] for t in types]),
                                    self.needs)
            possible = {tuple(matrix.sum(axis=1)) for _, matrix in legal_paths(geometry)}
            queries = np.array(list(itertools.product(range(4), repeat=2)))
            actual = geometry.feasible(queries)
            expected = np.array([tuple(counts) in possible for counts in queries])
            np.testing.assert_array_equal(actual, expected, err_msg=str(types))
            np.testing.assert_array_equal(
                geometry.count_mask(), expected.reshape(4, 4)[1:, 1:])

    def test_completion_mask_matches_all_extensions_of_every_feasible_prefix(self):
        geometry = PairGeometry(np.array(self.capacities[:4]), self.needs)
        for counts in itertools.product(range(1, 5), repeat=2):
            complete = list(legal_paths(geometry, counts))
            if not complete:
                continue
            for order in ((0, 1, 2, 3), (3, 1, 0, 2)):
                prefixes = {}
                for categories, _ in complete:
                    path = tuple(categories[node] for node in order)
                    for offset in range(4):
                        prefixes.setdefault(path[:offset], set()).add(path[offset])
                for prefix, expected_categories in prefixes.items():
                    used = (CATEGORY_BITS[list(prefix)].sum(axis=0) if prefix
                            else np.zeros(2, dtype=np.int64))
                    remaining = np.asarray(counts) - used
                    offset = len(prefix)
                    mask = geometry.category_mask(order[offset], remaining,
                                                  order[offset + 1:])
                    self.assertEqual(set(np.flatnonzero(mask)), expected_categories)

    def test_empty_suffix_and_nonpositive_residual_are_checked(self):
        geometry = PairGeometry(np.array(((3, 3),)), self.needs)
        np.testing.assert_array_equal(geometry.category_mask(0, (0, 0), []),
                                      (True, False, False, False))
        np.testing.assert_array_equal(geometry.category_mask(0, (1, 1), []),
                                      (False, False, False, True))
        self.assertFalse(bool(counts_feasible(np.array((-1, 0)), np.zeros(4, dtype=int))))
        self.assertTrue(bool(counts_feasible(np.array((0, 0)), np.zeros(4, dtype=int))))

    def test_joint_exchange_remains_available_when_each_single_row_is_locked(self):
        geometry = PairGeometry(np.array(((2, 2), (2, 2))), self.needs)
        paths = {categories for categories, _ in legal_paths(geometry, (1, 1))}
        self.assertEqual(paths, {(1, 2), (2, 1)})
        np.testing.assert_array_equal(geometry.category_mask(0, (1, 1), [1]),
                                      (False, True, True, False))

    def test_resources_require_exact_integers(self):
        with self.assertRaises(TypeError):
            PairGeometry(np.array(((3.0, 3.0),)), self.needs)
        with self.assertRaises(ValueError):
            PairGeometry(np.array(((-1, 3),)), self.needs)
        with self.assertRaises(ValueError):
            PairGeometry(np.array(((np.iinfo(np.int64).max, 3),)), self.needs)


class PairedDistributionTests(unittest.TestCase):
    def setUp(self):
        self.geometry = PairGeometry(
            np.array(((3, 3), (3, 3), (2, 2), (2, 1))),
            np.array(((2, 1), (1, 2))))
        self.parameter = torch.tensor((0.7, -0.2, 0.4, -0.6),
                                      dtype=torch.float64, requires_grad=True)
        self.callback = contextual_logits(self.parameter)
        self.order = (2, 0, 3, 1)
        self.counts = (2, 1)

    def test_path_probabilities_normalize_and_their_gradient_sums_to_zero(self):
        probabilities = []
        uniform_probabilities = []
        mixture_probabilities = []
        for categories, expected_matrix in legal_paths(self.geometry, self.counts):
            path = tuple(categories[node] for node in self.order)
            record = PositionRecord(self.counts, self.order, path)
            replay = replay_positions(self.geometry, record, self.callback)
            np.testing.assert_array_equal(replay.matrix, expected_matrix)
            probabilities.append(replay.policy_logp.exp())
            uniform_probabilities.append(math.exp(replay.uniform_logp))
            mixture_probabilities.append(
                mixture_log_prob(replay.policy_logp, replay.uniform_logp).exp())
        total = torch.stack(probabilities).sum()
        self.assertAlmostEqual(float(total.detach()), 1.0, places=12)
        self.assertAlmostEqual(sum(uniform_probabilities), 1.0, places=12)
        self.assertAlmostEqual(float(torch.stack(mixture_probabilities).sum().detach()),
                               1.0, places=12)
        gradient = torch.autograd.grad(total, self.parameter)[0]
        torch.testing.assert_close(gradient, torch.zeros_like(gradient),
                                   atol=2e-12, rtol=0)

    def test_draw_replay_and_json_round_trip_for_each_mixture(self):
        rng = np.random.default_rng(163001)
        components = set()
        for uniform_mix in (0.0, 0.5, 1.0):
            for _ in range(20):
                draw = draw_positions(self.geometry, self.counts, self.order,
                                      self.callback, rng, uniform_mix)
                record = json.loads(json.dumps(draw.record.to_dict()))
                replay = replay_positions(self.geometry, record, self.callback)
                np.testing.assert_array_equal(draw.matrix, replay.matrix)
                np.testing.assert_array_equal(draw.matrix.sum(axis=1), self.counts)
                self.assertTrue(np.all(draw.matrix.T @ self.geometry.needs
                                       <= self.geometry.free))
                self.assertAlmostEqual(draw.old_logp,
                                       float(replay.policy_logp.detach()), places=12)
                self.assertAlmostEqual(draw.uniform_logp, replay.uniform_logp, places=12)
                expected = ((1 - uniform_mix) * math.exp(draw.old_logp)
                            + uniform_mix * math.exp(draw.uniform_logp))
                self.assertAlmostEqual(math.exp(draw.behavior_logp), expected, places=12)
                components.add(draw.record.mixture_component)
        self.assertEqual(components, {"policy", "uniform"})

    def test_whole_path_importance_weights_recover_policy_gradient(self):
        direct_terms = []
        weighted_scores = []
        for categories, matrix in legal_paths(self.geometry, self.counts):
            path = tuple(categories[node] for node in self.order)
            replay = replay_positions(
                self.geometry, PositionRecord(self.counts, self.order, path), self.callback)
            logp = replay.policy_logp
            proposal = mixture_log_prob(logp.detach(), replay.uniform_logp, 0.5)
            weight = (logp.detach() - proposal).exp()
            self.assertLessEqual(float(weight), 2.0 + 1e-12)
            # A joint location cost, not just the fixed row counts.
            cost = float(matrix[0] @ np.array((0.2, 0.9, 0.4, 0.6))
                         + 0.7 * (matrix[0] * matrix[1]).sum())
            direct_terms.append(logp.exp() * cost)
            weighted_scores.append(proposal.exp() * weight * cost * logp)
        expected = torch.autograd.grad(torch.stack(direct_terms).sum(), self.parameter,
                                       retain_graph=True)[0]
        actual = torch.autograd.grad(torch.stack(weighted_scores).sum(), self.parameter)[0]
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=1e-12)

    def test_mixture_coin_is_once_for_the_entire_path(self):
        class FixedRandom:
            def __init__(self):
                self.calls = 0

            def random(self):
                self.calls += 1
                return 0.25 if self.calls == 1 else 0.73

        rng = FixedRandom()
        draw = draw_positions(self.geometry, self.counts, self.order,
                              self.callback, rng, uniform_mix=0.5)
        self.assertEqual(draw.record.mixture_component, "uniform")
        self.assertEqual(rng.calls, 1 + self.geometry.nodes)
        whole_mixture = math.log(0.5 * math.exp(draw.old_logp)
                                + 0.5 * math.exp(draw.uniform_logp))
        self.assertAlmostEqual(draw.behavior_logp, whole_mixture, places=12)
        partial = np.zeros((2, self.geometry.nodes), dtype=np.int8)
        remaining = np.array(self.counts)
        per_step_mixture = 0.0
        for offset, (node, category) in enumerate(zip(self.order, draw.record.categories)):
            mask = self.geometry.category_mask(node, remaining, self.order[offset + 1:])
            scores = self.callback(node, partial, tuple(remaining)).detach()
            probabilities = scores.masked_fill(~torch.tensor(mask), -torch.inf).softmax(0)
            per_step_mixture += math.log(0.5 * float(probabilities[category])
                                         + 0.5 / int(mask.sum()))
            partial[:, node] = CATEGORY_BITS[category]
            remaining -= CATEGORY_BITS[category]
        self.assertGreater(abs(per_step_mixture - draw.behavior_logp), 1e-6)

    def test_replay_log_probability_has_correct_finite_difference_gradient(self):
        draw = draw_positions(self.geometry, self.counts, self.order, self.callback,
                              np.random.default_rng(17))
        replay = replay_positions(self.geometry, draw.record, self.callback)
        actual = torch.autograd.grad(replay.policy_logp, self.parameter)[0].numpy()
        expected = np.empty(4)
        for index in range(4):
            positive = self.parameter.detach().clone()
            negative = self.parameter.detach().clone()
            positive[index] += 1e-5
            negative[index] -= 1e-5
            plus = replay_positions(self.geometry, draw.record,
                                    contextual_logits(positive)).policy_logp
            minus = replay_positions(self.geometry, draw.record,
                                     contextual_logits(negative)).policy_logp
            expected[index] = float((plus - minus) / 2e-5)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)

    def test_invalid_records_and_callbacks_stop_without_repair(self):
        invalid = PositionRecord(self.counts, self.order, (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            replay_positions(self.geometry, invalid, self.callback)
        with self.assertRaises(ValueError):
            draw_positions(self.geometry, (4, 4), self.order, self.callback,
                           np.random.default_rng(1))
        with self.assertRaises(ValueError):
            draw_positions(self.geometry, self.counts, (0, 0, 2, 3), self.callback,
                           np.random.default_rng(1))
        with self.assertRaises(FloatingPointError):
            draw_positions(self.geometry, self.counts, self.order,
                           lambda *_: torch.tensor((0.0, 1.0, float("nan"), 0.0)),
                           np.random.default_rng(1))

    def test_full_size_mask_and_sampling_need_no_simulator(self):
        free = np.array([(24, 256)] * 9 + [(32, 384)] * 3 + [(24, 384)] * 4
                        + [(24, 424)] * 8 + [(24, 640)] * 4 + [(36, 640)]
                        + [(40, 640)] * 3, dtype=np.int64)
        geometry = PairGeometry(free, np.array(((22, 24), (8, 328))))
        self.assertEqual(geometry.allowed.shape, (32, 4))
        self.assertEqual(geometry.count_mask().shape, (32, 32))
        rng = np.random.default_rng(163032)
        draw = draw_positions(geometry, (8, 7), rng.permutation(32),
                              lambda *_: torch.zeros(4, dtype=torch.float64), rng,
                              uniform_mix=0.5)
        np.testing.assert_array_equal(draw.matrix.sum(axis=1), (8, 7))
        self.assertTrue(np.all(draw.matrix.T @ geometry.needs <= geometry.free))


if __name__ == "__main__":
    unittest.main()
