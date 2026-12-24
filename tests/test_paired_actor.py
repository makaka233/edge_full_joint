"""Fresh actor contracts on the native catalog, with no simulation steps."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.actor import State
from agents.deployment.paired_actor import PairedAgentD
from training.environment import Environment, load_library, read_catalog, read_routes


class PairedActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.dll = load_library()
        cls.catalog, cls.routes = read_catalog(cls.dll), read_routes(cls.dll)
        cls.environment_seed = 163410001
        with patch.object(Environment, "step", side_effect=AssertionError("physical step forbidden")):
            with Environment(cls.dll, cls.environment_seed, 168, occupancy=True) as env:
                obs, valid = env.observe()
                cls.frame = env.resources()
                cls.observation, cls.valid = obs, valid
                cls.state = State.read(obs, valid, cls.frame)
                assert env.report().time == 0

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.enterContext(patch.object(Environment, "step",
                                      side_effect=AssertionError("physical step forbidden")))
        self.model = PairedAgentD(self.catalog, self.routes, seed=163991, dim=16)
        self.key = [163, self.environment_seed, 0, 11]

    def assert_trace_equal(self, left, right):
        self.assertEqual(len(left), len(right))
        for first, second in zip(left, right):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                if isinstance(first[key], np.ndarray):
                    np.testing.assert_array_equal(first[key], second[key])
                else:
                    self.assertEqual(first[key], second[key])

    def test_multiple_random_deployments_native_validate_without_time_advance(self):
        layouts = []
        for environment_seed in (self.environment_seed, self.environment_seed + 1):
            with Environment(self.dll, environment_seed, 168, occupancy=True) as env:
                obs, valid = env.observe()
                state = State.read(obs, valid, env.resources())
                before, before_audit = env.report(), env.audit()
                for draw in range(4):
                    deployment = self.model.generate(state, [163, environment_seed, 0, draw])
                    layout = deployment.action
                    self.assertEqual(layout.shape, (22, 32))
                    self.assertEqual(layout.dtype, np.uint8)
                    self.assertTrue(layout.flags.c_contiguous)
                    self.assertTrue(np.isin(layout, (0, 1)).all())
                    self.assertTrue((layout.sum(axis=1) >= 1).all())
                    self.assertTrue((layout.T @ self.model.need.numpy() <= state.caps).all())
                    original = layout.tobytes()
                    env.validate_layout(layout)
                    self.assertEqual(layout.tobytes(), original)
                    self.assertEqual(env.report(), before)
                    self.assertEqual(env.audit(), before_audit)
                    layouts.append(original)
                self.assertEqual(env.report().time, 0)
        self.assertGreater(len(set(layouts)), 1)

    def test_all_57_records_replay_the_actual_log_probability(self):
        deployment = self.model.generate(self.state, self.key)
        self.assertEqual(len(deployment.trace), 57)
        self.assertEqual([record["kind"] for record in deployment.trace[:22]], ["cover"] * 22)
        self.assertEqual([record["kind"] for record in deployment.trace[22:55]],
                         ["pair", "count", "place"] * 11)
        self.assertEqual([record["kind"] for record in deployment.trace[55:]],
                         ["pair", "terminal_place"])
        stages = [stage for record in deployment.trace if record["kind"] == "count"
                  for stage in record["pair"]]
        self.assertEqual(sorted(stages), list(range(22)))
        values = []
        for index, record in enumerate(deployment.trace):
            replay = self.model.score(self.state, record)
            self.assertEqual(replay.shape, torch.Size([]))
            self.assertTrue(bool(torch.isfinite(replay)))
            self.assertTrue(replay.requires_grad)
            self.assertAlmostEqual(float(replay.detach()), record["old_logp"], places=9,
                                   msg=f"record {index}: {record['kind']}")
            self.assertLessEqual(record["old_logp"], 1e-10)
            self.assertLessEqual(record["uniform_logp"], 1e-10)
            values.append(float(replay.detach()))
        self.assertAlmostEqual(sum(values), deployment.logp, places=8)

    def test_terminal_position_intervention_preserves_all_22_counts(self):
        original = self.model.generate(self.state, self.key)
        first = self.model.generate(self.state, self.key, intervention=(56, 731))
        second = self.model.generate(self.state, self.key, intervention=(56, 732))
        pair = original.trace[56]["pair"]
        unchanged = [stage for stage in range(22) if stage not in pair]
        for intervention in (first, second):
            self.assert_trace_equal(original.trace[:56], intervention.trace[:56])
            self.assertEqual(intervention.trace[56]["pair"], pair)
            np.testing.assert_array_equal(intervention.action.sum(axis=1),
                                          original.action.sum(axis=1))
            np.testing.assert_array_equal(intervention.action[unchanged],
                                          original.action[unchanged])
            self.assertAlmostEqual(float(self.model.score(self.state, intervention.trace[56]).detach()),
                                   intervention.trace[56]["old_logp"], places=9)
        with Environment(self.dll, self.environment_seed, 168, occupancy=True) as env:
            for deployment in (original, first, second):
                env.validate_layout(deployment.action)
            self.assertEqual(env.report().time, 0)

    def test_continuation_seed_changes_only_neural_draws_after_the_probe(self):
        baseline = self.model.generate(self.state, self.key)
        target, probe_seed = 23, 831
        first = self.model.generate(self.state, self.key,
                                    intervention=(target, probe_seed), continuation_seed=9101)
        second = self.model.generate(self.state, self.key,
                                     intervention=(target, probe_seed), continuation_seed=9102)
        repeated = self.model.generate(self.state, self.key,
                                       intervention=(target, probe_seed), continuation_seed=9101)
        self.assert_trace_equal(baseline.trace[:target], first.trace[:target])
        self.assert_trace_equal(first.trace[:target + 1], second.trace[:target + 1])
        self.assert_trace_equal(first.trace, repeated.trace)
        np.testing.assert_array_equal(first.action, repeated.action)
        self.assertFalse(np.array_equal(first.action, second.action))
        for left, right in zip(first.trace, second.trace):
            if "node_order" in left:
                self.assertEqual(left["node_order"], right["node_order"])
        # No intervention means that the extra seed has no effect.
        no_probe = self.model.generate(self.state, self.key, continuation_seed=9101)
        self.assert_trace_equal(baseline.trace, no_probe.trace)
        np.testing.assert_array_equal(baseline.action, no_probe.action)

    def test_terminal_place_has_no_neural_continuation_to_change(self):
        first = self.model.generate(self.state, self.key,
                                    intervention=(56, 832), continuation_seed=9201)
        second = self.model.generate(self.state, self.key,
                                     intervention=(56, 832), continuation_seed=9202)
        self.assert_trace_equal(first.trace, second.trace)
        np.testing.assert_array_equal(first.action, second.action)

    def test_seed_reproducibility_and_distinct_fresh_initialization(self):
        identical = PairedAgentD(self.catalog, self.routes, seed=163991, dim=16)
        different = PairedAgentD(self.catalog, self.routes, seed=163992, dim=16)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, identical.state_dict()[key], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(left, right) for left, right
                            in zip(self.model.parameters(), different.parameters())))
        first = self.model.generate(self.state, self.key)
        second = identical.generate(self.state, self.key)
        np.testing.assert_array_equal(first.action, second.action)
        self.assertEqual(first.logp, second.logp)
        self.assert_trace_equal(first.trace, second.trace)
        other_key = self.model.generate(self.state, self.key[:-1] + [12])
        self.assertFalse(np.array_equal(first.action, other_key.action))
        other_seed = different.generate(self.state, self.key)
        self.assertFalse(np.array_equal(first.action, other_seed.action))
        public = self.model.act(self.observation, self.valid, self.frame, self.key)
        np.testing.assert_array_equal(first.action, public.action)

    def test_full_width_eval_and_training_paths_are_the_same_policy(self):
        model = PairedAgentD(self.catalog, self.routes, seed=163993, dim=64)
        training = model.train().generate(self.state, self.key)
        evaluation = model.eval().generate(self.state, self.key)
        np.testing.assert_array_equal(training.action, evaluation.action)
        self.assert_trace_equal(training.trace, evaluation.trace)
        for record in evaluation.trace:
            replay = model.score(self.state, record)
            self.assertTrue(bool(torch.isfinite(replay)))
            self.assertAlmostEqual(float(replay.detach()), record["old_logp"], places=9)
        with Environment(self.dll, self.environment_seed, 168, occupancy=True) as env:
            env.validate_layout(evaluation.action)
            self.assertEqual(env.report().time, 0)

    def test_nonfinite_actor_output_stops_before_any_deployment_is_returned(self):
        with torch.no_grad():
            self.model.position.cover[-1].bias.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            self.model.generate(self.state, self.key)

    def test_each_head_has_its_own_graph_parameters_and_score_gradient(self):
        modules = {name: getattr(self.model, name) for name in ("pair", "quantity", "position", "flow")}
        identities = {name: {id(parameter) for parameter in module.parameters()}
                      for name, module in modules.items()}
        for first, first_ids in identities.items():
            for second, second_ids in identities.items():
                if first != second:
                    self.assertFalse(first_ids & second_ids)
        deployment = self.model.generate(self.state, self.key)
        for kind, owner in (("pair", "pair"), ("count", "quantity"),
                            ("cover", "position"), ("place", "position")):
            record = next(record for record in deployment.trace
                          if record["kind"] == kind and record["old_logp"] < -1e-5)
            self.model.zero_grad(set_to_none=True)
            (-self.model.score(self.state, record)).backward()
            for name, module in modules.items():
                gradients = [parameter.grad for parameter in module.parameters()]
                if name != owner:
                    self.assertTrue(all(gradient is None for gradient in gradients),
                                    msg=f"{kind} leaked to {name}")
                else:
                    present = [gradient for gradient in gradients if gradient is not None]
                    self.assertTrue(present)
                    self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in present))
                    self.assertGreater(sum(float(gradient.abs().sum()) for gradient in present), 0)
                    encoder = modules[owner].encoder
                    self.assertGreater(sum(float(parameter.grad.abs().sum()) for parameter in encoder.parameters()
                                           if parameter.grad is not None), 0)

    def test_graph_can_read_every_stage_node_and_directed_link(self):
        matrix = np.zeros((22, 32), dtype=np.uint8)
        predictions = torch.zeros(22, 32, 21)
        pair = [0, 1]
        with torch.no_grad():
            baseline = self.model.quantity(self.state, matrix, predictions, pair)
            for stage in range(22):
                work = self.state.work.copy()
                work[stage] += (0.5, 0.3)
                changed = self.model.quantity(replace(self.state, work=work), matrix, predictions, pair)
                self.assertGreater(float((changed - baseline).abs().max()), 1e-8,
                                   msg=f"unread stage {stage}")
            for node in range(32):
                nodes = self.state.nodes.copy()
                nodes[node, 0] += 0.5
                changed = self.model.quantity(replace(self.state, nodes=nodes), matrix, predictions, pair)
                self.assertGreater(float((changed - baseline).abs().max()), 1e-8,
                                   msg=f"unread physical node {node}")
            for link in range(104):
                links = self.state.links.copy()
                links[link] += 2.0
                changed = self.model.quantity(replace(self.state, links=links), matrix, predictions, pair)
                self.assertGreater(float((changed - baseline).abs().max()), 1e-8,
                                   msg=f"unread directed link {link}")

    def test_previous_deployment_is_a_separate_observed_edge_feature(self):
        deployment = self.model.generate(self.state, self.key)
        matrix = deployment.trace[24]["matrix"]
        predictions = torch.zeros(22, 32, 21)
        observed = replace(self.state, previous=deployment.action.astype(np.float32))
        with torch.no_grad():
            before = self.model.position.coverage(
                self.model.position.encoder(self.state, matrix, predictions), 0)
            after = self.model.position.coverage(
                self.model.position.encoder(observed, matrix, predictions), 0)
        self.assertGreater(float((before - after).abs().max()), 1e-8)
        self.assertEqual(self.model.position.encoder.edge.in_features, 7)

    def test_prediction_interaction_survives_zero_row_and_column_marginals(self):
        matrix = np.zeros((22, 32), dtype=np.uint8)
        baseline = torch.zeros(22, 32, 21)
        interaction = baseline.clone()
        interaction[0, 0, 0] = 2.0
        interaction[0, 1, 0] = -2.0
        interaction[1, 0, 0] = -2.0
        interaction[1, 1, 0] = 2.0
        torch.testing.assert_close(interaction.sum(0), baseline.sum(0), rtol=0, atol=0)
        torch.testing.assert_close(interaction.sum(1), baseline.sum(1), rtol=0, atol=0)
        encoder = self.model.position.encoder
        # Isolate the direct relation input.  The marginal token channel is
        # disabled only inside this test, eliminating floating-point leakage.
        with torch.no_grad():
            encoder.forecast.weight.zero_()
            encoder.forecast.bias.zero_()
            before = torch.cat(encoder(self.state, matrix, baseline))
            after = torch.cat(encoder(self.state, matrix, interaction))
        self.assertGreater(float((before - after).abs().max()), 1e-7)
        self.model.zero_grad(set_to_none=True)
        stages, nodes = encoder(self.state, matrix, interaction)
        (stages[0, 0] + nodes[0, 1]).backward()
        for projection in (encoder.forecast_forward, encoder.forecast_reverse):
            self.assertIsNotNone(projection.weight.grad)
            self.assertTrue(bool(torch.isfinite(projection.weight.grad).all()))
            self.assertGreater(float(projection.weight.grad.abs().sum()), 0)

    def test_position_callback_observes_partial_rows_and_future_node_identity(self):
        deployment = self.model.generate(self.state, self.key)
        record = deployment.trace[24]
        matrix, pair = record["matrix"], record["pair"]
        with torch.no_grad():
            context = self.model.position.encoder(self.state, matrix,
                                                   self.model.predictions(self.state, matrix))
            # The current node, remaining counts, and partial rows are equal.
            # Only which unused nodes remain in the processing order changes.
            first_order = list(range(1, 9)) + [0] + list(range(9, 32))
            second_order = [1, 2] + list(range(9, 15)) + [0] + list(range(3, 9)) + list(range(15, 32))
            allowed = np.ones((32, 4), dtype=bool)
            partial = np.zeros((2, 32), dtype=np.int8)
            partial[0, 1], partial[1, 2] = 1, 1
            first = self.model.position.callback(context, pair, (2, 2), first_order, allowed)
            second = self.model.position.callback(context, pair, (2, 2), second_order, allowed)
            initial = first(0, partial, (1, 1))
            altered_future = second(0, partial, (1, 1))
            self.assertGreater(float((initial - altered_future).abs().max()), 1e-8)
            exchanged = partial[[1, 0]].copy()
            altered_rows = first(0, exchanged, (1, 1))
            self.assertGreater(float((initial - altered_rows).abs().max()), 1e-8)


if __name__ == "__main__":
    unittest.main()
