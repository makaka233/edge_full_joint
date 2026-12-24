"""Static solver contracts only; no physical simulation or training data."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from ortools.sat.python import cp_model

from agents.deployment.distribution import solve_layout159


class TestSolver159(TestCase):
    @staticmethod
    def unique_problem():
        score = -np.ones((22, 32))
        score[np.arange(22), np.arange(22)] = 2.
        return score, np.ones((22, 2), dtype=np.int64), np.ones((32, 2), dtype=np.int64)

    def test_one_solve_exact_matrix_readonly_and_inputs_unchanged(self):
        score, need, caps = self.unique_problem()
        original = [v.copy() for v in (score, need, caps)]
        actual_solve = cp_model.CpSolver.solve
        with patch.object(cp_model.CpSolver, "solve", autospec=True, side_effect=actual_solve) as solve:
            matrix, meta = solve_layout159(score, need, caps)
        self.assertEqual(solve.call_count, 1)
        expected = np.zeros((22, 32), dtype=np.uint8)
        expected[np.arange(22), np.arange(22)] = 1
        np.testing.assert_array_equal(matrix, expected)
        self.assertEqual(matrix.dtype, np.uint8)
        self.assertTrue(matrix.flags.c_contiguous)
        self.assertFalse(matrix.flags.writeable)
        self.assertEqual(meta["status"], "OPTIMAL")
        self.assertEqual(meta["copies"], 22)
        self.assertEqual(meta["gap"], 0.)
        self.assertEqual(meta["objective"], 22*100_000)
        self.assertTrue(meta["audit"]["legal"])
        json.dumps(meta, allow_nan=False)
        for saved, current in zip(original, (score, need, caps), strict=True):
            np.testing.assert_array_equal(saved, current)

    def test_relative_stage_utility_scale_changes_count_without_new_constraints(self):
        score = np.full((22, 32), -.2)
        need, caps = np.ones((22, 2), dtype=np.int64), np.full((32, 2), 100, dtype=np.int64)
        utility = np.zeros(22)
        utility[0] = 1.
        first, m1 = solve_layout159(score, need, caps, stage_utility=utility)
        # -0.2*K+log(K) has a unique integer maximum at K=5.
        self.assertEqual(int(first[0].sum()), 5)
        np.testing.assert_array_equal(first[1:].sum(1), np.ones(21))
        scaled, m2 = solve_layout159(score*100, need, caps, stage_utility=utility*100)
        np.testing.assert_array_equal(first.sum(1), scaled.sum(1))
        self.assertEqual(m1["objective"], m2["objective"])
        self.assertAlmostEqual(m1["scaling"]["multiplier"]/m2["scaling"]["multiplier"], 100.)
        utility[0] = 10.
        strong, _ = solve_layout159(score, need, caps, stage_utility=utility)
        self.assertEqual(int(strong[0].sum()), 32)
        np.testing.assert_array_equal(strong[1:].sum(1), np.ones(21))

    def test_feasible_status_is_not_reported_as_optimal(self):
        score, need, caps = self.unique_problem()
        actual_solve = cp_model.CpSolver.solve

        def feasible(solver, model):
            actual_solve(solver, model)
            return cp_model.FEASIBLE

        with patch.object(cp_model.CpSolver, "solve", autospec=True, side_effect=feasible):
            _, meta = solve_layout159(score, need, caps)
        self.assertEqual(meta["status"], "FEASIBLE")
        self.assertFalse(meta["optimal"])
        self.assertIn("gap", meta)
        self.assertIn("best_bound", meta)

    def test_quantized_concave_lines_are_exact_at_every_integer_count(self):
        # Exhaust all counts and several scales, including quantization near
        # zero. A concavity claim about the unrounded log is insufficient.
        encountered_nonconcave = False
        for amplitude in (0., .1, 1., 10., 100., 100000.):
            table = np.rint(amplitude*np.log(np.arange(1, 33))).astype(np.int64)
            concave = bool((np.diff(table, n=2) <= 0).all())
            encountered_nonconcave |= not concave
            if not concave:
                continue
            for count in range(1, 33):
                lines = [int(table[k])+int(table[k+1]-table[k])*(count-k-1) for k in range(31)]
                self.assertEqual(min(lines), int(table[count-1]))
        self.assertTrue(encountered_nonconcave)

    def test_nonconcave_quantized_row_uses_exact_element_fallback(self):
        score = np.zeros((22, 32))
        need, caps = np.ones((22, 2), dtype=np.int64), np.full((32, 2), 100, dtype=np.int64)
        utility = np.zeros(22)
        utility[0], utility[1] = 1., 1e-5
        matrix, meta = solve_layout159(score, need, caps, stage_utility=utility)
        self.assertEqual(meta["utility_encoding"]["supporting_line_minimum"], 1)
        self.assertEqual(meta["utility_encoding"]["element"], 1)
        self.assertEqual(meta["utility_encoding"]["zero"], 20)
        table = np.rint(utility[:, None]*np.log(np.arange(1, 33))*meta['scaling']['multiplier'])
        actual = int(table[np.arange(22), matrix.sum(1).astype(int)-1].sum())
        self.assertEqual(meta["objective"], actual)
        self.assertEqual(meta["actual_matrix_objective"], actual)

    def test_unknown_infeasible_and_bad_solution_are_not_repaired(self):
        score, need, caps = self.unique_problem()
        with patch.object(cp_model.CpSolver, "solve", return_value=cp_model.UNKNOWN) as solve:
            with self.assertRaisesRegex(RuntimeError, "UNKNOWN.*no matrix"):
                solve_layout159(score, need, caps)
            self.assertEqual(solve.call_count, 1)
        impossible = need.copy()
        impossible[0] = 2
        with self.assertRaisesRegex(RuntimeError, "INFEASIBLE.*no matrix"):
            solve_layout159(score, impossible, caps)
        with patch.object(cp_model.CpSolver, "value", return_value=0):
            with self.assertRaisesRegex(ArithmeticError, "exact integer audit"):
                solve_layout159(score, need, caps)

    def test_invalid_inputs_fail_before_solver(self):
        score, need, caps = self.unique_problem()
        bad = score.copy()
        bad[0, 0] = np.nan
        with patch.object(cp_model.CpSolver, "solve") as solve:
            for args, kwargs in [((bad, need, caps), {}), ((score[:, :-1], need, caps), {}),
                                 ((score, need+.5, caps), {}),
                                 ((score, need, caps), {"stage_utility": -np.ones(22)}),
                                 ((score, need, caps), {"time_limit": 0}),
                                 ((score, need, caps), {"time_limit": True})]:
                with self.assertRaises(ValueError):
                    solve_layout159(*args, **kwargs)
            solve.assert_not_called()
