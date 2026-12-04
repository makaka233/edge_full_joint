import dataclasses
import unittest
from .method import CurrentWork, choose_node, estimates


class MethodTests(unittest.TestCase):
    def setUp(self):
        self.state = CurrentWork((2., 4.), (2., 8.), (0., 0.), (10.,), (5.,),
                                 ((), (0,)), 2., 5.)

    def test_hand_calculation(self):
        self.assertEqual(estimates(self.state, (True, True)),
                         ((0, 0., 1., 1., 2.), (1, 1., 2., .5, 2.5)))
        self.assertEqual(choose_node(self.state, (True, True)), 0)

    def test_mask_and_tie(self):
        self.assertEqual(choose_node(self.state, (False, True)), 1)
        tied = dataclasses.replace(self.state, cpu_capacity=(2., 2.), cpu_remaining=(2., 2.),
                                   routes=((), ()))
        self.assertEqual(choose_node(tied, (True, True)), 0)
        with self.assertRaises(ValueError):
            choose_node(tied, (False, False))

    def test_deterministic_immutable_and_current_inflight(self):
        before = dataclasses.asdict(self.state)
        self.assertEqual([choose_node(self.state, (1, 1)) for _ in range(5)], [0] * 5)
        self.assertEqual(before, dataclasses.asdict(self.state))
        busy = dataclasses.replace(self.state, cpu_committed_inflight=(20., 0.))
        self.assertEqual(choose_node(busy, (1, 1)), 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.state.task_work = 4.

    def test_reject_invalid_physics(self):
        for replacement in ({'task_work': float('nan')}, {'cpu_capacity': (0., 4.)},
                            {'link_remaining': (-1.,)}, {'routes': ((4,), ())}):
            with self.assertRaises(ValueError):
                choose_node(dataclasses.replace(self.state, **replacement), (1, 1))


if __name__ == '__main__':
    unittest.main()
