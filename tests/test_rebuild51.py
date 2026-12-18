"""Synthetic accounting test. No generated demand or additional simulation."""
import unittest
from unittest.mock import Mock

import numpy as np

from training.environment import Report
from training.trajectory import advance_joint


class Settlement(unittest.TestCase):
    def test_multiple_tails_without_new_actions(self):
        # Three requests at 0.5 s, completing at 2, 9000 and 16000 s.
        states = [
            Report(0, 0, 0, 0, 0, 0, False),
            Report(7200, 3, 1, 2, 1.5, 14399, False),
            Report(14400, 3, 2, 1, 9001, 14399.5, False),
            Report(16000, 3, 3, 0, 25000.5, 0, True),
        ]
        env = Mock(occupancy=True)
        env.index = 0
        # Sentinel to verify object identity only. No placement is evaluated.
        layout = np.ones((22, 32), dtype=np.uint8)

        def step(x):
            self.assertIs(x, layout)
            env.index += 1
            return states[env.index].done

        def observe():
            raw = np.zeros(13160)
            raw[6144:6848] = layout.ravel()
            if env.index == 1:
                raw[0] = 3/900
                raw[7016] = states[1].area/900
            return raw, 8*env.index

        env.step.side_effect = step
        env.observe.side_effect = observe
        env.report.side_effect = lambda: states[env.index]
        env.audit.side_effect = lambda: {"boundary": env.index}
        env.breakdown.return_value = {}
        action = {"decision": {"layout": layout}}
        end = advance_joint(env, action, 880200, 1)
        self.assertEqual(end, states[-1])
        self.assertEqual(action["boundary_pending"], 2)
        self.assertEqual(action["tail_seconds"], 8800)
        self.assertEqual(action["arrivals"], 3)
        self.assertEqual(action["audit"], {"boundary": 3})
        self.assertAlmostEqual(action["cost"]*880200, 25000.5)
        self.assertFalse(action["tail"])
