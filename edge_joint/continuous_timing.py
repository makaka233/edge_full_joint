"""EXP100: existing finite-task DDQN with one fixed value coordinate.

Deployment and scheduling implementations are imported unchanged from EXP093.
"""
from edge_joint.constrained_timing import Agent


class ContinuousTiming(Agent):
    @property
    def b(self):
        # Fixed for BOTH arms; changing lambda does not relabel old network q.
        return -1. if hasattr(self, 'system_credit') else float(self.scales['b0'])

