"""Masked Double DQN with a causal stage-dispatch cost and learned dueling residual."""
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import torch

from edge_s.agent import SchedulingAgent
from research.S_LATENCY.dispatch import DispatchCost, DispatchWeights


def augment_observation(sim, request, observation, mask):
    """Store the decision-time cost inputs in the state passed to inference and replay."""
    if observation.shape != (len(mask), 24):
        raise ValueError("Causal dispatch requires the staged 24-column scheduling observation")
    if not hasattr(sim, 'dispatch_cost'):
        sim.dispatch_cost = DispatchCost()
    costs = sim.dispatch_cost.components(sim, request, observation, mask)
    return np.concatenate((observation, costs.astype(np.float32)), axis=1)


class CausalSchedulingAgent(SchedulingAgent):
    observe_dispatch = staticmethod(augment_observation)

    def __init__(self, seed, weights=DispatchWeights(), *, hidden=64, lr=.0003, gamma=.99, tau=.01):
        # Keep D/T, the decoder and the sampling streams independent of S initialization.
        with torch.random.fork_rng(devices=[]):
            super().__init__(seed, hidden=hidden, lr=lr, gamma=gamma, tau=tau)
            if self.features != 24 or self.local_auxiliary or getattr(self.c, 's_system_credit', False):
                raise ValueError("The causal residual requires stage-local DDQN transitions")
            self.features += 4
            old = self.online.encoder[0]
            extended = torch.nn.Linear(self.features, hidden, device=self.device)
            with torch.no_grad():
                extended.weight[:, :24].copy_(old.weight)
                extended.bias.copy_(old.bias)
                for head in (self.online.advantage, self.online.value):
                    head[-1].weight.zero_()
                    head[-1].bias.zero_()
            self.online.encoder[0] = extended
        self.weights = weights
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)

    def team_q(self, x, target=False):
        residual = super().team_q(x, target)
        own, chain, extra, inbound = x[..., 24:].unbind(-1)
        seconds = own + self.weights.chain * chain + self.weights.externality * extra + self.weights.inbound * inbound
        return residual - seconds / self.c.latency_ref_seconds

    def learning_credit(self, transitions):
        # Physical rewards and stored trajectories remain available for independent scoring.
        # The marginal delay estimate covers current CPU residents, assuming no new arrivals.
        factor = self.weights.externality / self.c.latency_ref_seconds
        return [replace(t, reward=t.reward - factor * float(t.obs[t.action, 26])) if t is not None else None
                for t in transitions]

    def update(self, batch, fresh=None, fresh_targets=None, *, laber_rng=None, laber_size=None, successors=None):
        return super().update(self.learning_credit(batch),
                              self.learning_credit(fresh) if fresh is not None else None, fresh_targets,
                              laber_rng=laber_rng, laber_size=laber_size,
                              successors=self.learning_credit(successors) if successors is not None else None)

    def system_trace_targets(self, transitions, lam):
        return super().system_trace_targets(self.learning_credit(transitions), lam)

    def specification(self):
        return dict(version=1, weights=asdict(self.weights), hidden=self.c.hidden,
                    lr=self.c.learning_rate, gamma=self.c.gamma_s, tau=self.c.tau)

    def state_dict(self):
        return dict(**super().state_dict(), causal_dispatch=self.specification())

    def load_state_dict(self, state):
        if state.get('causal_dispatch') != self.specification():
            raise ValueError("Causal scheduling architecture or coefficients differ from the checkpoint")
        super().load_state_dict({k: v for k, v in state.items() if k != 'causal_dispatch'})


def enable_neural(learner, weights=DispatchWeights(), *, reset_scheduler=False):
    """Opt in on fresh joint training, or explicitly reset only S for a frozen D/T probe."""
    if learner.arm != 'multi':
        raise ValueError("Causal scheduling is defined for the staged service catalog")
    if (len(learner.sreplay) or learner.s.updates or learner.s.actions) and not reset_scheduler:
        raise ValueError("Use reset_scheduler=True to discard the pre-existing scheduler state")
    cfg = learner.s.config
    learner.s = CausalSchedulingAgent(learner.seed, weights, hidden=cfg.hidden, lr=cfg.learning_rate,
                                      gamma=cfg.gamma_s, tau=cfg.tau)
    if reset_scheduler:
        learner.sreplay.data = []
        learner.sreplay.position = 0
        learner.sreplay.rebuild_successors()
    return learner.s


def restore_architecture(learner, specification):
    if learner.arm != 'multi' or specification.get('version') != 1:
        raise ValueError("Unsupported causal scheduling checkpoint")
    if isinstance(learner.s, CausalSchedulingAgent):
        if learner.s.specification() != specification:
            raise ValueError("Requested S coefficients differ from the checkpoint")
        return
    learner.s = CausalSchedulingAgent(learner.seed, DispatchWeights(**specification['weights']),
                                      **{k: specification[k] for k in ('hidden', 'lr', 'gamma', 'tau')})
