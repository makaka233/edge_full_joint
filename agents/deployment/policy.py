"""Ordered sampling and teacher-forced replay of the identical physical action."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn.functional import silu

from .physics import D, H, N, R, Physics, tensor


@dataclass
class Action:
    layout: np.ndarray
    order: np.ndarray
    masks: np.ndarray
    logits: np.ndarray

    def unpack(self):
        order = torch.as_tensor(self.order, dtype=torch.long)
        bits = tensor(self.layout).flatten()[order]
        return order, bits, torch.as_tensor(np.flatnonzero(self.masks == 3))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.element = nn.Linear(D, D)
        self.prefix = nn.Linear(N, D, bias=False)
        self.resources = nn.Linear(64 + 22 + 2, D)
        self.logit = nn.Linear(D, 1)
        self.bias = nn.Parameter(torch.randn(N) * .01)
        self.query, self.key = nn.Linear(D, 16), nn.Linear(D, 16)
        self.gates = nn.Parameter(.08 * torch.randn(3, R))

    def forward(self, e, h, prefix, budget, m, d, keys):
        z = silu(self.element(h) + self.prefix(prefix) + self.resources(budget))
        g = self.gates[1] + self.gates[2] * m + (self.query(z) @ keys) / 4.
        physical = (self.gates[0] * m + g * d).sum(-1) / math.sqrt(R)
        return self.logit(z).squeeze(-1) + self.bias[e] + physical, z


class Critic(nn.Module):
    """Separate V and conditional cost contrast. No gradient into the policy."""
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(D + 88 + 168 + 2, 96), nn.SiLU(),
                                     nn.Linear(96, 2))
        self.weights = nn.Parameter(torch.randn(2, 3, R) * .02)

    def forward(self, z, budget, m, d, obs, steps):
        n = len(steps)
        residual = tensor(obs["residual"]).log1p().expand(n, -1) / 10
        time = torch.stack((steps.float()/N, torch.full((n,), (168-obs["t"])/168.)), 1)
        context = self.context(torch.cat((z, budget, residual, time), 1))
        coords = torch.cat((m, d, m*d), 1)
        value = context + coords @ self.weights.flatten(1).T / math.sqrt(R)
        return value.unbind(1)


def budget_features(enc, prefix, e):
    chosen = prefix.clamp_min(0).reshape(*prefix.shape[:-1], 22, 32)
    fraction = 1 - (chosen.transpose(-1, -2) @ enc.needs) / enc.caps
    local = fraction[e % 32] if prefix.ndim == 1 else fraction[torch.arange(len(e)), e % 32]
    return torch.cat((fraction.flatten(-2), chosen.sum(-1) / 32, local), -1)


class AgentD(nn.Module):
    def __init__(self):
        super().__init__()
        self.physics, self.actor, self.critic = Physics(), Actor(), Critic()

    @torch.no_grad()
    def sample(self, obs, legal, rng):
        order = legal.sample_order(rng)
        enc = self.physics.encode(obs, torch.from_numpy(order))
        keys = self.actor.key(enc.resources).T.contiguous()
        states = [torch.zeros(H, R), torch.zeros(H, R)]
        prefix = torch.zeros(N)
        logits = np.zeros(N, np.float64)
        noise = rng.logistic(size=N)

        def decide(k, e, mask):
            if mask == 3:
                scale = 1 / math.sqrt(max(k, 1))
                m, d = self.physics.read(enc.relations[k], states[0]*scale, states[1]*scale, prefix)
                budget = budget_features(enc, prefix, e)
                ell, _ = self.actor(e, enc.elements[k], prefix, budget, m, d, keys)
                logits[k] = ell.item()
                if not math.isfinite(logits[k]):
                    raise FloatingPointError("nonfinite deployment logit")
                bit = int(noise[k] < logits[k])
            else:
                bit = int(mask == 2)
            prefix[e] = 2*bit - 1
            states[bit].add_(enc.relations[k])
            return bit

        matrix, order, masks = legal.generate(rng, decide, order)
        return Action(matrix, order, masks, logits)

    def replay(self, obs, action, *, values=False):
        order, bits, ids = action.unpack()
        with torch.no_grad():
            enc = self.physics.encode(obs, order)
            m, d, prefix = self.physics.replay(enc, order, bits, ids)
            budget = budget_features(enc, prefix, order[ids])
        ell, z = self.actor(order[ids], enc.elements[ids], prefix, budget, m, d,
                            self.actor.key(enc.resources).T)
        if values:
            v, contrast = self.critic(z.detach(), budget, m, d, obs, ids)
            return ell, v, contrast, m, d
        return ell
