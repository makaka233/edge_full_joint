"""Frozen-capacity contrast for physically identical placement episodes."""
import torch
from torch import nn

from agents.policy180 import Actor, S, N, D


class Shared(Actor):
    """Only 26 shared physical coefficients. No learned stage, site or event embeddings."""
    def __init__(self):
        nn.Module.__init__(self)
        self.variant = 'shared'
        self.register_buffer('temperature', torch.tensor(1., dtype=torch.float64))
        # Draw the initial base from exactly the same random stream as the paired full Actor.
        # The temporary model is freshly sampled. It never reads any checkpoint.
        self.base = nn.Parameter(Actor('gat').base.detach().clone())

    def forward(self, f):
        return self.base, torch.zeros(S, N), torch.zeros(S), torch.zeros(S, N, 3)


def build(variant):
    if variant == 'shared':
        return Shared()
    if variant == 'gat':
        return Actor('gat')
    raise ValueError(variant)


def load(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    model = build(data['variant'])
    model.load_state_dict(data['net'])
    return model.eval().requires_grad_(False)
