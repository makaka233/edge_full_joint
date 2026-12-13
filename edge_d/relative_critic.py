"""Offline, within-context layout ranking. Scores have no cross-context intercept."""
from hashlib import sha256

import numpy as np
import torch
from torch import nn


class RelativeCritic(nn.Module):
    """Map pre-dispatch service features to relative contributions in reward units."""

    def __init__(self, train, blind=False):
        super().__init__()
        # The last four columns are the known time slot. All arms in a batch share it.
        if train.ndim != 4 or train.shape[1:3] != (8, 10) or train.shape[-1] <= 4:
            raise ValueError('Expected tape, layout, service, feature')
        self.register_buffer('center', train.mean((0, 1, 2)))
        self.register_buffer('scale', train.std((0, 1, 2), unbiased=False).clamp_min(1e-6))
        self.register_buffer('mask', torch.ones_like(self.center))
        if blind:
            self.mask[-4:] = 0
        self.net = nn.Sequential(nn.Linear(train.shape[-1], 32), nn.SiLU(),
                                 nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(self.mask * (x-self.center) / self.scale).squeeze(-1)

    @torch.no_grad()
    def score(self, x, holding):
        return -self(x).sum(-1) - holding


def relative_loss(pred, actual):
    if pred.shape != actual.shape or pred.ndim != 3 or pred.shape[1] < 2:
        raise ValueError('Need matched tape, layout and service dimensions')
    error = pred-actual
    residual = error-error.mean(dim=1, keepdim=True)
    return nn.functional.smooth_l1_loss(residual, torch.zeros_like(error), beta=.1)


def fit(x, y, steps, blind=False):
    """Equal exposure, eight complete passes. A tape never straddles two updates."""
    if (steps not in (32, 64, 128, 256) or x.shape[:3] != (32, 8, 10)
            or y.shape != x.shape[:3] or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError('Invalid training data or update budget')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(861200)
        model = RelativeCritic(x, blind).double()
    order = torch.Generator().manual_seed(861201)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    history = []
    for epoch in range(8):
        for ids in torch.randperm(len(x), generator=order).split(256//steps):
            loss = relative_loss(model(x[ids]), y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grads = torch.cat([p.grad.flatten() for p in model.parameters()])
            if not torch.isfinite(grads).all():
                raise ValueError('Invalid gradient')
            opt.step()
            history.append(dict(step=len(history)+1, epoch=epoch+1, samples=8*len(ids),
                                tape_indices=','.join(map(str, ids.tolist())), loss=loss.item(),
                                gradient_norm=grads.norm().item(),
                                gradient_sha256=sha256(grads.numpy()).hexdigest()))
    if len(history) != steps or sum(r['samples'] for r in history) != 2048:
        raise ValueError('Exposure mismatch')
    return model.eval(), opt, history
