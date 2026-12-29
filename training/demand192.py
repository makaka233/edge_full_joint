"""Causal count-scale demand model for REBUILD192.

All learned parameters start with ordinary random PyTorch initializations.
The only inputs are completed 900-second arrival counts and valid lengths.
No system identifier, population, nominal rate, wall clock or history from
other systems is available at inference time.
"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_APS, _SERVICES = 32, 8
_SECONDS, _PERIOD = 900, 8
_DAY = 24 * 3600 // _SECONDS
_FILTERS = 4


class Demand(nn.Module):
    """Predict the conditional mean rate for every AP and service.

    A cold start has no evidence to distinguish APs. Learn a population
    mean count per service from initial periods, with parameters disjoint
    from those used when observations exist.

    With a nonempty prefix, each learned lag distribution averages raw
    counts, retaining their units. A contextual network predicts the filter
    mixture, a positive count multiplier and an additive arrival component.
    The additive term allows demand where observed counts have been zero.
    AP permutation equivariance is preserved throughout.
    """

    def __init__(self) -> None:
        super().__init__()
        self.initial_service = nn.Embedding(_SERVICES, 16)
        self.initial_readout = nn.Linear(16, 1)
        self.lags = nn.Sequential(
            nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, _FILTERS, bias=False)
        )
        self.service = nn.Embedding(_SERVICES, 4)
        self.encode = nn.Sequential(nn.Linear(_FILTERS + 4 + 1, 16), nn.SiLU())
        self.readout = nn.Sequential(
            nn.Linear(3 * 16, 16), nn.SiLU(), nn.Linear(16, _FILTERS + 2)
        )

    def _counts(self, history: Tensor, lengths: Tensor) -> Tensor:
        """Average valid observations at learned relative lags, youngest at lag 0."""
        batch, frames = history.shape[:2]
        index = torch.arange(frames, device=history.device)
        age = index.to(history.dtype)
        day = age * (2 * math.pi / _DAY)
        week = age * (2 * math.pi / (7 * _DAY))
        features = torch.stack((age.log1p(), day.sin(), day.cos(), week.sin(), week.cos()), -1)
        logits = self.lags(features)
        if (lengths == frames).all():
            weights = logits.flip(0).T.softmax(-1).expand(batch, -1, -1)
        else:
            lag = lengths[:, None] - 1 - index
            invalid = lag < 0
            history = history.masked_fill(invalid[:, :, None, None], 0.)
            values = logits[lag.clamp_min(0)]
            # Finite sentinel keeps all-padding rows finite. Their input is zero.
            values = values.masked_fill(invalid[:, :, None], torch.finfo(logits.dtype).min)
            weights = values.transpose(1, 2).softmax(-1)
        pooled = torch.bmm(weights, history.flatten(2))
        return pooled.transpose(1, 2).unflatten(1, (_APS, _SERVICES))

    def forward(self, history: Tensor, lengths: Tensor) -> Tensor:
        """Map float32 counts [N,T,32,8] and valid lengths [N] to rates [N,32,8].

        Input is oldest first with right padding. Zero valid frames means
        unobserved. Positive valid length with all counts zero means observed
        inactivity. Output units are requests per second over the next 7200 s.
        """
        if history.ndim != 4 or history.shape[2:] != (_APS, _SERVICES):
            raise ValueError("expected [batch, frames, 32, 8] counts")
        if history.dtype != torch.float32 or lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("expected float32 history and integer lengths")
        batch, frames = history.shape[:2]
        if lengths.shape != (batch,) or ((lengths < 0) | (lengths > frames)).any():
            raise ValueError("invalid prefix length")

        initial = self.initial_readout(self.initial_service.weight).squeeze(-1)
        cold = F.softplus(initial).square()
        counts = self._counts(history, lengths)
        duration = lengths.to(history.dtype).log1p().view(batch, 1, 1, 1)
        identity = self.service.weight.expand(batch, _APS, -1, -1)
        data = torch.cat((counts.log1p(), identity, duration.expand_as(counts[..., :1])), -1)
        cell = self.encode(data)
        context = torch.cat((cell, cell.mean(1, keepdim=True).expand_as(cell),
                             cell.mean(2, keepdim=True).expand_as(cell)), -1)
        out = self.readout(context)
        mix = out[..., :_FILTERS].softmax(-1)
        level = (counts * mix).sum(-1)
        scale = F.softplus(out[..., -2])
        arrivals = F.softplus(out[..., -1]).square()
        warm = scale * level + arrivals
        predicted = torch.where(lengths[:, None, None] == 0, cold, warm)
        return predicted / _SECONDS

    @staticmethod
    def loss(rate: Tensor, future: Tensor) -> Tensor:
        """Mean half Poisson deviance for completed counts [N,8,32,8].

        With Y the total count and mu = 7200 * rate, the expected derivative
        with respect to log(mu) is mu - E[Y | prefix]. The cold-start optimum
        pools across APs within each service because AP identity is unobserved.
        Neither independent arrivals nor Poisson sampling are assumed.
        """
        if rate.ndim != 3 or rate.shape[1:] != (_APS, _SERVICES):
            raise ValueError("expected [batch, 32, 8] predicted rates")
        if future.shape != (rate.shape[0], _PERIOD, _APS, _SERVICES):
            raise ValueError("expected exactly eight future frames")
        target = future.detach().sum(dim=1, dtype=torch.float64)
        mu = rate.double() * (_PERIOD * _SECONDS)
        deviance = mu - target + torch.xlogy(target, target) - target * mu.log()
        return deviance.mean().to(rate.dtype)
