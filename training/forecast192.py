"""Causal AP-by-service demand estimates from observed REBUILD192 arrivals.

Use CPU float32 with torch.set_num_threads(1) in the worker. The module
keeps no per-system state and never changes the process-wide thread count.
"""
import math

import torch
from torch import Tensor, nn


_APS, _SERVICES = 32, 8
_SECONDS, _PERIOD = 900, 8
_DAY = 24 * 3600 // _SECONDS


class Forecast(nn.Module):
    """Forecast mean arrivals per second in the next two hours.

    Each learned temporal filter can mix all completed 15-minute frames.
    Log age distinguishes individual lags and the relative Fourier terms
    allow daily and weekly recurrences without access to the system clock.
    The same filter bank is applied to each AP-service pair. A shared
    nonlinear readout uses service identity, local observations and context
    pooled over the two axes. Relabeling APs simply relabels the estimates.
    All trainable parameters use standard random PyTorch initializations.
    """

    def __init__(self) -> None:
        super().__init__()
        self.filters = nn.Linear(5, 8, bias=False)
        self.service = nn.Embedding(_SERVICES, 4)
        self.cell = nn.Sequential(nn.Linear(8 + 4 + 1, 16), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(3 * 16, 16), nn.SiLU(), nn.Linear(16, 1))

    def _pool(self, history: Tensor, lengths: Tensor) -> Tensor:
        """Return learned averages of counts over valid lags only."""
        batch, frames = history.shape[:2]
        index = torch.arange(frames, device=history.device)
        age = index.to(history.dtype)
        day = age * (2 * math.pi / _DAY)
        week = age * (2 * math.pi / (7 * _DAY))
        features = torch.stack((age.log1p(), day.sin(), day.cos(), week.sin(), week.cos()), -1)
        logits = self.filters(features)
        if (lengths == frames).all():
            # Fast path for an unpadded system. No copy of the history.
            weights = logits.flip(0).T.softmax(-1).expand(batch, -1, -1)
        else:
            lag = lengths[:, None] - 1 - index
            pad = lag < 0
            # Mask before multiplication, even if padding contains NaNs.
            history = history.masked_fill(pad[:, :, None, None], 0.)
            values = logits[lag.clamp_min(0)]
            # Empty histories aggregate only zeros. A finite mask avoids
            # taking the softmax of an all-minus-infinity row.
            values = values.masked_fill(pad[:, :, None], torch.finfo(logits.dtype).min)
            weights = values.transpose(1, 2).softmax(-1)
        counts = torch.bmm(weights, history.flatten(2))
        return counts.transpose(1, 2).unflatten(1, (_APS, _SERVICES))

    def forward(self, history: Tensor, lengths: Tensor) -> Tensor:
        """Map [N,T,32,8] raw float32 counts and [N] valid lengths to [N,32,8].

        Time is oldest first, right padded. A zero-length prefix is valid
        even for T=0. Only counts available before deployment are allowed.
        """
        if history.ndim != 4 or history.shape[2:] != (_APS, _SERVICES):
            raise ValueError("expected [batch, frames, 32, 8] counts")
        batch, frames = history.shape[:2]
        if history.dtype != torch.float32 or lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("expected float32 history and integer lengths")
        if lengths.shape != (batch,) or ((lengths < 0) | (lengths > frames)).any():
            raise ValueError("invalid prefix length")
        summary = self._pool(history, lengths).log1p()
        identity = self.service.weight.expand(batch, _APS, -1, -1)
        duration = lengths.to(history.dtype).log1p().view(batch, 1, 1, 1)
        local = self.cell(torch.cat((summary, identity, duration.expand_as(summary[..., :1])), -1))
        by_service = local.mean(1, keepdim=True).expand_as(local)
        by_ap = local.mean(2, keepdim=True).expand_as(local)
        log_count = self.readout(torch.cat((local, by_service, by_ap), -1))
        return log_count.squeeze(-1).exp() / _SECONDS

    @staticmethod
    def loss(rate: Tensor, future: Tensor) -> Tensor:
        """Mean half Poisson deviance for the observed next eight frames.

        For predicted rate r and total count Y the loss per cell is
        mu - Y + Y log(Y/mu), mu = 7200 r, using 0 log 0 = 0. Its expected
        log-mean derivative given the prefix is mu - E[Y | prefix], so
        conditional mean estimation needs no Poisson or independence
        assumption. Targets [N,8,32,8] must come from the completed period.
        """
        if rate.ndim != 3 or rate.shape[1:] != (_APS, _SERVICES):
            raise ValueError("expected [batch, 32, 8] predicted rates")
        if future.shape != (rate.shape[0], _PERIOD, _APS, _SERVICES):
            raise ValueError("expected exactly eight future frames")
        y = future.detach().sum(dim=1, dtype=torch.float64)
        mu = rate.double() * (_SECONDS * _PERIOD)
        deviance = mu - y + torch.xlogy(y, y) - y * mu.log()
        return deviance.mean().to(rate.dtype)
