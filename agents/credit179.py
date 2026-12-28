"""REBUILD179 decision-level physical control variates.

All data in a query are known *before* its corresponding action. The credit
model never backpropagates into the actor. A Gaussian query uses the empty
prefix and no sampled z. Only node queries have a selected-stage identity.
Rows in all tensors are grouped as Gaussian, STOP, stage, site.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


RESOURCES = 3024


@dataclass
class CreditData:
    query: torch.Tensor        # (1 + K+1 + K + K, 287)
    resource: torch.Tensor     # (3024, 64)
    exposure: torch.Tensor     # (K+1, 3024) local, pre-action
    pressure: torch.Tensor     # (K+1, 3024) shared, pre-action
    at: torch.Tensor           # query -> number of selected sites
    stops: torch.Tensor        # free STOP query indices

    def sample(self, generator):
        """Stratified sampling without replacement within one deployment."""
        k = len(self.exposure) - 1

        def choose(ids):
            return ids[torch.randperm(len(ids), generator=generator)[:3]]

        return torch.cat((torch.zeros(1, dtype=torch.long),
                          choose(self.stops),
                          choose(torch.arange(k) + k + 2),
                          choose(torch.arange(k) + 2*k + 2)))


@torch.no_grad()
def features(replay, horizon, remaining):
    """Local and shared resource associations, without a routing predictor.

    CPU association is the exact selected bit. Wire association is the mean of
    source-weighted path indicators over the stage's current hosts. Pressure is
    the mean over stages sharing that resource. For the 32 access coordinates
    use host coverage and overall coverage. Neither estimates dispatched work.
    """
    selected = replay['actions'][:-1].long()
    k = len(selected)
    stage, host = selected // 32, selected % 32
    xi, z = replay['xi'].float(), replay['z'].float()
    if xi.shape != (k+1, 250) or replay['resource'].shape != (RESOURCES, 64):
        raise ValueError('incorrect credit feature shape')
    if not 0 < remaining <= horizon:
        raise ValueError('missing block horizon')
    count = 3*k + 2
    at = torch.cat((torch.zeros(1, dtype=torch.long),
                    torch.arange(k+1), torch.arange(k), torch.arange(k)))
    q = torch.zeros(count, 287)
    q[:, :250] = xi[at]
    q[1:, 250:273] = z
    q[0, 273] = 1
    q[1:k+2, 274] = 1
    q[k+2:2*k+2, 275] = 1
    q[2*k+2:, 276] = 1
    q[2*k+2:, 277:285] = replay['stage_id'][stage].float()
    q[:, 285] = horizon / 9
    q[:, 286] = remaining / 9
    stops = torch.isfinite(replay['stop']).all(1).nonzero().flatten() + 1

    # Row 0 is empty. Addition j appears only from prefix j+1 onward.
    local = torch.zeros(k+1, RESOURCES)
    j = torch.arange(1, k+1)
    cpu = local[:, :704].view(k+1, 22, 32)
    wire = local[:, 704:2992].view(k+1, 22, 104)
    cpu[j, stage, host] = 1
    wire[j, stage] = replay['links'][stage, host].float()
    local.cumsum_(0)
    wire.div_(cpu.sum(2, keepdim=True).clamp_min_(1))
    access = cpu.mean(1)
    local[:, 2992:] = access
    pressure = torch.empty_like(local)
    pressure[:, :704].view(k+1, 22, 32).copy_(access[:, None, :])
    pressure[:, 704:2992].view(k+1, 22, 104).copy_(wire.mean(1, keepdim=True))
    pressure[:, 2992:] = access.mean(1, keepdim=True)
    return CreditData(q, replay['resource'].detach().float(), local, pressure,
                      at, stops)


class Credit(nn.Module):
    """S and P have identical parameters and scalar inference."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(287, 64), nn.SiLU(), nn.Linear(64, 32))
        self.reader = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 36))
        # Reparameterize the last layer to control the coherent Adam step
        # across 3024 outputs, keeping the same initial effective weights.
        nn.init.normal_(self.reader[-1].weight, std=1.e-4 * RESOURCES**.5)
        nn.init.zeros_(self.reader[-1].bias)

    def weights(self, resource):
        return self.reader(resource) / RESOURCES**.5

    @torch.no_grad()
    def totals(self, data):
        """Exact summation shortcut for every decision, in float64."""
        w = self.weights(data.resource).double()
        v = self.query(data.query).double() @ w[:, :32].sum(0)
        v.add_(w[:, 32].sum())
        l = data.exposure.double()
        u = data.pressure.double()
        local = l @ w[:, 33] + u @ w[:, 34] + (l * u) @ w[:, 35]
        return v + local[data.at]

    def components(self, data, indices):
        """Full output for selected pre-action queries."""
        w = self.weights(data.resource)
        at = data.at[indices]
        l, u = data.exposure[at], data.pressure[at]
        return (self.query(data.query[indices]) @ w[:, :32].T
                + w[:, 32] + l*w[:, 33] + u*w[:, 34] + l*u*w[:, 35])

    def loss(self, data, indices, target, physical):
        """Huber conditioning applies only to the baseline. Actor uses raw cost."""
        pred = self.components(data, indices)
        total = target.double().sum().expand(len(indices))
        fit = F.huber_loss(pred.double().sum(-1), total, delta=1.)
        # S has no physical supervision, including through normalization weights.
        if not physical:
            return fit, fit.new_zeros(())
        scale = RESOURCES ** 0.5
        phys = F.huber_loss(pred * scale, target.float().expand_as(pred) * scale, delta=1.)
        return fit, phys
