"""Physical control variate for the 187 ledger, independent of the policy.

For each complete X the outputs are log1p(milliseconds / new request),
in the same order as dwell: 22x32 CPU, 22x104 directed hops and 32 APs.
Use target_ms = 1000*y["dwell"]/y["windows"].sum() for a nonempty period.
This is incremental residence including carried work and, on the last step,
natural settlement. A period is never labelled with future arrivals. There
is no terminal flag in the observation, so the prediction averages over
that uncertainty. The raw sum of expm1 outputs is not an unbiased cost.

The traffic features are offered rates, not the realized dispatch table.
With a fixed placement and no boundary effects, each stage receives the
service rate divided among its copies. Its predecessor supplies the source
distribution. Real boundary effects, changing capacity and competition
enter through the observed state and supervision, not invented scores.

One forward encodes history and previous events once. K placements use
K*22*32*32 origin-destination rates and a contraction with a 1024x104
path matrix (~2.34M multiply-adds per action). No request-level loop,
Kx22x32x32x104 tensor, batch statistics or cross-action normalization.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_S, _N, _E, _PERIOD = 22, 32, 104, 7200.
_DIM = _S * (_N + _E) + _N


def loss(pred, target_ms):
    """Balance sparse positives and zeros within each placement.

    Log squared error gives all coordinates a gradient when in error.
    Each nonempty stratum has equal weight. This weights a regression
    problem, not policy rewards. It does not estimate calibrated means.
    """
    if (pred.ndim != 2 or pred.shape[1] != _DIM or not pred.shape[0]
            or target_ms.shape != pred.shape):
        raise ValueError("expected aligned, nonempty [K,3024] ledgers")
    y = target_ms.detach().to(pred)
    if not torch.isfinite(y).all() or (y < 0).any():
        raise ValueError("target must be finite, nonnegative milliseconds")
    sq = (pred - y.log1p()).square()
    positive = y > 0
    hits = positive.sum(1)
    n = torch.stack((hits, _DIM - hits), dim=1)
    err = torch.stack(((sq*positive).sum(1), (sq*~positive).sum(1)), dim=1)
    return ((err/n.clamp_min(1)).sum(1)/(n > 0).sum(1)).mean()


def _output(width):
    # Same small starting scale for every coordinate. Smooth and uncapped.
    out = nn.Linear(width, 1)
    nn.init.normal_(out.weight, std=.025)
    nn.init.constant_(out.bias, -.5)
    return nn.Sequential(out, nn.Softplus(beta=6.))


class _Resource(nn.Module):
    """Shared function of static state, own work, and all co-users."""
    def __init__(self, static, own, shared, flow=0):
        super().__init__()
        self.state = nn.Linear(static, 24)
        self.own = nn.Linear(own, 24, bias=False)
        self.shared = nn.Linear(shared, 24, bias=False)
        self.flow = nn.Linear(flow, 24, bias=False) if flow else None
        self.read = nn.Sequential(nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), _output(12))

    def forward(self, state, own, shared, flow=None):
        h = self.state(state)[None] + self.own(own) + self.shared(shared)[:, None]
        if self.flow is not None:
            h = h + self.flow(flow)[:, :, None]
        return self.read(h).squeeze(-1)


def _traffic(rates, service, first, pi, paths):
    # rates[service,AP], pi[action,stage,host]. Stages are contiguous.
    origins = rates[service]
    assigned = origins.sum(-1, keepdim=True)[None] * pi
    src = torch.where(first[None, :, None], origins[None], assigned.roll(1, dims=1))
    od = src.unsqueeze(-1) * pi.unsqueeze(-2)
    hops = od.flatten(-2) @ paths
    return src, assigned, hops


def _mix(weights, identity):
    # Normalized composition, with magnitude carried separately.
    return (weights.transpose(1, 2) @ identity)/(1. + weights.sum(1, keepdim=False).unsqueeze(-1))


class Control(nn.Module):
    loss = staticmethod(loss)

    def __init__(self):
        super().__init__()
        self.stage = nn.Parameter(.1*torch.randn(_S, 6))
        self.cold = nn.Parameter(.01*torch.randn(8))
        self.history = nn.Sequential(nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 8), nn.SiLU())
        self.trend = nn.Linear(8, 1)
        # Stage state = identity, 7 attributes, alpha/beta, pooled history, rate.
        # Four carry channels, four previous event channels, four carry totals.
        self.compute = _Resource(24+8+5+3+12, 10, 4+6+6)
        self.wire = _Resource(24+2+12, 5, 1+6, 2*5)
        self.ap = nn.Sequential(nn.Linear(8*8+8+8+1, 16), nn.SiLU(), _output(16))

    def forward(self, s, prev, x):
        ref = self.stage

        def tensor(a):
            if isinstance(a, torch.Tensor):
                return a.detach().to(ref)
            return torch.as_tensor(np.ascontiguousarray(a), device=ref.device, dtype=ref.dtype)

        x = tensor(x)
        if x.ndim != 3 or not x.shape[0] or x.shape[1:] != (_S, _N):
            raise ValueError("expected nonempty [K,22,32] placements")
        count = x.sum(-1, keepdim=True)
        if ((x != 0) & (x != 1)).any() or (count < 1).any():
            raise ValueError("expected complete binary placements")
        pi = x/count
        st, nodes = tensor(s["stages"]), tensor(s["nodes"])
        service, first = st[:, 0].long(), st[:, 1] == 0
        paths = tensor(s["routes"]).reshape(_N*_N, _E)
        # Every valid 900 s rate is retained with its position and validity.
        valid = tensor(s["valid"])
        d = tensor(s["history"]).permute(2, 1, 0) * valid
        hist = self.history(torch.cat((d.log1p(), valid.expand_as(d)), -1))
        # A learned positive cold observation also handles absent services.
        level = (d.sum(-1) + F.softplus(self.cold)[:, None])/(valid.sum()+1.)
        rates = level * F.softplus(self.trend(hist).squeeze(-1))
        src, assigned, hops = _traffic(rates, service, first, pi, paths)
        context = torch.cat((ref, st[:, 1:].log1p(), tensor(s["alpha"])[service, None],
                             tensor(s["beta"])[service, None], hist.mean(1)[service],
                             rates.sum(-1)[service, None].log1p()), -1)
        carry = tensor(s["carry"])
        past = ref.new_zeros(_S, _N+_E, 4)
        last_ap = ref.new_zeros(_N)
        if prev is not None:
            od = tensor(prev["od"])
            past[:, :_N, 0] = od.sum(1)
            past[:, _N:, 0] = od.flatten(1) @ paths
            past[:, :, 1] = tensor(prev["served"])
            past[:, :, 2:] = tensor(prev["interference"]).transpose(0, 1)
            last_ap = tensor(prev["boundary_dwell"])[-_N:]/_PERIOD
        observed = torch.cat((carry.log1p(), (past/_PERIOD).log1p(),
                              carry.sum(0, keepdim=True).log1p().expand_as(carry)), -1)

        # Work uses the execution factor exactly once. Capacity is the visible
        # whole-machine mean, never the subsequent realized rate trajectory.
        hosts = torch.cat((nodes, tensor(s["workers"])[:, None],
                           tensor(s["contract"])[:, None]), -1)
        work = st[:, 3:4] * tensor(s["factor"])
        unit = work/nodes[:, 0]
        state = torch.cat((context[:, None].expand(-1, _N, -1), hist[service],
                           hosts.log1p()[None].expand(_S, -1, -1), work.log1p()[..., None],
                           unit.log1p()[..., None], tensor(s["previous"])[..., None],
                           observed[:, :_N]), -1)
        speed = tensor(s["links"])[:, 2]
        time = st[:, 4:5]/speed
        wire_load = hops * time
        # Expected contention encountered by a candidate's inbound and
        # outbound paths, contracting over actual peers, never future OD.
        network = (wire_load.sum(1) @ paths.T).reshape(-1, _N, _N)
        incoming = (src/src.sum(2, keepdim=True).clamp_min(1.e-12)) @ network
        last = st[:, 1]+1 == st[:, 2]
        outgoing = (pi.roll(-1, dims=1) @ network.transpose(1, 2)) * (~last)[None, :, None]
        load = assigned * unit
        total = load.sum(1)
        own = torch.stack((x, pi, count.log1p().expand_as(x), src.log1p(), (src*pi).log1p(),
                           assigned.log1p(), load.log1p(), load/(1.+total[:, None]),
                           incoming.log1p(), outgoing.log1p()), -1)
        used = (x.transpose(1, 2) @ st[:, 6:8])/nodes[:, 1:3]
        shared = torch.cat((x.sum(1).log1p()[..., None], total.log1p()[..., None],
                            used.log1p(), _mix(x, ref), _mix(load, ref)), -1)
        cpu = self.compute(state, own, shared)

        # All directed paths are evaluated. Carried work can incur cost even
        # when the new placement sends no traffic through that coordinate.
        # The upstream and downstream machine mix is visible to each
        # service's hop readout. A first-stage origin is an AP, not a CPU.
        peers = pi @ torch.stack((nodes[:, 0].expand_as(total), hosts[:, 4].expand_as(total),
                                  total, carry[:, :_N, 1].sum(0).expand_as(total),
                                  x.sum(1)), -1).log1p()
        flow = torch.cat((peers.roll(1, dims=1) * (~first)[None, :, None], peers), -1)
        state = torch.cat((context[:, None].expand(-1, _E, -1),
                           speed.log1p()[None, :, None].expand(_S, -1, -1),
                           time.log1p()[..., None], observed[:, _N:]), -1)
        load = wire_load
        total = load.sum(1)
        own = torch.stack((hops.log1p(), (hops*st[:, 4:5]).log1p(), load.log1p(),
                           load/(1.+total[:, None]), count.log1p().expand_as(hops)), -1)
        shared = torch.cat((total.log1p()[..., None], _mix(load, ref)), -1)
        wire = self.wire(state, own, shared, flow)

        # APs serve exogenous uploads before dispatch and have no return path.
        radio = rates * st[first, 4:5]/300.
        ap = self.ap(torch.cat((hist.transpose(0, 1).flatten(1), rates.T.log1p(),
                                radio.T.log1p(), last_ap[:, None].log1p()), -1))
        return torch.cat((cpu.flatten(1), wire.flatten(1), ap.T.expand(x.shape[0], -1)), 1)
