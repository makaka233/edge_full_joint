"""REBUILD176 latent policy over independent deployments given one node order.

The permutation is exogenous. Conditional on it, each column of ids indexes an
independent path through the entire legal support. Its score is the sum of 32
conditional log probabilities. No node score depends on another path's draws.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from agents.actor175 import Prefix, _layers, S, N, W
from agents.legal174 import Legal


class _Boundary(nn.Module):
    """Only the static encoder used by Prefix.encode, initialized from scratch."""
    encode = Prefix.encode

    def __init__(self, low):
        super().__init__()
        self.low = low
        self.register_buffer("identity", torch.eye(S), persistent=False)
        if low:
            self.site = _layers(S + 2)
        else:
            self.history = _layers(24 * N + 24, 128)
            self.phase = _layers(S + 8 + 8 + 2)
            self.path = nn.Linear(N * N, 32, bias=False)
            self.resource = _layers(S * 5 + 5 + 3 + N * 2 + 32, 96)
            self.site = _layers(W * 5 + 24 + 1 + N * 2 + 4, 128)


@dataclass
class Context:
    static: torch.Tensor
    known: torch.Tensor
    future: torch.Tensor = None
    load: torch.Tensor = None
    carry: torch.Tensor = None


def pressure(placed, count, load, carry, node):
    """Current singleton commitments and changes possible at this node.

    All quantities are features. The orientation and strength of their effects
    are learned. A later replica can remove any current singleton obligation.
    """
    sole = placed * (count == 1)
    own = sole * load
    total = own.sum(1) + carry
    shared = (sole * total[:, None]).sum(2)
    own_load = own.sum(2)
    first = (count.squeeze(2) == 0) * load[:, node]
    current = load[:, node].expand_as(first)
    old_work = carry[node].expand_as(first)
    features = torch.stack((own_load, shared, first, current, old_work), 2)
    return features, first, total


class Proposal(nn.Module):
    def __init__(self, variant="F"):
        super().__init__()
        if variant not in ("F", "L"):
            raise ValueError(variant)
        self.variant = variant
        self.low = variant == "L"
        self.boundary = _Boundary(self.low)
        # Every stage receives the raw placements by node, the resolved mask,
        # all current singleton loads, and both past/future static context.
        dynamic = 2 if self.low else 2 + 3 * N + 2 * W + 5
        self.local = _layers(W + dynamic, 96)
        self.mix = nn.Linear(W, 3 * W, bias=False)
        self.context = _layers(2 * W)
        # Additive field and four nonlinear set features. F has an additional
        # channel for the joint pressure of all first placements at this site.
        self.field = nn.Linear(W, 5)
        self.channels = 4 if self.low else 5
        self.pool = nn.Linear(W, self.channels * 2)

    def encode(self, state, order):
        static = self.boundary.encode(state)
        rank = torch.from_numpy(order).argsort()
        known = (rank[None] < torch.arange(N)[:, None]).float()
        if self.low:
            return Context(static, known)
        unseen = (rank[None] > torch.arange(N)[:, None]).float()
        future = (unseen @ static.flatten(1)) / (1 + unseen.sum(1, keepdim=True))
        stages = state["stages"]
        rate = state["h"].sum((0, 2)) / state["valid"].sum().clamp_min(1.)
        work = rate[stages[:, 0].long()] * stages[:, 3]
        load = work[:, None] / state["nodes"][:, 0].clamp_min(1.e-6)
        carry = state["carry"][:, :N]
        old = (carry[:, :, 1] + carry[:, :, 3]).sum(0) / 7200.
        return Context(static, known, future.reshape(N, S, W), load, old)

    def distribution(self, ctx, placed, k, node, rows, valid):
        """Return [path, candidate] log probabilities on exact conditional masks."""
        b = placed.shape[0]
        count = placed.sum(2, keepdim=True)
        features = [ctx.static[node].expand(b, -1, -1), count.log1p(),
                    ctx.known[k].mean().expand(b, S, 1)]
        if not self.low:
            past = torch.bmm(placed.transpose(0, 1), ctx.static.transpose(0, 1))
            load, first, total = pressure(placed, count, ctx.load, ctx.carry, node)
            features.extend((placed, ctx.known[k].expand(b, S, N),
                             total[:, None].expand(-1, S, -1),
                             past.transpose(0, 1) / (1 + count),
                             ctx.future[k].expand(b, -1, -1), load))
        local = self.local(torch.cat(features, 2))
        q, key, v = self.mix(local).chunk(3, -1)
        mixed = ((q @ key.transpose(1, 2)) / W**.5).softmax(2) @ v
        latent = self.context(torch.cat((local, mixed), 2))
        field = self.field(latent)
        bias, gain = self.pool(latent.mean(1)).chunk(2, 1)
        linear = rows @ field[..., 0].T
        basis = field[:, :, 1:]
        if not self.low:
            basis = torch.cat((basis, first.unsqueeze(-1)), 2)
            bias = torch.cat((bias[:, :-1], bias[:, -1:] + ctx.carry[node]), 1)
        # Matrix multiplications are shared across the complete candidate table
        # and all independent paths. The candidate axis is local to this node.
        z = torch.addmm(bias.flatten(), rows, basis.transpose(0, 1).flatten(1))
        interaction = (z.view(-1, b, self.channels).tanh() * gain).mean(2)
        logits = (linear + interaction).T.contiguous().double()
        return torch.log_softmax(logits.masked_fill(~valid, -torch.inf), 1)


@dataclass
class Decision:
    rows: torch.Tensor
    valid: torch.Tensor
    lp: torch.Tensor


@dataclass
class Bundle:
    state: dict
    x: np.ndarray
    order: np.ndarray
    ids: np.ndarray
    logp: torch.Tensor
    steps: list


def _support(legal, k, covered):
    masks, rows, valid = legal.candidates(k, int(covered[0]))
    if legal.suffix[k] == legal.catalog.all_states:
        allowed = torch.from_numpy(valid).expand(len(covered), -1)
    else:
        gates = [valid] + [legal.candidates(k, int(bits))[2] for bits in covered[1:]]
        allowed = torch.from_numpy(np.stack(gates))
    return masks, torch.from_numpy(rows), allowed


@torch.no_grad()
def draw(model, state, obs, rng, size=16, forced=None):
    if size < 1:
        raise ValueError("expected at least one deployment")
    if forced is None:
        order = rng.permutation(N).astype(np.int64)
        indices = np.empty((N, size), dtype=np.int64)
    else:
        order, indices = np.asarray(forced.order), np.asarray(forced.ids)
        if (order.shape != (N,) or indices.shape != (N, size) or
                order.dtype.kind not in "iu" or indices.dtype.kind not in "iu"):
            raise ValueError("invalid order or forced action table")
        order, indices = order.astype(np.int64), indices.astype(np.int64)
    legal = Legal(obs["nodes"], obs["stages"], order)
    ctx = model.encode(state, order)
    placed = torch.zeros(size, S, N)
    covered = np.zeros(size, dtype=np.int64)
    steps, chosen = [], []
    paths = torch.arange(size)
    for k, node in enumerate(order):
        masks, rows, valid = _support(legal, k, covered)
        lp = model.distribution(ctx, placed, k, node, rows, valid)
        if forced is None:
            cdf = lp.exp().cumsum(1)
            u = torch.from_numpy(rng.random((size, 1))) * cdf[:, -1:]
            ids = torch.searchsorted(cdf, u, right=True).squeeze(1)
            indices[k] = ids.numpy()
        else:
            ids = torch.from_numpy(indices[k])
        if (ids.min() < 0 or ids.max() >= len(masks) or
                not valid[paths, ids].all() or not lp[paths, ids].isfinite().all()):
            raise ValueError("invalid deployment decision")
        chosen.append(lp[paths, ids])
        steps.append(Decision(rows, valid, lp))
        covered |= masks[indices[k]]
        placed[:, :, node] = rows[ids]
    if np.any(covered != legal.catalog.full):
        raise ArithmeticError("missing stage coverage")
    return Bundle(state, placed.numpy().astype(np.uint8), order, indices,
                  torch.stack(chosen).sum(0), steps)


def _replay(model, bundle):
    ctx = model.encode(bundle.state, bundle.order)
    x = torch.from_numpy(bundle.x).float()
    for k, old in enumerate(bundle.steps):
        placed = x * ctx.known[k]
        lp = model.distribution(ctx, placed, k, bundle.order[k], old.rows, old.valid)
        yield k, old, lp


def score(model, bundle):
    """Differentiable joint log probabilities, one per independent matrix."""
    ids = torch.from_numpy(bundle.ids)
    paths = torch.arange(bundle.x.shape[0])
    return torch.stack([lp[paths, ids[k]] for k, _, lp in _replay(model, bundle)]).sum(0)


@torch.no_grad()
def kl(model, bundle):
    """Sum of exact conditional forward KLs at the recorded behavior prefixes."""
    total = torch.zeros((), dtype=torch.float64)
    for _, old, lp in _replay(model, bundle):
        gap = (old.lp - lp).masked_fill(~old.valid, 0.)
        total += (old.lp.exp() * gap).sum()
    return max(float(total), 0.)
