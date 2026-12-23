"""Parallel constrained deployment. A trace describes draws, not the marginal matrix law."""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class Action:
    action: np.ndarray
    logp: float


@dataclass
class Decision:
    value: torch.Tensor
    choices: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    baselines: list = field(default_factory=list)
    forecast: object = None
    targets: object = None
    states: object = None
    diagnostics: list = field(default_factory=list)

    @property
    def logp(self):
        return torch.cat(self.scores, 1).double().sum(1)


@lru_cache(maxsize=8)
def catalog(needs, ram, ssd):
    """Enumerate exact feasible subsets once per upper bound, pruning infeasible supersets."""
    masks = torch.zeros(1, len(needs), dtype=torch.bool)
    usage = torch.zeros(1, 2, dtype=torch.long)
    for j, need in enumerate(needs):
        larger = usage + torch.tensor(need)
        ok = (larger <= torch.tensor([ram, ssd])).all(1)
        more = masks[ok]
        more[:, j] = True
        masks = torch.cat([masks, more])
        usage = torch.cat([usage, larger[ok]])
    return masks.float(), usage, masks.sum(1), masks.long() @ (1 << torch.arange(len(needs)))


def cardinality_law(base, scores, allowed, size):
    """Normalize total mass by the number of feasible sets of each size."""
    ids = size.expand_as(scores)
    counts = torch.zeros_like(base).scatter_add(-1, ids, allowed.float())
    # Soft bound on scores, not on the physical feedback. Exponentials stay finite.
    mass = torch.zeros_like(base).scatter_add(-1, ids, scores.exp()*allowed)
    means = mass.clamp_min(1e-30).log()-counts.clamp_min(1).log()
    return base + means, counts > 0


def choose(logits, allowed, uniform, recorded=None):
    law = logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)
    with torch.no_grad():
        if recorded is not None:
            index = recorded
        elif uniform is None:
            index = law.argmax(-1)
        else:
            cdf = law.double().exp().cumsum(-1)
            total = cdf[..., -1]
            u = torch.minimum(uniform*total, torch.nextafter(total, torch.zeros_like(total)))
            index = (cdf <= u[..., None]).sum(-1)
    lp = law.gather(-1, index[..., None]).squeeze(-1)
    if not torch.isfinite(lp).all() or (lp > 1e-6).any():
        raise ArithmeticError("invalid categorical choice")
    return index, lp


def assign_missing(protected, missing, feasible, logits, h, draw):
    """Parallel bids and learned arbitration. Every round assigns at least one row."""
    result = protected.clone()
    active = missing.clone()
    conflicts = torch.zeros(len(result), dtype=torch.long)
    while active.any():
        spare = feasible & ~result.any(1, keepdim=True)
        if (active & ~spare.any(2)).any():
            raise ValueError("no feasible coverage certificate")
        allowed = torch.where(active[..., None], spare, torch.arange(32) == 0)
        bid = draw(logits, allowed, h.mean(2), result.sum(2), 3)
        bids = F.one_hot(bid, 32).bool() & active[..., None]
        contenders = bids.transpose(1, 2)
        taken = contenders.any(2)
        allowed = torch.where(taken[..., None], contenders, torch.arange(22) == 0)
        winner = draw(logits.transpose(1, 2), allowed, h.mean(1), contenders.sum(2), 6)
        won = (F.one_hot(winner, 22).bool() & taken[..., None]).transpose(1, 2)
        if (won & ~bids).any() or (active.any(1) & ~taken.any(1)).any():
            raise ArithmeticError("invalid coverage assignment")
        result |= won
        active &= ~won.any(2)
        conflicts += active.sum(1)
    return result, conflicts


def sample(model, states, keys=None, *, replay=None):
    """None = deterministic deployment. Keys = exploration. Replay = teacher forcing."""
    n = len(states)
    if not n or (keys is not None and (len(keys) != n or replay is not None)):
        raise ValueError("invalid draw mode")
    x, value = model(states)
    d = Decision(value)
    traffic = model.traffic.prepare(states, x.detach())
    noise = None if keys is None else torch.tensor(np.stack([
        np.random.default_rng(key).random((49, 32)) for key in keys]))
    caps = torch.tensor(np.stack([s.caps for s in states]))
    need = torch.from_numpy(model.need)
    feasible = (caps[:, None] >= need[:, None]).all(-1)
    if (feasible.sum(2) < 22).any():
        raise ValueError("insufficient hosts for guaranteed coverage")
    masks, use, size, bits = catalog(tuple(map(tuple, model.need.tolist())),
                                     *caps.amax((0, 1)).tolist())
    within = (use[:, 0] <= caps[..., 0:1]) & (use[:, 1] <= caps[..., 1:2])
    empty = torch.zeros(n, 22, 32, dtype=torch.bool)

    def draw(logits, legal, h, count, kind):
        j = len(d.scores)
        slot = kind+43 if kind in (4, 5) else j
        u = None if noise is None else noise[:, slot, :logits.shape[1]]
        recorded = None if replay is None else replay[j]
        index, lp = choose(logits, legal, u, recorded)
        d.choices.append(index)
        d.scores.append(lp)
        if kind in (1, 5):
            outcomes = F.pad(masks[index], (0, 10))
        elif kind in (0, 4):
            outcomes = F.one_hot(index, 32).float()
        else:
            outcomes = F.one_hot(index, 32).float() * (legal.sum(-1) > 1)[..., None]
        d.baselines.append(model.baseline(h, kind, count, legal.sum(-1), outcomes))
        return index

    # Learned pair terms allow two stages on the same host to interact.
    # (sum z)^2 - sum z^2 contains only the distinct pairs.
    pairs = ((masks @ model.members).square() - masks @ model.members.square())*.5

    def columns(h, required, kind):
        hosts = h.mean(1)
        code = required.transpose(1, 2).long() @ (1 << torch.arange(22))
        allowed = within & ((bits & code[..., None]) == code[..., None])
        scores = (model.location(h).squeeze(-1).transpose(1, 2) @ masks.T
                  + model.interactions(hosts) @ pairs.T)
        scores = 20*torch.tanh(scores/20)
        logits, valid = cardinality_law(model.quantity(hosts), scores, allowed, size)
        k = draw(logits, valid, hosts, required.sum(1), kind)
        chosen = draw(scores, allowed & (size == k[..., None]), hosts, k, kind+1)
        return masks[chosen].transpose(1, 2).bool()

    draft = columns(model.decode(x, empty, empty, caps, traffic, 0), empty, 0)
    h = model.decode(x, draft, empty, caps, traffic, 1)
    logits = model.cover(h).squeeze(-1)
    missing = ~draft.any(2)
    # A masked placeholder has probability one and carries no policy gradient.
    dummy = (torch.arange(32) == 0)
    kept = draw(logits, torch.where(missing[..., None], dummy, draft), h.mean(2), draft.sum(2), 2)
    protected = F.one_hot(kept, 32).bool() & ~missing[..., None]
    required, conflicts = assign_missing(protected, missing, feasible, logits, h, draw)
    matrix = columns(model.decode(x, draft, required, caps, traffic, 2), required, 4)
    if (not matrix.any(2).all() or (matrix.long().transpose(1, 2) @ need > caps).any()
            or (required & ~matrix).any()):
        raise ArithmeticError("invalid deployment")
    if replay is not None and len(replay) != len(d.choices):
        raise ValueError("invalid trace length")
    d.diagnostics = [dict(draft_copies=row, missing=row.count(0), conflicts=changed)
                     for row, changed in zip(draft.sum(2).tolist(), conflicts.tolist())]
    if replay is None:
        d.forecast = model.traffic.project(traffic, matrix, True)
    return [Action(m.numpy(), lp) for m, lp in zip(matrix.byte().contiguous(), d.logp.detach().tolist())], d
