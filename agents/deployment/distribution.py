"""One anchor per stage, then one cardinality and one unordered subset per stage."""
from dataclasses import dataclass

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
    coverage: torch.Tensor
    quantity: torch.Tensor
    placement: torch.Tensor
    forecast: object = None
    targets: object = None

    @property
    def logp(self):
        # Conditional on the two exogenous permutations, including anchor choices.
        return self.coverage + self.quantity + self.placement


def count_log_probs(logits, limit):
    """P(K=k) = probability of k continuations and then a stop, capped by availability."""
    if (limit < 0).any() or (limit > logits.shape[1]).any():
        raise ValueError("invalid cardinality")
    index = torch.arange(logits.shape[1]+1)
    survival = F.pad(F.logsigmoid(logits.double()).cumsum(1), (1, 0))
    stop = F.pad(F.logsigmoid(-logits.double()), (0, 1))
    logp = survival + torch.where(index < limit[:, None], stop, 0.)
    return logp.masked_fill(index > limit[:, None], -torch.inf)


def subset_tables(logits, legal, max_k):
    """E[b,j,k] is the sum of products of weights for k-subsets of nodes [0,j)."""
    scores = 6*torch.tanh(logits.double()/6)
    weights = scores.exp().masked_fill(~legal, 0)
    columns = [weights.new_ones((len(weights), weights.shape[1]+1))]
    for _ in range(max_k):
        # Group k-subsets by their last member. No permutation factor.
        columns.append(F.pad((weights * columns[-1][:, :-1]).cumsum(1), (1, 0)))
    return scores, weights, torch.stack(columns, dim=2)


def sample_subset(logits, legal, counts, uniforms):
    """Exact conditional sampling without replacement by backwards inclusion."""
    if (counts < 0).any() or (counts > legal.sum(1)).any():
        raise ValueError("impossible subset")
    scores, weights, table = subset_tables(logits, legal, int(counts.max()))
    rows = torch.arange(len(logits))
    z = table[rows, -1, counts]
    if not torch.isfinite(z).all() or (z <= 0).any():
        raise ArithmeticError("invalid partition")
    with torch.no_grad():
        selected = torch.zeros_like(legal)
        remain = counts.clone()
        for j in range(legal.shape[1]-1, -1, -1):
            if not remain.any():
                break
            previous = table[rows, j, (remain-1).clamp_min(0)]
            include = weights[:, j]*previous
            exclude = table[rows, j, remain]
            prob = include/(include+exclude)
            take = (remain > 0) & (uniforms[:, j] < prob)
            selected[:, j] = take
            remain -= take.long()
        if remain.any() or (selected & ~legal).any():
            raise ArithmeticError("invalid set")
    logp = (scores*selected).sum(1)-z.log()
    return selected, logp


def categorical(logp, uniform):
    if not torch.isfinite(logp.logsumexp(1)).all():
        raise ArithmeticError("invalid categorical law")
    with torch.no_grad():
        cdf = logp.exp().cumsum(1)
        total = cdf[:, -1]
        u = torch.minimum(uniform*total, torch.nextafter(total, torch.zeros_like(total)))
        index = (cdf <= u[:, None]).sum(1)
    chosen = logp[torch.arange(len(logp)), index]
    if not torch.isfinite(chosen).all():
        raise ArithmeticError("impossible categorical choice")
    return index, chosen


def sample(model, states, keys):
    if not states or len(states) != len(keys):
        raise ValueError("expected a random key per state")
    n = len(states)
    x, values = model(states)
    traffic = model.traffic.prepare(states, x.detach()) if model.flow_enabled else None
    random = [np.random.default_rng(k) for k in keys]
    orders = torch.tensor(np.stack([r.random((2, 22)).argsort(1) for r in random]))
    noise = torch.tensor(np.stack([r.random((22, 34)) for r in random]))
    need = torch.from_numpy(model.need)
    caps = torch.tensor(np.stack([s.caps for s in states]))
    if ((caps[:, None] >= need[:, None]).all(-1).sum(-1) < 22).any():
        raise ValueError("insufficient empty hosts for guaranteed coverage")
    free = caps.clone()
    rows = torch.arange(n)
    matrix = torch.zeros((n, 22, 32), dtype=torch.bool)
    coverage, count, placement = [], [], []
    for phase in range(2):
        for j in range(22):
            stage = orders[:, phase, j]
            cost = need[stage]
            legal = (free >= cost[:, None]).all(2) & ~matrix[rows, stage]
            h = model.decode(x, stage, matrix.float(), (free/caps).float())
            adjustment = None
            if traffic is not None:
                features = model.traffic.features(traffic, matrix, stage)
                adjustment = model.control(h, features)
            if phase == 0:
                # At most 21 hosts have been used before any anchor choice.
                scores = model.anchor(h).squeeze(-1).double()
                if adjustment is not None:
                    scores = scores + adjustment[..., 0].double()
                law = scores.masked_fill(~legal, -torch.inf).log_softmax(1)
                host, lp = categorical(law, noise[:, j, 0])
                chosen = F.one_hot(host, 32).bool()
                coverage.append(lp)
            else:
                number = model.quantity(h.mean(1))
                positions = model.location(h).squeeze(-1)
                if adjustment is not None:
                    positions = positions + adjustment[..., 1]
                    number = number + adjustment[..., 2:].mean(1)
                law = count_log_probs(number, legal.sum(1))
                k, lp = categorical(law, noise[:, j, 1])
                count.append(lp)
                chosen, lp = sample_subset(positions, legal, k, noise[:, j, 2:])
                placement.append(lp)
            matrix[rows, stage] |= chosen
            free -= chosen[..., None]*cost[:, None]
    if (free < 0).any() or not matrix.any(2).all():
        raise ArithmeticError("invalid layout")
    decision = Decision(values, *(torch.stack(items).sum(0) for items in (coverage, count, placement)))
    if not torch.isfinite(decision.logp).all() or (decision.logp > 1e-6).any():
        raise ArithmeticError("invalid action probability")
    if traffic is not None:
        decision.forecast = model.traffic.project(traffic, matrix, True)
    actions = [Action(m.numpy(), lp) for m, lp in zip(matrix.byte(), decision.logp.detach().tolist())]
    return actions, decision
