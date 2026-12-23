"""Masked autoregressive placement. The only hard masks are feasibility constraints."""
from dataclasses import dataclass
import numpy as np
import torch


def log_distribution(logits, mask):
    """Bound feasible log odds, preserving their ordering and the exact mask."""
    scores = logits.double().masked_fill(~mask, -torch.inf)
    peak = scores.amax(1, keepdim=True)
    relative = (scores-peak).masked_fill(~mask, 0.)
    stable = 16*torch.tanh(relative/16)
    return stable.masked_fill(~mask, -torch.inf).log_softmax(1)


def order_logp(priority, order):
    """Plackett-Luce likelihood of one permutation, stable at low temperatures."""
    ranked = priority.double().gather(1, torch.as_tensor(order, dtype=torch.long))
    normalizer = torch.logcumsumexp(ranked.flip(1), 1).flip(1)
    return (ranked-normalizer).sum(1)


def proximity(prefix, stage, linked, duration, common, demand):
    """Candidate paths to adjacent stages, accounting for existing alternatives."""
    result = []
    rows = np.arange(len(prefix))
    placed = prefix[rows, stage].astype(np.float32)
    for offset in (-1, 0, 1):
        peer = (stage+offset).clip(0, 21)
        neighbor = linked[stage, peer] & (stage+offset == peer)
        present = prefix[rows, peer]*neighbor[:, None]
        paths = duration.T if offset == 1 else duration
        count = present.sum(1, keepdims=True)
        mean = (present @ paths.T)/np.maximum(count, 1)
        near = np.where(present[:, None, :], paths, np.inf).min(2)
        result.extend([mean, np.where(count, near, 0)])
        if offset == 0:
            continue
        # Each candidate node is evaluated against all origins (or destinations).
        # For an entry stage, use the measured arrival distribution when present.
        weights = present.astype(np.float32)
        if offset == -1:
            weights = np.where(neighbor[:, None], weights, demand)
        weights = weights / np.maximum(weights.sum(1, keepdims=True), 1.e-8)
        best = np.where(placed[:, :, None], paths, np.inf).min(1)
        best = np.where(np.isfinite(best), best, paths.max(0))
        gain = np.maximum(best[:, None, :]-paths, 0)
        worst = np.where(weights[:, None, :] > 0,
                         np.minimum(best[:, None, :], paths), 0).max(2)
        overlap = np.einsum("ba,acd,bd->bc", weights, common[int(offset == 1)], placed)
        overlap /= np.maximum(1, placed.sum(1, keepdims=True))
        result.extend([present, (weights[:, None, :]*gain).sum(2), worst, overlap])
    return np.stack(result, axis=2)


@dataclass
class Action:
    action: np.ndarray
    logp: float


def adjacent_room(stage, prefix, room, need, linked):
    """Additional colocations that remain possible after selecting this host."""
    neighbors = stage[:, None] + np.array([-1, 1])
    peers = neighbors.clip(0, 21)
    valid = (neighbors == peers) & linked[stage[:, None], peers]
    free = room-need[stage, None]
    fits = (free[:, None] >= need[peers, None]).all(-1)
    occupied = prefix[np.arange(len(stage))[:, None], peers]
    return (valid[..., None] & fits & (occupied == 0)).transpose(0, 2, 1)


@dataclass
class Sample:
    states: list
    batch: np.ndarray
    stage: np.ndarray
    mask: np.ndarray
    features: np.ndarray
    finish: np.ndarray
    selected: np.ndarray
    prefix: np.ndarray
    old: np.ndarray
    temperature: float
    order: np.ndarray
    order_lp: np.ndarray

    def replay_order(self, model):
        valid = torch.tensor([bool(s.valid) for s in self.states])
        return order_logp(model.urgency(self.states)/self.temperature, self.order)*valid

    def replay(self, model):
        w, stop, cross = model(self.states)
        i, k = self.batch, self.stage
        edge = (w[i, k]*torch.from_numpy(self.features)).sum(2)
        peers = torch.bmm(cross[i, k, None], torch.from_numpy(self.prefix).float()).squeeze(1)
        end = (stop[i, k]*torch.from_numpy(self.finish)).sum(1, keepdim=True)
        logits = torch.cat((edge+peers, end), 1)
        prob = log_distribution(logits/self.temperature, torch.from_numpy(self.mask))
        return prob.gather(1, torch.from_numpy(self.selected)[:, None]).flatten()


@torch.no_grad()
def sample(model, states, keys, record=False):
    if not states or len(states) != len(keys):
        raise ValueError("one key per observation required")
    w, stop, cross = [v.numpy() for v in model(states)]
    linked = model.linked.numpy()
    duration = model.duration.numpy()*10
    common = model.common.numpy()
    demand = np.stack([np.expm1(s.demand[..., 2]) if s.valid else np.ones((8, 32))
                       for s in states])[:, model.service.numpy()]
    n = len(keys)
    need = model.need
    caps = np.stack([s.caps for s in states])
    # Each row fits on at least 22 empty hosts in this environment. At its first
    # selection at most 21 have been used. Verify this proof's premise at runtime.
    if ((caps[:, None] >= need[:, None]).all(-1).sum(-1) < len(need)).any():
        raise ValueError("coverage guarantee unavailable for these quotas")
    room = caps.copy()
    rng = [np.random.default_rng(key) for key in keys]
    orders = np.stack([r.random((33, 22)).argsort(1) for r in rng])
    coins = np.stack([r.random((33, 22)) for r in rng])
    temperature = 1. if model.training else model.temperature
    priority = model.urgency(states)/temperature
    # A single sampled ranking for all passes with measured demand. On the
    # initial empty state every order is equally likely and exogenous.
    noise = np.stack([r.gumbel(size=22) for r in rng])
    order = np.argsort(-(priority.numpy()+noise), axis=1)
    valid = np.array([bool(s.valid) for s in states])
    orders[valid] = order[valid, None, :]
    order_lp = order_logp(priority, order).numpy()*valid
    x = np.zeros((n, 22, 32), np.uint8)
    done = np.zeros((n, 22), bool)
    lp = order_lp.copy()
    tape = []
    for count in range(33):
        if done.all():
            break
        for j in range(22):
            rows = orders[:, count, j]
            i = np.flatnonzero(~done[np.arange(n), rows])
            if not len(i):
                continue
            k = rows[i]
            legal = (room[i] >= need[k, None]).all(-1) & (x[i, k] == 0)
            if count == 0 and not legal.any(1).all():
                raise ArithmeticError("no legal coverage")
            done[i, k] = ~legal.any(1)
            active = legal.any(1)
            if not active.any():
                continue
            i, k, legal = i[active], k[active], legal[active]
            prefix = x[i]
            used = 1-room[i]/caps[i]
            remain = (room[i]-need[k, None])/caps[i]
            # Scores depend on the prefix. No target replica count or target utilization.
            features = np.concatenate((np.ones((*legal.shape, 1)), used, remain,
                                       prefix.sum(1)[..., None]/8,
                                       proximity(prefix, k, linked, duration, common, demand[i, k]),
                                       adjacent_room(k, prefix, room[i], need, linked)),
                                      2).astype(np.float32)
            finish = np.column_stack((np.ones(len(i)), np.full(len(i), np.log1p(count)),
                                      np.full(len(i), count == 1), legal.mean(1))).astype(np.float32)
            logits = (w[i, k]*features).sum(2) + np.einsum("ij,ijk->ik", cross[i, k], prefix)
            logits = np.column_stack((logits, (stop[i, k]*finish).sum(1))).astype(float)
            mask = np.column_stack((legal, np.full(len(i), count > 0)))
            if not model.training:
                logits /= model.temperature
            law = log_distribution(torch.from_numpy(logits), torch.from_numpy(mask)).numpy()
            weights = np.exp(law)
            if not np.isfinite(logits).all() or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12):
                raise ArithmeticError(f"invalid choice distribution on pass {count} for {k.tolist()}")
            cdf = np.cumsum(weights, 1)
            u = np.minimum(coins[i, count, j]*cdf[:, -1], np.nextafter(cdf[:, -1], 0))
            choice = (cdf <= u[:, None]).sum(1).astype(np.int64)
            assert mask[np.arange(len(i)), choice].all()
            logp = np.log(weights[np.arange(len(i)), choice]/cdf[:, -1])
            lp[i] += logp
            if record:
                tape.append((i, k, mask, features, finish, choice, prefix, logp))
            end = choice == 32
            done[i[end], k[end]] = True
            a, b, c = i[~end], k[~end], choice[~end]
            room[a, c] -= need[b]
            x[a, b, c] = 1
    assert done.all() and x.any(2).all() and (x.transpose(0, 2, 1) @ need <= caps).all()
    actions = [Action(mat, float(p)) for mat, p in zip(x, lp)]
    replay = Sample(states, *(np.concatenate(t) for t in zip(*tape)),
                    temperature, order, order_lp) if record else None
    return actions, replay
