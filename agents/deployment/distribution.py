"""Masked autoregressive placement. The only hard masks are feasibility constraints."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class Action:
    action: np.ndarray
    logp: float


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

    def replay(self, model):
        w, stop, cross = model(self.states)
        i, k = self.batch, self.stage
        edge = (w[i, k]*torch.from_numpy(self.features)).sum(2)
        peers = torch.bmm(cross[i, k, None], torch.from_numpy(self.prefix).float()).squeeze(1)
        end = (stop[i, k]*torch.from_numpy(self.finish)).sum(1, keepdim=True)
        logits = torch.cat((edge+peers, end), 1)
        prob = logits.masked_fill(~torch.from_numpy(self.mask), -torch.inf).log_softmax(1)
        return prob.gather(1, torch.from_numpy(self.selected)[:, None]).flatten()


@torch.no_grad()
def sample(model, states, keys, record=False):
    if not states or len(states) != len(keys):
        raise ValueError("one key per observation required")
    w, stop, cross = [v.numpy() for v in model(states)]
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
    x = np.zeros((n, 22, 32), np.uint8)
    done = np.zeros((n, 22), bool)
    lp = np.zeros(n)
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
                                       prefix.sum(1)[..., None]/8), 2).astype(np.float32)
            finish = np.column_stack((np.ones(len(i)), np.full(len(i), np.log1p(count)),
                                      np.full(len(i), count == 1), legal.mean(1))).astype(np.float32)
            logits = (w[i, k]*features).sum(2) + np.einsum("ij,ijk->ik", cross[i, k], prefix)
            logits = np.column_stack((logits, (stop[i, k]*finish).sum(1))).astype(float)
            mask = np.column_stack((legal, np.full(len(i), count > 0)))
            logits[~mask] = -np.inf
            weights = np.exp(logits-logits.max(1, keepdims=True))
            if not np.isfinite(weights).all() or not (weights[mask] > 0).all():
                raise ArithmeticError("invalid categorical weights")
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
    replay = Sample(states, *(np.concatenate(t) for t in zip(*tape))) if record else None
    return actions, replay
