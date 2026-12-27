"""Short on-policy collection, supervised physical replay and joint KL publishing."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from agents.actor174 import (AREA, Readout, batch, prefixes, set_loss, divergence,
                             recover_features)
from agents.physics174 import Physical, Critic, scales

GROUPS = (704, 2288, 136, 168, 704, 2288, 32)
UNITS = scales()


def physical_loss(pred, actual):
    error = (pred-actual) / UNITS
    return torch.stack([F.smooth_l1_loss(e, torch.zeros_like(e))
                        for e in error.split(GROUPS, dim=-1)]).mean()


def label(info):
    return torch.tensor(np.concatenate((info["feedback"], info["dwell"])), dtype=torch.float32)


@dataclass
class Transition:
    path: object
    out: dict
    after: dict
    low: float = 0.
    target: float = 0.

    @property
    def cost(self):
        return self.out["cost"] / AREA


def returns(lanes, critic):
    with torch.no_grad():
        val = critic(batch([t.path.state for lane in lanes for t in lane])).tolist()
        last = critic(batch([lane[-1].after for lane in lanes])).tolist()
    for i, (a, b) in enumerate(lanes):
        a.low, b.low = val[2*i:2*i+2]
        b.target = b.cost + (0. if b.out["done"] else last[i])
        a.target = a.cost + b.target


def checked_step(loss, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(params, float('inf'), error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def interpolate(net, old, new, frac):
    with torch.no_grad():
        for key, param in net.named_parameters():
            param.copy_(torch.lerp(old[key], new[key], frac))


class Learner:
    def __init__(self, variant):
        self.variant = variant
        self.physics = Physical()
        self.behavior = deepcopy(self.physics).requires_grad_(False).eval()
        self.actor = Readout(variant)
        self.conditional = Readout(variant)
        self.critic = Critic()
        self.ap = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.pp = torch.optim.AdamW(self.physics.parameters(), lr=3e-4)
        self.vp = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.cp = torch.optim.Adam(self.conditional.parameters(), lr=3e-4)
        self.memory = deque(maxlen=4096)

    def state(self):
        return {k: v.state_dict() for k, v in vars(self).items()
                if hasattr(v, "state_dict")} | {"memory": self.memory}

    def restore(self, data):
        for k, v in data.items():
            if k == "memory":
                self.memory = v
            else:
                getattr(self, k).load_state_dict(v)

    def train_physics(self, lanes, pair, rng):
        items = [t for lane in lanes for t in lane]
        for t in items:
            self.memory.append((t.path.state, torch.from_numpy(t.path.x), label(t.out)))
        recent = list(self.memory)[-10:]
        full_ids = [2*pair, 2*pair+1, 8, 9]
        stats = []
        for _ in range(5):
            # Reuse only completed placements across behavior versions.
            full = [recent[i] for i in full_ids] + [
                self.memory[i] for i in rng.integers(0, len(self.memory), 12)]
            pred, _ = self.physics.decode(self.physics.encode(batch([v[0] for v in full])),
                                          torch.stack([v[1] for v in full]).float(),
                                          torch.ones(16, 32), torch.zeros(16, dtype=torch.long))
            y = torch.stack([v[2] for v in full])
            lf = physical_loss(pred, y)
            lp = physical_loss(pred[:2]-pred[2:4], y[:2]-y[2:4])
            self.pp.zero_grad(set_to_none=True)
            (lf+lp).backward()
            # 16 fresh examples x eight stratified prefix depths. Four small
            # chunks cap autograd memory. Each chunk shares its static encoding.
            pre = 0.
            for indices in rng.integers(0, 10, (4, 4)):
                codes = self.physics.encode(batch([recent[i][0] for i in indices]))
                enc = {k: v.repeat_interleave(8, dim=0) for k, v in codes.items()}
                args = [prefixes(items[i].path, 4*np.arange(8)+rng.integers(0, 4, 8))
                        for i in indices]
                out, _ = self.physics.decode(enc, *(torch.cat(v) for v in zip(*args)))
                ypre = torch.stack([recent[i][2] for i in indices]).repeat_interleave(8, 0)
                partial = physical_loss(out, ypre) / 4
                pre += float(partial.detach())
                partial.backward()
            torch.nn.utils.clip_grad_norm_(self.physics.parameters(), float("inf"),
                                           error_if_nonfinite=True)
            self.pp.step()
            stats.append([float(lf.detach()), pre, float(lp.detach())])
        return dict(zip(("full_loss", "prefix_loss", "pair_loss"), np.mean(stats, axis=0).tolist()))

    def train_value(self, lanes, pair, rng):
        items = [t for lane in lanes for t in lane]
        target = torch.tensor([t.target for t in items], dtype=torch.float32)
        for _ in range(4):
            # Lane weights: the selected trajectory and its sibling get half each.
            draw = rng.integers(0, 8, 16)
            ids = [int(i if i//2 != pair or rng.integers(2) else 8+i%2) for i in draw]
            inp = batch([items[i].path.state for i in ids + [2*pair+1, 9]])
            value = self.critic(inp)
            mse = F.mse_loss(value[:16], target[ids])
            delta = (value[-2]-value[-1] - (target[2*pair+1]-target[9]))**2
            checked_step(mse+delta, self.vp)
        return dict(critic_loss=float(mse.detach()), delta_loss=float(delta.detach()),
                    mean_V=float(np.mean([v.low for v in items])), mean_G=float(target.mean()))

    def prepare(self, lanes, pair, split):
        # Score derivatives are evaluated before any update. The value and
        # physical control variates have no derivative in the actor objective.
        objectives, regression = [], []
        for i, traj in enumerate(lanes):
            twin = 4 if i == pair else pair if i == 4 else None
            for j, t in enumerate(traj):
                difference = None if twin is None else t.target-lanes[twin][j].target
                loss, reg = set_loss(self.actor, self.conditional, t.path, t.target, t.low,
                                     difference, 0 if j else split)
                objectives.append(loss * (0.125 if twin is None else .0625))
                regression.append(reg)
        old_actor = deepcopy(self.actor.state_dict())
        old_adam = deepcopy(self.ap.state_dict())
        norm = checked_step(sum(objectives), self.ap)
        cv = torch.stack(regression).mean()
        checked_step(cv, self.cp)
        return old_actor, old_adam, norm, float(cv.detach())

    def publish(self, paths, old_actor, old_adam, limit=.002):
        """Hold old behavior, backtrack the combined policy including physical features."""
        candidate = deepcopy(self.actor.state_dict())
        base = deepcopy(self.behavior.state_dict())
        learned = self.physics.state_dict()
        for j in range(10):
            frac = .5**j
            interpolate(self.actor, old_actor, candidate, frac)
            interpolate(self.behavior, base, learned, frac)
            features = [recover_features(self.behavior, path, self.variant) for path in paths]
            kl, worst, spread = divergence(self.actor, paths, features)
            if -1e-8 <= kl <= limit:
                dx = sum(float((v-old_actor[k]).double().square().sum())
                         for k, v in self.actor.state_dict().items())**.5
                return dict(kl=kl, max_kl=worst, fraction=frac, actor_step=dx,
                            logp_change_sd=spread)
        self.actor.load_state_dict(old_actor)
        self.ap.load_state_dict(old_adam)
        self.behavior.load_state_dict(base)
        return dict(kl=0., max_kl=0., fraction=0., actor_step=0., logp_change_sd=0.)

    def update(self, lanes, pair, split, rng):
        start = perf_counter()
        returns(lanes, self.critic)
        old, opt, grad, cv = self.prepare(lanes, pair, split)
        now = perf_counter()
        metrics = dict(actor_s=now-start, grad_norm=grad, conditional_loss=cv)
        metrics.update(self.train_physics(lanes, pair, rng))
        stats = perf_counter()
        metrics.update(physics_s=stats-now)
        metrics.update(self.train_value(lanes, pair, rng))
        metrics.update(critic_s=perf_counter()-stats)
        check = perf_counter()
        paths = [t.path for lane in lanes[:4] for t in lane]
        metrics.update(self.publish(paths, old, opt))
        metrics.update(kl_s=perf_counter()-check)
        return metrics
