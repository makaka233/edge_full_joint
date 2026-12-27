"""On-policy two-period updates for REBUILD175. No simulated labels in the return."""
from dataclasses import dataclass
from collections import deque
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn

from agents.actor175 import Policy, loss, divergence
from agents.physics175 import Physical, physical_loss
from agents.physics174 import pack as pack_boundary

AREA = 1e6
GROUPS = (704, 2288, 136, 168, 704, 2288, 32)
GROUP_INDEX = torch.repeat_interleave(torch.arange(len(GROUPS)), torch.tensor(GROUPS))


def pack(obs, previous, variant):
    state = pack_boundary(obs, previous, variant)
    state["carry"] = torch.tensor(obs["carry"], dtype=torch.float32)
    if variant == "L":
        state["carry"].zero_()
    state["t"] = torch.tensor(float(obs["t"]))
    return state


def batch(items):
    return {k: torch.stack([item[k] for item in items]) for k in items[0]}


@dataclass
class Transition:
    path: object
    out: dict
    after: dict
    full: dict
    low: float = 0.
    target: float = 0.
    phys_y: object = None
    labels: object = None

    @property
    def cost(self):
        return self.out["cost"]/AREA


class Value(nn.Module):
    """Remaining exposure times a lagged empirical rate plus a state correction."""
    def __init__(self):
        super().__init__()
        self.register_buffer("rate", torch.zeros(()))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("seen", torch.zeros(()))
        self.stage = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 2))
        self.body = nn.Sequential(nn.Linear(22*136*2+32*8*24+168+3+32*3+104*3+704+3296, 96),
                                  nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 32),
                                  nn.SiLU(), nn.Linear(32, 1))
        nn.init.normal_(self.body[-1].weight, std=.001)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, s):
        left = 168. - s["t"]
        h = s["h"].clamp_min(0).log1p()
        carry = s["carry"].clamp_min(0).log1p()
        remaining = s["residual"].clamp_min(0).log1p()
        feat = torch.cat([self.stage(carry).flatten(1), h.flatten(1), remaining.flatten(1),
                          s["nodes"].log1p().flatten(1), s["links"].log1p().flatten(1),
                          s["previous"].flatten(1), s["feedback"].clamp_min(0).log1p(),
                          torch.stack((left/168., carry.sum((1, 2, 3)).log1p(),
                                       remaining.sum(1).log1p()), -1)], -1)
        return self.rate*left + self.scale*self.body(feat).squeeze(-1)

    @torch.no_grad()
    def calibrate(self, costs):
        # Do not let observations from the current batch enter its baseline.
        self.seen.add_(1.)
        w = max(1./float(self.seen), .04)
        self.rate.lerp_(costs.mean(), w)
        self.scale.lerp_(costs.square().mean().sqrt().clamp_min(1.), w)


def _step(opt, module, objective):
    opt.zero_grad(set_to_none=True)
    objective.backward()
    norm = nn.utils.clip_grad_norm_(module.parameters(), 5., error_if_nonfinite=True)
    opt.step()
    return float(norm)


class Learner:
    def __init__(self, variant):
        self.variant = variant
        self.policy, self.physics, self.critic = Policy(variant), Physical(), Value()
        self.actor_opt = torch.optim.Adam([{"params":self.policy.actor.parameters(), "lr":.00065},
                                          {"params":self.policy.prefix.parameters(), "lr":.00045}])
        self.world_opt = torch.optim.AdamW(self.physics.parameters(), lr=.002, weight_decay=1e-4)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=.002)
        self.recent = deque(maxlen=100)
        self.moments = deque(maxlen=24)

    def state(self):
        return {**{name: obj.state_dict() for name, obj in vars(self).items()
                   if isinstance(obj, (nn.Module, torch.optim.Optimizer))},
                "recent": self.recent, "moments": self.moments}

    def restore(self, saved):
        for name, x in saved.items():
            if name in ("recent", "moments"):
                setattr(self, name, x)
            else:
                getattr(self, name).load_state_dict(x)

    def beta(self):
        if len(self.moments) < 4 or self.variant == "L":
            return torch.zeros(len(GROUPS))
        dot, norm = torch.stack(list(self.moments)).sum(0)
        return (dot/(2*norm.clamp_min(1.e-12))).clamp(0, 1).float()

    @torch.no_grad()
    def returns(self, lanes):
        steps = [t for lane in lanes for t in lane]
        v = self.critic(batch([t.path.state for t in steps]))
        tail = self.critic(batch([b.after for a, b in lanes]))
        for i, (a, b) in enumerate(lanes):
            a.low, b.low = float(v[2*i]), float(v[2*i+1])
            b.target = b.cost + (0. if b.out["done"] else float(tail[i]))
            a.target = a.cost + b.target
        return steps

    def train_policy(self, steps, pair, split):
        old = deepcopy(self.policy.state_dict())
        old_opt = deepcopy(self.actor_opt.state_dict())
        self.actor_opt.zero_grad(set_to_none=True)
        pg = aux = 0.
        for k, t in enumerate(steps):
            i, j = divmod(k, 2)
            paired = i in (pair, 4)
            w = .0625 if paired else .125
            sibling = steps[2*(4 if i == pair else pair)+j]
            delta = t.target-sibling.target if paired else None
            a, b = loss(self.policy, t.path, t.target, t.low, t.phys_y, difference=delta,
                        split=split if j == 0 else 0,
                        raw_cost=float(t.labels["boundary_dwell"].double().sum())/AREA)
            (w*(a/1000. + b)).backward()
            pg += w*float(a.detach())
            aux += w*float(b.detach())
        norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), 5., error_if_nonfinite=True)
        pnorm = nn.utils.clip_grad_norm_(self.policy.prefix.parameters(), 5., error_if_nonfinite=True)
        self.actor_opt.step()
        proposed = deepcopy(self.policy.state_dict())
        paths = [t.path for t in steps]
        with torch.no_grad():
            for j in range(12):
                ratio = 2.**-j
                if j:
                    self.policy.load_state_dict({k: torch.lerp(x, proposed[k], ratio)
                                                 if x.is_floating_point() else x
                                                 for k, x in old.items()})
                kl, peak, sd = map(float, divergence(self.policy, paths))
                if -1.e-5 <= kl <= .12 and peak <= .6 and sd <= 1.:
                    break
            else:
                self.policy.load_state_dict(old)
                self.actor_opt.load_state_dict(old_opt)
                ratio = kl = peak = sd = 0.
        return dict(pg=pg, prefix=aux, policy_norm=float(norm), prefix_norm=float(pnorm), fraction=ratio,
                    joint_kl=kl, max_kl=peak, log_change_sd=sd)

    def train_value(self, steps, pair):
        obs = batch([t.path.state for t in steps])
        target = torch.tensor([t.target for t in steps], dtype=torch.float32)
        diff = target - torch.tensor([t.low for t in steps])
        w = target.new_full((10,), .125)
        w[[2*pair, 2*pair+1, 8, 9]] = .0625
        for _ in range(4):
            residual = (self.critic(obs)-target)/self.critic.scale
            contrast = residual[2*pair+1]-residual[9]
            obj = (residual.square()*w).sum() + .125*contrast.square()
            norm = _step(self.value_opt, self.critic, obj)
        self.critic.calibrate(torch.tensor([t.cost for t in steps[:8]], dtype=torch.float32))
        return dict(critic=float(obj.detach()), value_norm=norm, td_bias=float(diff@w),
                    value_rate=float(self.critic.rate), value_scale=float(self.critic.scale),
                    target=float(target@w), value=float((target-diff)@w))

    def train_physics(self, steps, pair, rng):
        rows = [(t.full, torch.tensor(t.path.x, dtype=torch.float32), t.labels) for t in steps]
        order = [2*pair, 8] + [j for j in range(10) if j not in (2*pair, 8)]
        losses = []
        for k in range(3):
            subset = [rows[j] for j in order]
            if self.recent and k:
                ix = rng.choice(len(self.recent), 6, replace=False)
                subset = subset[:2] + [subset[2+i] for i in range(k-1,8,2)] + [self.recent[i] for i in ix]
            state, x, y = zip(*subset)
            pred = self.physics(batch(state), torch.stack(x))
            obj, metrics = physical_loss(pred, batch(y), [(0, 1)])
            norm = _step(self.world_opt, self.physics, obj)
            losses.append(float(obj.detach()))
        self.recent.extend(rows)
        return dict(world_losses=losses, world_norm=norm,
                    terms={k:float(v) for k,v in metrics.items()})

    def update(self, lanes, pair, split, rng):
        start = perf_counter()
        steps = self.returns(lanes)
        log = self.train_policy(steps, pair, split)
        log["policy_s"] = perf_counter()-start
        log.update(self.train_value(steps, pair))
        start = perf_counter()
        log.update(self.train_physics(steps, pair, rng))
        log["physical_s"] = perf_counter()-start
        return log
