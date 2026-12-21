"""On-policy Monte Carlo actor-critic for constrained deployment."""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from agents.deployment.hierarchy import decision, NEED
from training.deployment_feedback import NOMINAL
from training.graph_attention import Actor, state


@dataclass
class Transition:
    inputs: tuple
    caps: tuple
    action: np.ndarray
    logp: float
    features: torch.Tensor


def features(inputs):
    """Fixed-size value inputs. No future observations or audit state."""
    hist, old, node, work, link, clock = inputs
    history = torch.cat((hist.mean(0), hist[-1]), -1) if len(hist) else node.new_zeros(32, 8, 4)
    return torch.cat([history.flatten(), old.flatten(), node.flatten(),
                      work.flatten(), link, clock])


class Value(nn.Module):
    """Failure probability and two success-weighted contributions, state only."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2039, 64), nn.LayerNorm(64), nn.Tanh(),
                                  nn.Linear(64, 32), nn.Tanh())
        self.out = nn.Linear(32, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        z = self.out(self.body(x))
        return torch.cat([z[:, :1].sigmoid(), z[:, 1:]], dim=1)


def targets(outcomes):
    if len(outcomes) < 2 or len({o.horizon for o in outcomes}) != 1:
        raise ValueError("require independent episodes of the same horizon")
    if any(o.failure is None for o in outcomes):
        raise ValueError("incomplete batch")
    scale = NOMINAL*outcomes[0].horizon
    # Zero contributions on failure, not a zero delay label.
    return torch.tensor([[1., 0., 0.] if o.failure else
                         [0., o.area/(100*scale), o.arrivals/scale] for o in outcomes],
                        dtype=torch.float64)


def advantages(y, values, ids):
    """Frozen baselines. Other trajectories supply independent multipliers."""
    n = len(y)
    f, a, m = y.T
    q = int((f == 0).sum())
    r = (y[ids]-values)/n
    risk = r[:, 0] if 0 < q < n else torch.zeros_like(r[:, 0])
    delay = (r[:, 1]*(m.sum()-m[ids])-r[:, 2]*(a.sum()-a[ids]))/(n-1)
    if q < 2:
        delay = torch.zeros_like(delay)
    return torch.stack((risk, delay), 1)


def combine(risk, delay):
    """Return a unit descent gradient. Never project the risk gradient out."""
    def unit(x):
        return x/x.norm() if x.norm() > 1e-12 else torch.zeros_like(x)
    if not torch.isfinite(risk).all() or not torch.isfinite(delay).all():
        raise ArithmeticError("nonfinite gradient")
    r, d = unit(risk), unit(delay)
    c = float(r @ d)
    gradient = unit(r+d-min(c, 0.)*r)
    if float(gradient @ r) < -1e-10:
        raise ArithmeticError("risk projection failed")
    return gradient, dict(risk=float(risk.norm()), delay=float(delay.norm()),
                          cosine=c if r.any() and d.any() else None, projected=c < 0,
                          alignment=float(gradient @ r))


class AgentD:
    """The actor takes one decision per real deployment boundary."""
    def __init__(self, catalog, routes, cfg):
        np.testing.assert_array_equal(catalog.stages[:, 6:], NEED)
        self.cfg = cfg
        # Keep RNG initialization independent of the calling process.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["seed"])
            self.actor = Actor(catalog, routes, "gat").double()
            self.value = Value().double()
        self.optimizer = torch.optim.Adam(self.value.parameters(), lr=cfg["value_lr"])

    def save(self):
        return dict(actor=self.actor.state_dict(), value=self.value.state_dict(),
                    optimizer=self.optimizer.state_dict())

    def restore(self, obj):
        self.actor.load_state_dict(obj["actor"])
        self.value.load_state_dict(obj["value"])
        self.optimizer.load_state_dict(obj["optimizer"])

    @torch.no_grad()
    def act(self, obs, valid, frame, period, rng, actor=None):
        if not 0 <= period < 168 or valid != min(24, period*8):
            raise ValueError("invalid observation horizon")
        ctx = state(obs, valid, frame, period)
        caps = tuple(map(tuple, frame[32:96].reshape(2, 32).T.astype(int)))
        x, logp, _ = decision(self.actor if actor is None else actor, ctx, caps, rng)
        return Transition(ctx, caps, x, logp.item(), features(ctx))

    def propose(self, trajectories, outcomes):
        if len(trajectories) != len(outcomes) or any(
                len(t) != len(o.increments) for t, o in zip(trajectories, outcomes)):
            raise ValueError("action and reward counts differ")
        y = targets(outcomes)
        steps = [step for path in trajectories for step in path]
        ids = torch.tensor([i for i, path in enumerate(trajectories) for _ in path])
        inputs = torch.stack([s.features for s in steps])
        with torch.no_grad():
            v = self.value(inputs)
            w = advantages(y, v, ids)
        params = tuple(self.actor.parameters())
        scores, errors = [], []
        for step in steps:
            _, lp, _ = decision(self.actor, step.inputs, step.caps, action=step.action)
            err = abs(lp.item()-step.logp)
            if err >= 1e-8:
                raise ArithmeticError("off-policy action or likelihood mismatch")
            errors.append(err)
            deriv = torch.autograd.grad(lp, params, allow_unused=True)
            scores.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                     for p, g in zip(params, deriv)]))
        raw = w.T @ torch.stack(scores)
        grad, stats = combine(*raw)
        candidate = None
        if grad.any():
            candidate = deepcopy(self.actor)
            with torch.no_grad():
                for p, s in zip(candidate.parameters(), grad.split([p.numel() for p in params])):
                    p.add_(s.view_as(p), alpha=-self.cfg["step_length"])
                change = parameters_to_vector(candidate.parameters())-parameters_to_vector(params)
                if not torch.isfinite(change).all() or float(change @ raw[0]) > 1e-10:
                    raise ArithmeticError("invalid actor update")
        # Each trajectory has equal total weight in the baseline regression.
        weight = 1./torch.bincount(ids)[ids].double()
        for _ in range(self.cfg["value_steps"]):
            loss = ((self.value(inputs)-y[ids]).square().sum(1)*weight).sum()/len(y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.value.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
        with torch.no_grad():
            mse = lambda z: ((z-y[ids]).square()*weight[:, None]).sum(0)/len(y)
            post = mse(self.value(inputs))
            if not torch.isfinite(post).all():
                raise ArithmeticError("invalid critic")
            stats.update(log_error=max(errors), before=mse(v).tolist(), after=post.tolist(),
                         value_steps=self.cfg["value_steps"], actions=len(ids),
                         failures=int(y[:, 0].sum()))
        return candidate, stats
