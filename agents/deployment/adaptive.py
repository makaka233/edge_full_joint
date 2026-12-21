"""Trainable coverage and identity action for the Agent-D graph policy."""
import math
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.deployment.agent_d import AgentD, Transition, features, targets, advantages
from agents.deployment.hierarchy import decision, NEED
from training.graph_attention import state


class Coverage(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.graph = actor
        self.log_odds = nn.Parameter(torch.zeros((), dtype=torch.double))
        self.spread = nn.Parameter(torch.tensor(5.5, dtype=torch.double))
        self.retain = nn.Parameter(torch.tensor([0., 5.0], dtype=torch.double))
        self.log_scale = nn.Parameter(torch.zeros(5, dtype=torch.double))

    def encode(self, inputs):
        return self.graph.encode(inputs)

    def forward(self, encoded, active, width):
        u, gate = self.graph(encoded, active, width)
        u = u*self.log_scale[5-int(math.log2(width))].clamp(-1, 1).exp()
        if width == 32:
            # Shared high-coverage component. All root and leaf choices
            # retain positive probability. No precomputed placements.
            u = torch.stack((u[0], u[1]+self.spread.clamp(-8, 8)))
            gate = gate*.25+torch.stack((self.log_odds*0, self.log_odds))
        return u, gate

    def keep_logit(self, ctx, caps):
        hist, old = ctx[:2]
        if len(hist) < 8 or not old.any(1).all() or (old.numpy().T @ NEED > caps).any():
            return None
        # Only observable bins from the most recent period, plus an explicit
        # zero-arrival case. No last action's simulation report or future demand.
        rate = torch.expm1(hist[-8:, :, :, 0]).sum()
        pending = torch.expm1(10*hist[-8:, :, :, 1]).sum()
        signal = (rate-pending)/(rate+pending).clamp_min(1e-12)
        return self.retain[0]+self.retain[1]*signal*2


def mixed_logp(gate, lp, matches):
    if gate is None:
        return lp
    fresh = F.logsigmoid(-gate)+lp
    return torch.logaddexp(F.logsigmoid(gate), fresh) if matches else fresh


def choose(actor, ctx, caps, rng=None, action=None, mode="policy"):
    gate = actor.keep_logit(ctx, caps)
    old = ctx[1].numpy().astype(np.uint8)
    keep = False
    if gate is not None and action is None:
        coin = rng.random()
        keep = mode == "hold" or (mode == "policy" and coin < gate.sigmoid().item())
        if keep:
            action = old
    x, lp, info = decision(actor, ctx, caps, rng, action)
    if gate is not None and mode == "hold":
        return x, lp*0, info
    if mode == "fresh":
        return x, lp, info
    return x, mixed_logp(gate, lp, np.array_equal(x, old)), info


def quality_weights(rows):
    """Negative reward-to-go for completed low-delay periods.

    The monitored objective is the expected number of good periods;
    unobserved periods earn no successes. Never impute a missing duration.
    """
    signals = []
    for row in rows:
        n = area = 0
        rewards = []
        for s in row["steps"]:
            now = s["report"]["arrived"]
            total = s["risk"]["area"]
            good = not s["risk"]["reason"] and now > n and total-area < now-n
            rewards.append(float(good))
            n, area = now, total
        if len(rewards) > 168:
            # The final decision is responsible for the complete settlement.
            a = row["steps"][166]
            rewards[167:] = [float(not row["f"] and n > a["report"]["arrived"]
                                    and area-a["risk"]["area"] < n-a["report"]["arrived"])]
        signals.append(-np.cumsum(rewards[::-1])[::-1])
    returns = np.zeros((len(rows), max(map(len, signals))))
    for i, s in enumerate(signals):
        returns[i, :len(s)] = s
    w = (returns-returns.mean(0))/(len(rows)-1)
    return torch.from_numpy(np.concatenate([v[:len(s)] for v, s in zip(w, signals)]))


def unit(v):
    return v/v.norm() if v.norm() > 1e-12 else torch.zeros_like(v)


class AdaptiveAgent(AgentD):
    def __init__(self, catalog, routes, cfg):
        super().__init__(catalog, routes, cfg)
        self.actor = Coverage(self.actor)
        # Distinct step sizes for the few distribution parameters and
        # the high-dimensional position network. One update per fresh batch.
        self.policy_optimizer = torch.optim.Adam([
            dict(params=[self.actor.log_odds], lr=.5),
            dict(params=[self.actor.spread, self.actor.retain, self.actor.log_scale], lr=.05),
            dict(params=self.actor.graph.parameters(), lr=.0003)], betas=(.8, .95))
        self.mode = "policy"

    def save(self):
        return dict(super().save(), policy_optimizer=self.policy_optimizer.state_dict())

    def restore(self, obj):
        super().restore(obj)
        self.policy_optimizer.load_state_dict(obj["policy_optimizer"])

    @torch.no_grad()
    def act(self, obs, valid, frame, period, rng, actor=None):
        if not 0 <= period < 168 or valid != min(24, period*8):
            raise ValueError("invalid observation horizon")
        ctx = state(obs, valid, frame, period)
        caps = tuple(map(tuple, frame[32:96].reshape(2, 32).T.astype(int)))
        x, lp, _ = choose(self.actor if actor is None else actor, ctx, caps, rng, mode=self.mode)
        return Transition(ctx, caps, x, lp.item(), features(ctx))

    def learn(self, rows, paths, outcomes):
        if self.mode != "policy" or any(len(t) != len(z.increments) for t, z in zip(paths, outcomes)):
            raise ValueError("wrong training policy or horizon")
        y = targets(outcomes)
        steps = [s for t in paths for s in t]
        ids = torch.tensor([i for i, path in enumerate(paths) for _ in path])
        inputs = torch.stack([s.features for s in steps])
        with torch.no_grad():
            values = self.value(inputs)
            w = torch.column_stack((advantages(y, values, ids), quality_weights(rows)))
        params = tuple(self.actor.parameters())
        scores, errors = [], []
        for s in steps:
            _, lp, _ = choose(self.actor, s.inputs, s.caps, action=s.action)
            errors.append(abs(lp.item()-s.logp))
            if not math.isfinite(lp.item()) or errors[-1] >= 1e-8:
                raise ArithmeticError("marginal action probability mismatch")
            gs = torch.autograd.grad(lp, params, allow_unused=True)
            scores.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                     for p, g in zip(params, gs)]))
        gradients = w.T @ torch.stack(scores)
        if not torch.isfinite(gradients).all():
            raise ArithmeticError("bad gradient")
        risk, delay, quality = map(unit, gradients)
        perf = quality+.20*delay
        joint = risk+perf-min(0., float(perf @ risk))*risk
        changes = dict(error=max(errors), norms=gradients.norm(dim=1).tolist(),
                       failures=int(y[:, 0].sum()), updated=bool(joint.any()))
        if joint.any():
            self.policy_optimizer.zero_grad(set_to_none=True)
            for p, g in zip(params, joint.split([p.numel() for p in params])):
                p.grad = g.view_as(p)
            self.policy_optimizer.step()
            with torch.no_grad():
                self.actor.log_odds.clamp_(-6, 6)
                self.actor.spread.clamp_(-8, 8)
                self.actor.retain.clamp_(-8, 8)
            if not all(torch.isfinite(p).all() for p in params):
                raise ArithmeticError("bad actor")
        weight = 1./torch.bincount(ids)[ids].double()
        for _ in range(self.cfg["value_steps"]):
            loss = ((self.value(inputs)-y[ids]).square().sum(1)*weight).sum()/len(y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.value.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
        return dict(changes, log_odds=self.actor.log_odds.item(),
                    spread=self.actor.spread.item(), retain=self.actor.retain.tolist(),
                    log_scale=self.actor.log_scale.tolist())
