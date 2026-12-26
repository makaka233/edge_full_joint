"""Finite-horizon on-policy updates. One complete, settled task per version."""
from dataclasses import dataclass
from copy import deepcopy
import math

import numpy as np
import torch
from torch.nn import functional as F

from .physics import N, R, SPLITS, tensor
from .policy import Action


@dataclass
class Period:
    obs: dict
    action: Action
    feedback: np.ndarray
    cost: float


@dataclass(frozen=True)
class Settings:
    periods: int = 168
    request_scale: float = 1.e8
    positions: int = 32
    actor_lr: float = .000002
    physics_lr: float = .00001
    critic_lr: float = .001
    kl: float = .003
    max_delta: float = .1
    checks: int = 3
    # Start at zero. Only use coefficients validated on separate frozen tasks.
    cost_control: float = 0.
    physical_control: float = 0.


def exclusive_suffix(increments, later):
    return (increments.flip(0).cumsum(0).flip(0) - increments) + later


def per_bit_kl(old, new):
    return F.softplus(new) - F.softplus(old) - old.sigmoid() * (new-old)


def contrast_score(m, d, target, centered, variance):
    # Conditional risk improvement vs predicting zero, on the frozen policy.
    score = 2*centered[:, None]*d*(target-m) - variance[:, None]*d.square()
    return torch.stack([a.mean() for a in score.split(SPLITS, dim=1)])


def actor_weight(cost, value, contrast, centered, later, coeff):
    increments = centered * contrast
    corrected = cost - coeff * exclusive_suffix(increments, later)
    return corrected - value, corrected, later + increments.sum()


def free_sample(rng, count, max_positions):
    if not count:
        return torch.empty(0, dtype=torch.long)
    return torch.from_numpy(np.sort(rng.choice(count, min(count, max_positions), replace=False)))


def check_finite(parameters):
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
        raise FloatingPointError("non-finite training gradient")


class Learner:
    def __init__(self, model, config=Settings()):
        self.model = model
        self.cfg = config
        # No first moment for the policy, so its proposal is a downhill direction.
        self.actor_opt = torch.optim.RMSprop(model.actor.parameters(), lr=config.actor_lr,
                                             alpha=.95, eps=1e-8)
        self.physics_opt = torch.optim.Adam(model.physics.parameters(), lr=config.physics_lr)
        self.value_opt = torch.optim.Adam(model.critic.parameters(), lr=config.critic_lr)

    def state(self):
        return {k: getattr(self, k).state_dict() for k in
                ("model", "actor_opt", "physics_opt", "value_opt")}

    def _physics_loss(self, row, ids, centered, frozen_d, target, rng):
        order, bits, _ = row.action.unpack()
        sub = free_sample(rng, len(ids), self.cfg.positions)
        if not len(sub):
            return None
        phys = self.model.physics
        m, d, _ = phys.replay(phys.encode(row.obs, order), order, bits, ids[sub])
        label = target
        if self.cfg.physical_control:
            increments = centered.float()[:, None] * frozen_d
            suffix = exclusive_suffix(increments, 0.)
            label = label - self.cfg.physical_control * suffix[sub]
        # Uniform sampling among free positions. Restore the FULL sum with K/s.
        residual = m + centered[sub].float()[:, None] * d - label
        return residual.square().mean(1).sum() * (len(ids) / len(sub))

    def _gradients(self, rows, rng, report):
        model, cfg = self.model, self.cfg
        model.zero_grad(set_to_none=True)
        tmax = len(rows)
        denom = N * tmax  # fixed, independent of the sampled count of free actions
        advantages = [None] * tmax
        costs = np.cumsum([r.cost / cfg.request_scale for r in reversed(rows)],
                          dtype=np.float64)[::-1]
        later = 0.
        value_sum = phys_loss = contrast_loss = bias = replay_error = 0.
        scores = torch.zeros(4, dtype=torch.float64)
        for t in reversed(range(tmax)):
            row = rows[t]
            _, bits, ids = row.action.unpack()
            if not len(ids):
                advantages[t] = torch.empty(0, dtype=torch.float64)
                continue
            ell, v, dc, m, d = model.replay(row.obs, row.action, values=True)
            old = torch.from_numpy(row.action.logits)[ids].double()
            replay_error = max(replay_error, float((ell.detach().double()-old).abs().max()))
            if replay_error > 2.e-5:
                raise RuntimeError(f"causal replay changed rollout logits: {replay_error}")
            p = old.sigmoid()
            a = bits[ids].double() - p
            adv, target, later = actor_weight(float(costs[t]), v.detach().double(),
                                              dc.detach().double(), a, later, cfg.cost_control)
            advantages[t] = adv
            # At the behaviour parameters, d log pi / d ell = x - p.
            (ell.double() @ (adv*a) / denom).backward()
            # Fit V and dG with the same complete, untruncated real cost.
            cv_error = v.double() + a*dc.double() - target
            (cv_error.square().sum() / denom).backward()
            value_sum += float(v.detach().mean())
            bias += float(v.detach().mean()) - costs[t]
            contrast_loss += float(cv_error.detach().square().mean())
            true_f = tensor(row.feedback) / model.physics.encoder.units
            scores += contrast_score(m, d, true_f, a, p*(1-p))
            phys = self._physics_loss(row, ids, a, d, true_f, rng)
            (phys / denom).backward()
            phys_loss += float(phys.detach()) / denom
            if (tmax-t) % 16 == 0:
                report("backward", completed=tmax-t, total=tmax)
        check_finite(model.parameters())
        active = [p.grad for p in model.actor.parameters() if p.grad is not None]
        grad = torch.nn.utils.parameters_to_vector(active) if active else torch.zeros(1)
        if not torch.isfinite(grad.norm()):
            raise FloatingPointError("actor gradient unavailable")
        report("gradient", norm=float(grad.norm()), replay_max=replay_error,
               mean_mc=float(costs.mean()), mean_value=value_sum/tmax,
               value_bias=bias/tmax, conditional_mse=contrast_loss/tmax,
               physical_loss=phys_loss, contrast_scores=(scores/tmax).tolist())
        return advantages

    @torch.no_grad()
    def _check(self, rows, advantages):
        divergences, ratios = [], []
        predicted = max_delta = 0.
        for row, advantage in zip(rows, advantages):
            _, bits, ids = row.action.unpack()
            if not len(ids):
                divergences.append(0.)
                continue
            old = torch.from_numpy(row.action.logits)[ids].double()
            new = self.model.replay(row.obs, row.action).double()
            if not torch.isfinite(new).all():
                return dict(accepted=False, reason="nonfinite")
            delta = new-old
            max_delta = max(max_delta, float(delta.abs().max()))
            if max_delta > self.cfg.max_delta:
                return dict(accepted=False, reason="logit", max_change=max_delta)
            divergences.append(float(per_bit_kl(old, new).sum()))
            log_r = bits[ids]*delta + F.softplus(old)-F.softplus(new)
            ratios.append(float(log_r.sum()))
            predicted += float(advantage @ log_r.expm1())
        kl = float(np.mean(divergences))
        accepted = kl <= self.cfg.kl and predicted < 0.
        return dict(accepted=accepted, kl=kl, kl95=float(np.quantile(divergences, .95)),
                    max_change=max_delta, surrogate=predicted,
                    log_ratio_range=[min(ratios, default=0.), max(ratios, default=0.)])

    def update(self, rows, rng, report):
        if len(rows) != self.cfg.periods or any(
                r.obs["t"] != i or not math.isfinite(r.cost) or r.cost < 0
                for i, r in enumerate(rows)):
            raise ValueError("expected an ordered complete task, including settlement")
        adv = self._gradients(rows, rng, report)
        self.value_opt.step()
        # Critic is disjoint. Both other modules affect the actual policy.
        modules = (self.model.actor, self.model.physics)
        opts = (self.actor_opt, self.physics_opt)
        before = [deepcopy(m.state_dict()) for m in modules]
        opt_before = [deepcopy(o.state_dict()) for o in opts]
        for o in opts:
            o.step()
        after = [deepcopy(m.state_dict()) for m in modules]
        for trial in range(self.cfg.checks):
            # Try joint steps first. Reserve a pure policy step if fitting F
            # moves the policy against the sampled long-run cost gradient.
            scale = .5 ** trial
            phys_scale = 0. if trial == self.cfg.checks-1 else scale
            for j, amount in enumerate((scale, phys_scale)):
                modules[j].load_state_dict({
                    k: torch.lerp(v, after[j][k], amount) for k, v in before[j].items()})
            audit = self._check(rows, adv)
            report("candidate", index=trial+1, scale=scale, physics_scale=phys_scale, **audit)
            if audit["accepted"]:
                if not phys_scale:
                    self.physics_opt.load_state_dict(opt_before[1])
                return True
        for module, opt, weights, buffers in zip(modules, opts, before, opt_before):
            module.load_state_dict(weights)
            opt.load_state_dict(buffers)
        return False
