"""On-policy paired scores, randomized full-run correction and KL line search."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch


def _finite(x):
    if not torch.isfinite(x).all().item():
        raise FloatingPointError("Non-finite REBUILD204 tensor")
    return x


def pair(log1, log2, k, c1, c2, b):
    """Cost score, for two conditionally independent tails after k shared groups.

    The split is fixed or a stopping time. b must be fixed before sampling the
    shared prefix. Both paths include their actual STOP and any forced choices.
    """
    if log1.ndim != 1 or log2.ndim != 1 or not 0 <= k <= min(len(log1), len(log2)):
        raise ValueError("Bad group score shape or split")
    if not torch.allclose(log1[:k], log2[:k], rtol=0, atol=1e-7):
        raise ValueError("The two prefixes have different scores")

    def scalar(x):
        return torch.as_tensor(x, dtype=log1.dtype, device=log1.device).detach().reshape(())

    c1, c2, b = map(scalar, (c1, c2, b))
    head = log1[:k].sum() * ((c1 + c2) / 2 - b)
    tail = (log1[k:].sum() - log2[k:].sum()) * ((c1 - c2) / 2)
    return _finite(head + tail)


class Mix:
    """Freeze p and beta before drawing the four pairs, observe *after* use.

    J is uniform over four independent pairs. I is an independent Bernoulli(p).
    For r = (-beta, 1), C the centered gradient Gram matrix and Q its uncentered
    counterpart, the estimator's variance trace is

        C[2,2]/4 + r' (3 C/4 + (1/p - 1) Q) r.

    In particular a nonzero mean residual costs variance when p < 1. Consecutive
    independent audit pairs provide estimates of C and Q using only one pending
    triple of vectors. Time variation makes the historical gate a heuristic.
    """

    def __init__(self):
        self.beta = np.zeros(2)
        self.p = 1.0
        self.n = 0
        self._pending = None
        self._history = deque(maxlen=64)

    @torch.no_grad()
    def combine(self, short, model, high, index):
        if short.ndim != 2 or short.shape[0] != 4 or model.shape != short.shape:
            raise ValueError("Expected four paired short and model vectors")
        if not 0 < self.p <= 1:
            raise ValueError("Invalid full audit probability")
        low = _finite(self.beta[0] * short + self.beta[1] * model)
        out = low.mean(0)
        if high is not None:
            if high.shape != out.shape or index not in range(4):
                raise ValueError("Bad audit vector or pair index")
            out = out + (high - low[index]) / self.p
        elif self.p == 1:
            raise ValueError("Missing mandatory full audit")
        return _finite(out)

    @staticmethod
    def _fit(a):
        # Normalize units before a two-variable ridge solve. Collinear or zero
        # controls are allowed. Regularization affects variance, never the mean.
        scale = np.sqrt(np.maximum(np.diag(a)[:2], 0))
        scale[scale == 0] = 1.0
        gram = a[:2, :2] / np.outer(scale, scale)
        return np.linalg.solve(gram + 1e-8 * np.eye(2), a[:2, 2] / scale) / scale

    @torch.no_grad()
    def observe(self, s, m, h, short_seconds, full_seconds):
        """Use one audited triple and elapsed costs of four cheap pairs and one full pair."""
        if s.ndim != 1 or not (s.shape == m.shape == h.shape):
            raise ValueError("Bad gradient triple")
        z = _finite(torch.stack((s, m, h)).double())
        times = np.array([short_seconds, full_seconds], dtype=float)
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError("Invalid audit duration")
        if self._pending is None:
            self._pending = (z, times)
            self.n += 1
            return
        last, last_times = self._pending
        delta = z - last
        c = _finite(delta @ delta.T / 2).cpu().numpy()
        q = _finite((z @ z.T + last @ last.T) / 2).cpu().numpy()
        self._history.append((c, q, (times + last_times) / 2))
        self._pending = None
        self.n += 1
        c, q, times = (np.stack(col) for col in zip(*self._history))
        self.p = 1.0
        if len(c) >= 16:
            # Fit on older data and compare on held-out, matched newer audits.
            cut = len(c) // 2
            t = times[cut:]

            def efficiency(p):
                a = .75 * c + (1 / p - 1) * q
                r = np.r_[-self._fit(a[:cut].mean(0)), 1.0]
                centered = r @ c[cut:] @ r
                second = r @ q[cut:] @ r
                # Finite differences may overestimate the centered moment.
                # Never credit a negative squared residual mean as savings.
                if second.mean() < centered.mean():
                    second = centered
                v = c[cut:, 2, 2] / 4 + .75 * centered + (1 / p - 1) * second
                cost = t[:, 0] + p * t[:, 1]
                # Paired first-order uncertainty for mean(v) * mean(cost).
                return v * cost.mean() + (cost - cost.mean()) * v.mean()

            baseline = efficiency(1.0)
            best = 0.0
            for candidate in (.75, .5, .25):
                gain = baseline - efficiency(candidate)
                conservative = gain.mean() - 2 * gain.std(ddof=1) / math.sqrt(len(gain))
                if conservative > best:
                    best, self.p = conservative, candidate
        self.beta = self._fit(.75 * c.mean(0) + (1 / self.p - 1) * q.mean(0))
        if not np.isfinite(self.beta).all():
            raise FloatingPointError("Non-finite mixing coefficients")


def _vector(module):
    params = list(module.parameters())
    return torch.cat([x.reshape(-1) for x in params]) if params else torch.empty(0)


def _assign(module, vector):
    pos = 0
    for x in module.parameters():
        x.copy_(vector[pos:pos + x.numel()].view_as(x))
        pos += x.numel()


class Step:
    """Current gradient only, second moment preconditioning, frozen-score checks.

    evaluate() is deterministic and side-effect free. It measures KL(old || now)
    on the fixed behavior prefixes and the cost score loss with frozen coefficients.
    The reference never changes, including during isolated snapshot tests.
    """

    def __init__(self):
        self.v = None

    @torch.no_grad()
    def step(self, actor, snap, learner, g, evaluate, supervise=None):
        x = _finite(_vector(actor))
        y = _finite(_vector(snap))
        target = _finite(_vector(learner))
        if g.shape != x.shape or target.shape != y.shape:
            raise ValueError("Bad gradient or snapshot size")
        v = .01 * _finite(g).square()
        if self.v is not None:
            v.add_(self.v, alpha=.99)
        d = _finite(-g / (_finite(v).sqrt() + 1e-8))

        def measure():
            kl, loss = map(float, evaluate())
            if not math.isfinite(kl) or kl < -1e-10 or not math.isfinite(loss):
                return math.inf, math.inf
            return max(kl, 0.0), loss

        ref_kl, base = measure()
        if ref_kl > 1e-7:
            raise ValueError("Invalid behavior reference in KL callback")
        actor_kl, actor_loss, alpha = ref_kl, base, 0.0
        actor_backtracks = sync_backtracks = 0
        chosen = x
        try:
            if g.count_nonzero().item():
                probe = 1e-3 / d.abs().max().item()
                _assign(actor, x + probe * d)
                trial_kl, _ = measure()
                step = probe
                if math.isfinite(trial_kl) and trial_kl > 0:
                    step *= math.sqrt(.05 / trial_kl)
                for actor_backtracks in range(11):
                    candidate = x + step * d
                    if torch.isfinite(candidate).all().item() and not torch.equal(x, candidate):
                        _assign(actor, candidate)
                        kl, loss = measure()
                        if kl <= .05 and loss < base:
                            chosen, alpha, actor_kl, actor_loss = candidate, step, kl, loss
                            break
                    step *= .5
                _assign(actor, chosen)

            if supervise is not None:
                with torch.enable_grad():
                    supervise()
                target = _finite(_vector(learner))
            joint_kl, joint_loss, sync_kl, fraction = actor_kl, actor_loss, 0.0, 0.0
            if not torch.equal(y, target):
                for sync_backtracks in range(11):
                    f = .5 ** sync_backtracks
                    new_y = torch.lerp(y, target, f)
                    if not torch.isfinite(new_y).all().item() or torch.equal(y, new_y):
                        continue
                    # A zero-policy-gradient value head may be registered on
                    # both modules. Install the physical snapshot last.
                    _assign(actor, x)
                    _assign(snap, new_y)
                    isolated, _ = measure()
                    if isolated > .01:
                        continue
                    _assign(actor, chosen)
                    _assign(snap, new_y)
                    kl, loss = measure()
                    if kl <= .05 and loss <= base:
                        joint_kl, joint_loss, sync_kl, fraction = kl, loss, isolated, f
                        break
                if not fraction:
                    _assign(actor, chosen)
                    _assign(snap, y)
        except BaseException:
            _assign(actor, x)
            _assign(snap, y)
            raise
        self.v = v
        return dict(accepted=bool(alpha), actor_kl=actor_kl, sync_kl=sync_kl,
                    kl=joint_kl, joint_kl=joint_kl, before=base, actor_loss=actor_loss,
                    loss=joint_loss, alpha=alpha, sync_fraction=fraction,
                    actor_backtracks=actor_backtracks, sync_backtracks=sync_backtracks)
