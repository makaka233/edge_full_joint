"""REBUILD179 on-policy Monte Carlo estimator and trust-limited updates.

The unit of sampling is a *deployment*, not one bit of the final matrix.
Actor gradients are computed on frozen, pre-batch value parameters. No old
cost gradients, return prediction or bootstrapping are used in the objective.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from agents.credit179 import Credit, features
from agents.policy179 import Policy


SCALE = 1.e4
_USE_TRIAL_CREDIT = object()


def returns(tracks):
    """Four paths share external traffic. Only the other pair is independent."""
    if len(tracks) != 4 or not tracks[0] or len({len(t) for t in tracks}) != 1:
        raise ValueError('expected two independent equal-length pairs')
    area = np.asarray([[item['y']['dwell'] for item in t] for t in tracks],
                      dtype=np.float64)
    costs = np.asarray([[item['y']['cost'] for item in t] for t in tracks],
                       dtype=np.float64)
    if area.ndim != 3 or not np.isfinite(area).all():
        raise ArithmeticError('invalid physical feedback')
    np.testing.assert_allclose(area.sum(-1), costs, rtol=3.e-8, atol=1.e-4)
    future = area[:, ::-1].cumsum(axis=1)[:, ::-1]
    # Do not subtract own/sibling from an inclusive sum, to avoid roundoff
    # depending on actions in this pair (large failure vs. normal latency).
    outside = np.repeat(future.reshape(2, 2, *future.shape[1:]).mean(1)[::-1], 2, 0)
    return future, (future - outside) / SCALE


def selected_logp(path):
    """Grouped by kind of stochastic decision. Forced draws have zero score."""
    actions = path['actions'][:-1].long()
    ix = torch.arange(len(actions))
    return torch.cat((path['logz'].reshape(1), path['stop'][:-1, 0],
                      path['stop'][-1:, 1], path['stage'][ix, actions // 32],
                      path['site'][ix, actions % 32]))


def old_law(path):
    return {k: path[k].detach().double() for k in ('mu', 'stop', 'stage', 'site')}


def categorical_kl(old, new):
    if not torch.equal(torch.isfinite(old), torch.isfinite(new)):
        raise ArithmeticError('KL support mismatch')
    # Both sides are already normalized log probabilities on the same support.
    return (old.exp() * (old - new.double()).masked_fill(old.isneginf(), 0.)).sum()


def path_kl(old, new, old_temp, new_temp):
    """Analytic Gaussian KL plus conditional KL along one actual old path."""
    s, sp = .45 * old_temp, .45 * new_temp
    d = old['mu'] - new['mu'].detach().double()
    gaussian = .5 * (float(d @ d) / (sp*sp)
                     + d.numel()*((s/sp)**2 - 1. - 2.*math.log(s/sp)))
    components = [gaussian]
    for kind in ('stop', 'stage', 'site'):
        value = float(categorical_kl(old[kind], new[kind]))
        if value < -1.e-7 or not math.isfinite(value):
            raise ArithmeticError('invalid conditional KL')
        components.append(max(0., value))
    if not math.isfinite(gaussian):
        raise ArithmeticError('invalid Gaussian KL')
    return np.asarray(components)


def vector(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()]).double()


@torch.no_grad()
def assign(module, values):
    offset = 0
    for p in module.parameters():
        p.copy_(values[offset:offset+p.numel()].view_as(p))
        offset += p.numel()
    if offset != values.numel():
        raise ValueError('wrong parameter dimension')


def derivative(obj, params, retain=False):
    grads = torch.autograd.grad(obj, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(params, grads)]).detach().double()


@dataclass
class Estimate:
    g: torch.Tensor                 # actual pre-Fisher cost gradient
    scores: torch.Tensor            # per-deployment policy scores
    per_path: torch.Tensor          # per-deployment contributions before /4
    raw_full_baseline: torch.Tensor # global-control only, no learned baseline
    records: list
    stats: dict
    theta: torch.Tensor
    temp: float


def geometry(net, estimate):
    """Diagonal empirical Fisher with damping per top-level module."""
    f = estimate.scores.square().mean(0)
    diagonal = f.clone()
    cursor = 0
    # Compute slices even if modules and individual parameters are interleaved.
    groups = {}
    for name, p in net.named_parameters():
        end = cursor + p.numel()
        groups.setdefault(name.split('.')[0], []).append(slice(cursor, end))
        cursor = end
    for segments in groups.values():
        mean_f = torch.cat([f[s] for s in segments]).mean()
        for s in segments:
            diagonal[s].add_(.01 * mean_f + 1.e-6)
    return -estimate.g / diagonal


def finite_parameters(module):
    if not torch.isfinite(vector(module)).all():
        raise ArithmeticError('nonfinite parameters')


class Trial:
    def __init__(self, seed, group):
        self.seed, self.group = int(seed), group
        if group not in ('P', 'S', 'G', 'L'):
            raise ValueError('unknown REBUILD179 group')
        torch.manual_seed(self.seed)
        self.net = Policy(simple=group == 'L')
        self.credit = Credit() if group in ('P', 'S') else None
        self.optimizer = None if self.credit is None else torch.optim.Adam(
            self.credit.parameters(), lr=.0003, betas=(.9, .99))
        self.rng = torch.Generator().manual_seed(self.seed)
        self.step = 0

    def state_dict(self):
        return dict(seed=self.seed, group=self.group, net=self.net.state_dict(),
                    step=self.step, rng=self.rng.get_state(),
                    credit=self.credit.state_dict() if self.credit is not None else None,
                    optimizer=self.optimizer.state_dict() if self.optimizer is not None else None)

    def load_state_dict(self, state):
        if state['group'] != self.group:
            raise ValueError('wrong REBUILD179 training group')
        self.seed = int(state['seed'])
        self.step = int(state['step'])
        self.net.load_state_dict(state['net'])
        self.rng.set_state(state['rng'])
        if self.credit is not None:
            self.credit.load_state_dict(state['credit'])
            self.optimizer.load_state_dict(state['optimizer'])
        return self

    def estimate(self, tracks, credit=_USE_TRIAL_CREDIT):
        """No fitting or state mutation. Pass credit=None for the G control."""
        if credit is _USE_TRIAL_CREDIT:
            credit = self.credit
        _, targets = returns(tracks)
        params = tuple(self.net.parameters())
        records, scores, contributions = [], [], []
        error = 0.
        residuals, base_mae, target_size, signal, free_counts = [], [], [], [], []
        for lane, track in enumerate(tracks):
            horizon = len(track)
            for t, item in enumerate(track):
                s, prev, a = item['s'], item['prev'], item['action']
                if a.get('intervened', False):
                    raise ValueError('intervention forbidden in training')
                cache = self.net.prepare(s, prev, a)
                path = self.net.replay(s, prev, a, cache=cache)
                pick = selected_logp(path)
                k = len(a['actions']) - 1
                logp = path['logp'].detach().double().numpy()
                error = max(error, float(np.max(np.abs(logp - a['logp']))),
                            abs(float(path['logz'].detach()) - a['logz']))
                if not torch.isfinite(pick).all() or not np.isfinite(logp).all() or error > 1.e-7:
                    raise ArithmeticError(f'on-policy mismatch {error}')
                # Guard against using a different factorization for training.
                step = pick[1:k+1] + pick[k+2:2*k+2] + pick[2*k+2:]
                discrepancy = (torch.cat((step, pick[k+1:k+2])) -
                               path['logp']).detach().abs().max()
                error = max(error, float(discrepancy))
                if error > 1.e-7:
                    raise ArithmeticError(f'factorization mismatch {error}')
                label = torch.from_numpy(targets[lane, t])
                y = label.sum()
                data = None
                if credit is not None:
                    data = features(path, horizon, horizon-t)
                    base = credit.totals(data).detach()
                else:
                    base = torch.zeros_like(pick, dtype=torch.float64)
                advantage = y - base
                free = torch.cat([torch.ones(1, dtype=torch.bool)] +
                                 [torch.isfinite(path[key]).sum(1) > 1
                                  for key in ('stop', 'stage', 'site')])
                if base.requires_grad or not torch.isfinite(advantage).all():
                    raise ArithmeticError('invalid control variate')
                residuals.append(float(advantage[free].abs().mean()))
                base_mae.append(float(base[free].abs().mean()))
                target_size.append(abs(float(y)))
                free_counts.append(int(free.sum()))
                score = derivative(pick.sum(), params, retain=credit is not None)
                if credit is not None:
                    contribution = derivative((pick.double()*advantage).sum(), params)
                else:
                    contribution = score * y
                signal.append(y)
                records.append(dict(s=s, prev=prev, action=a, cache=cache,
                                    old=old_law(path), data=data, target=label,
                                    baseline=base, free=free))
                scores.append(score)
                contributions.append(contribution)
        scores = torch.stack(scores)
        per_path = torch.stack(contributions)
        g = per_path.sum(0) / 4.
        global_g = torch.stack(signal) @ scores / 4.
        if not torch.isfinite(scores).all() or not torch.isfinite(g).all():
            raise ArithmeticError('nonfinite raw gradient')
        stats = dict(norm=float(g.norm()), global_norm=float(global_g.norm()),
                     replay=error, free_decisions=sum(free_counts),
                     baseline_abs=float(np.mean(base_mae)), target_abs=float(np.mean(target_size)),
                     residual_abs=float(np.mean(residuals)),
                     score_sq=float(scores.square().sum(1).mean()),
                     path_gradient_sq=float(per_path.square().sum(1).mean()))
        return Estimate(g, scores, per_path, global_g, records, stats,
                        vector(self.net), float(self.net.temp))

    @torch.no_grad()
    def measure_kl(self, estimate, abort_over=math.inf):
        """Mean per complete deployment. Can stop early on a rejected step."""
        parts = np.zeros(4)
        n = len(estimate.records)
        for r in estimate.records:
            path = self.net.replay(r['s'], r['prev'], r['action'], cache=r['cache'])
            parts += path_kl(r['old'], path, estimate.temp, float(self.net.temp))
            if parts.sum() > n * abort_over:
                break
        return parts / n

    @torch.no_grad()
    def update_actor(self, estimate, *, limit=None, cool=True):
        """Take at most one step. No persistent gradient or displacement state."""
        if (not torch.equal(estimate.theta, vector(self.net)) or
                estimate.temp != float(self.net.temp)):
            raise ValueError('stale on-policy estimate')
        next_step = self.step + 1
        if limit is None:
            limit = .5 if next_step <= 48 else (.2 if next_step <= 72 else .1)
        direction = geometry(self.net, estimate)
        dot = float(estimate.g @ direction)
        if not math.isfinite(dot) or dot > 0:
            raise ArithmeticError('invalid preconditioned descent')
        expected = float((estimate.scores @ direction).square().mean())
        initial = min(1., math.sqrt(2.*limit / (expected + 1.e-16)))
        old_temp = estimate.temp
        target_temp = max(.2, 5.**(-next_step/72.)) if cool else old_temp
        accepted = False
        parts = np.zeros(4)
        before = estimate.theta
        displacement = torch.zeros_like(before)
        alpha = 0.
        try:
            for n in range(9):
                alpha = initial * .5**n
                assign(self.net, before + direction*alpha)
                self.net.temp.fill_(old_temp + (target_temp-old_temp)*(.5**n))
                dx = vector(self.net) - before
                if not torch.isfinite(dx).all():
                    raise ArithmeticError('nonfinite actor candidate')
                if float(estimate.g @ dx) > 0:
                    continue
                measured = self.measure_kl(estimate, limit)
                if measured.sum() <= limit:
                    parts = measured
                    displacement = dx
                    accepted = True
                    break
        finally:
            if not accepted:
                assign(self.net, before)
                self.net.temp.fill_(old_temp)
                alpha = 0.
        alignment = -float(estimate.g @ displacement)
        cosine = alignment / max(1.e-30, float(estimate.g.norm()*displacement.norm()))
        finite_parameters(self.net)
        self.step = next_step
        return dict(step=self.step, kl=float(parts.sum()), kl_parts=parts.tolist(),
                    kl_limit=limit, attempts=n+1, rejected=not accepted, alpha=alpha,
                    old_temperature=old_temp, temperature=float(self.net.temp),
                    target_temperature=target_temp, displacement=float(displacement.norm()),
                    descent_dot=alignment, descent_cosine=cosine,
                    fisher_direction_dot=dot, fisher_step_prediction=.5*expected*alpha**2)

    def fit_credit(self, estimate):
        if self.credit is None:
            return dict(credit_updates=0)
        # Always fit *after* the actor update. Each fitting pass resamples
        # queries, retains the full 3024 coordinates and weights deployments
        # equally even if some do not have a free STOP choice.
        rows = np.zeros(2)
        count = 0
        peak = 0.
        size = len(estimate.records)
        for _ in range(4):
            self.optimizer.zero_grad(set_to_none=True)
            for r in estimate.records:
                data = r['data']
                ids = data.sample(self.rng)
                count += len(ids)
                loss, phy = self.credit.loss(data, ids, r['target'], self.group == 'P')
                rows += np.array([float(loss.detach()), float(phy.detach())]) / (4*size)
                ((loss+phy) / size).backward()
            norm = nn.utils.clip_grad_norm_(self.credit.parameters(), 1., error_if_nonfinite=True)
            peak = max(peak, float(norm))
            self.optimizer.step()
            finite_parameters(self.credit)
        if not np.isfinite(rows).all():
            raise ArithmeticError('nonfinite credit loss')
        return dict(credit_updates=4, credit_queries=count, credit_grad_peak=peak,
                    credit_total_loss=float(rows[0]), credit_physical_loss=float(rows[1]))

    def learn(self, tracks):
        estimate = self.estimate(tracks)
        result = dict(estimate.stats)
        result.update(self.update_actor(estimate))
        after = vector(self.net)
        result.update(self.fit_credit(estimate))
        if not torch.equal(after, vector(self.net)):
            raise RuntimeError('credit supervision altered the actor')
        return result
