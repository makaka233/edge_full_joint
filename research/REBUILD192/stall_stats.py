"""H7 offline row-mass diagnostics. All probabilities condition on the observed prefix.

U contains all legal cells of rows with no selected cell, R the other legal
cells. S is the *weight* of the original STOP, including where STOP is masked.
Replace and add set U's total weight to S and Z_U+S respectively, preserving
both groups' internal ratios. Neither is applied to the trace. Path sums and
1-product diagnostics do not integrate over alternative future prefixes.

Capacity is requests/s at the first frame with each candidate CPU dedicated
to this stage. It ignores contention, routing and joint feasibility. A shortfall
is relative to the forecast, not a claim about realized arrivals or failures.
"""
import numpy as np
from scipy.special import logsumexp
import torch

from simulation.catalog192 import AP, B, BUS, M


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _log(x):
    if np.isneginf(x):
        return None
    _require(np.isfinite(x), "invalid log mass")
    return float(x)


def _replay(tr, actor, n):
    """Check the H7 action path, dynamic mask and all replay probabilities."""
    ids = np.asarray(tr.ids)
    k, d = len(ids), M*n
    _require(not tr.factor and ids.shape == (k,) and ids.dtype.kind in 'iu'
             and M < k <= d+1 and ids[-1] == d and (ids >= 0).all()
             and (ids[:-1] < d).all() and len(np.unique(ids)) == k, "invalid path")
    _require(tr.mask.shape == (k, d+1) and tr.mask.dtype == bool
             and tr.mask[np.arange(k), ids].all() and tr.logp.shape == (k,)
             and np.isfinite(tr.logp).all(), "invalid trace or selected action")
    step = np.arange(k)
    when = np.full(d, k)
    when[ids[:-1]] = step[:-1]
    selected = step[:, None, None] > when.reshape(M, n)
    mask = tr.mask[:, :-1].reshape(k, M, n)
    covered = selected.any(2)
    _require(np.array_equal(selected[-1], tr.x) and covered[-1].all()
             and np.array_equal(covered.all(1), tr.mask[:, -1])
             and not (mask & selected).any() and (covered | mask.any(2)).all(),
             "inconsistent coverage, mask, STOP or matrix")
    _require(tr.dynamic.shape == (k, d+1, 11) and np.isfinite(tr.dynamic).all()
             and not tr.dynamic[:, -1].any(), "invalid H7 prefix data")
    pick, full = (a.detach().numpy() for a in tr.replay(actor))
    b, c = (a.detach().numpy() for a in actor(tr.z))
    _require(b.shape == (d+1,) and c.shape == (d+1, 11), "H7 coefficients")
    logits = b + np.einsum('kij,ij->ki', tr.dynamic, c)
    _require(np.isfinite(logits).all() and np.isfinite(full[tr.mask]).all()
             and np.isneginf(full[~tr.mask]).all(), "nonfinite or unmasked replay")
    scores = np.where(tr.mask, logits, -np.inf)
    scores -= scores.max(1, keepdims=True)
    lp = scores - logsumexp(scores, axis=1, keepdims=True)
    error = max(float(np.max(np.abs(pick-tr.logp))),
                float(np.max(np.abs(full[tr.mask]-lp[tr.mask]))),
                float(np.max(np.abs(lp[step, ids]-tr.logp))))
    _require(error <= 1.e-7, "H7 replay drift")
    # Recover S even at pre-coverage prefixes. In H7 the STOP dynamics are zero.
    row = logsumexp(np.where(mask, logits[:, :-1].reshape(k, M, n)-b[-1], -np.inf), axis=2)
    return selected, mask, covered, row, error


def _probabilities(covered, row):
    """Row log masses are relative to S. STOP is only legal after coverage."""
    lu = logsumexp(np.where(covered, -np.inf, row), axis=1)
    lr = logsumexp(np.where(covered, row, -np.inf), axis=1)
    stop = covered.all(1)
    normal = np.logaddexp(np.where(stop, 0., lu), lr)
    lp = row-normal[:, None]
    lcond = np.full_like(row, -np.inf)
    np.subtract(row, lu[:, None], where=~covered, out=lcond)
    lstop = np.where(stop, -normal, -np.inf)
    # Changes in U's weight also change each R row's probability before STOP.
    def change(weight):
        new_u = np.where(stop, -np.inf, -np.logaddexp(0., lr-weight))
        new = np.where(covered, row-np.logaddexp(weight, lr)[:, None], lcond+new_u[:, None])
        return new_u, new
    rep_u, rep = change(np.zeros_like(lu))
    add_u, add = change(np.logaddexp(0., lu))
    for candidate in (lp, rep, add):
        total = np.exp(candidate).sum(1) + np.exp(lstop)
        _require(np.allclose(total, 1., rtol=0., atol=1.e-10), "lost probability mass")
    return lu, lr, lu-normal, rep_u, add_u, lcond, lp, rep, add, lstop


@torch.no_grad()
def trace_stats(tr, actor, rate, work, first_cap, focus):
    """Analyze one admission192.run trace retained with a non-None update.

    Prefix is the number of previous additions. The first-choice prefix is
    included in pre_*; after_* includes the terminal STOP choice. In path,
    sites/capacity/short refer only to remaining legal cells, total_short
    includes previously chosen cells. None denotes an undefined conditional
    or log of zero. Linear probabilities can underflow, so logs are retained.
    """
    rate, work, cap = (np.asarray(v, dtype=float) for v in (rate, work, first_cap))
    n = cap.size
    _require(isinstance(focus, (int, np.integer)) and 0 <= focus < M, "invalid focus")
    _require(cap.shape == (n,) and n > 0 and rate.shape == (AP, B) and work.shape == (M, n)
             and (work > 0).all() and (cap > 0).all() and (rate >= 0).all()
             and all(np.isfinite(x).all() for x in (rate, work, cap)), "invalid physical inputs")
    selected, mask, covered, row, error = _replay(tr, actor, n)
    forecast = rate.sum(0)[BUS]
    service = cap/work
    sites = mask.sum(2)
    supply = np.einsum('kij,ij->ki', mask, service)
    assigned = np.einsum('kij,ij->ki', selected, service)
    _require(np.isfinite(forecast).all() and np.isfinite(supply+assigned).all(), "nonfinite supply")
    cpu = (tr.x*work*forecast[:, None]/tr.x.sum(1, keepdims=True)).sum(0)/cap
    _require(np.allclose(cpu, tr.load[:n], rtol=1.e-10, atol=1.e-12), "first-frame load drift")
    lu, lr, lpu, lru, lau, lc, lp, lrep, ladd, ls = _probabilities(covered, row)
    p, rep, add = np.exp(lp), np.exp(lrep), np.exp(ladd)
    stages = []
    for i in range(M):
        t = int(covered[:, i].argmax())-1
        node = int(tr.ids[t] % n)
        before, after = slice(t+1), slice(t+1, None)
        later = p[after, i]
        low = np.flatnonzero(supply[before, i] < forecast[i])
        stages.append(dict(
            stage=i, business=int(BUS[i]), forecast=float(forecast[i]),
            first_1based=t+1, first_node=node, copies=int(tr.x[i].sum()),
            first_sites=int(sites[t, i]), first_capacity=float(supply[t, i]),
            first_short=bool(supply[t, i] < forecast[i]),
            first_node_capacity=float(service[i, node]), first_node_short=bool(service[i, node] < forecast[i]),
            first_short_prefix=int(low[0]) if len(low) else None,
            final_capacity=float(assigned[-1, i]), final_short=bool(assigned[-1, i] < forecast[i]),
            pre_sum_p=float(p[before, i].sum()), pre_sum_replace=float(rep[before, i].sum()),
            pre_sum_add=float(add[before, i].sum()), pre_sum_cond=float(np.exp(lc[before, i]).sum()),
            after_can_add=bool(sites[after, i].any()), after_opportunities=int((sites[after, i] > 0).sum()),
            after_sum_p=float(later.sum()), after_max_p=float(later.max()),
            post_any_p=1. if (later >= 1.).any() else float(-np.expm1(np.log1p(-later).sum()))))
    i = int(focus)
    path = []
    for k, chosen in enumerate(tr.ids):
        prior = bool(covered[k, i])
        path.append(dict(
            prefix=k, chosen=int(chosen), covered=prior, stop_legal=bool(tr.mask[k, -1]),
            sites=int(sites[k, i]), capacity=float(supply[k, i]), forecast=float(forecast[i]),
            short=bool(supply[k, i] < forecast[i]), assigned=float(assigned[k, i]),
            total_short=bool(supply[k, i]+assigned[k, i] < forecast[i]),
            log_r_over_s=_log(lr[k]), log_u_over_s=_log(lu[k]),
            p_i_given_u=None if prior else float(np.exp(lc[k, i])), log_p_i_given_u=_log(lc[k, i]),
            p_u=float(np.exp(lpu[k])), log_p_u=_log(lpu[k]),
            p_u_replace=float(np.exp(lru[k])), p_u_add=float(np.exp(lau[k])),
            p_i=float(p[k, i]), log_p_i=_log(lp[k, i]),
            p_replace=float(rep[k, i]), log_p_replace=_log(lrep[k, i]),
            p_add=float(add[k, i]), log_p_add=_log(ladd[k, i]),
            p_stop=float(np.exp(ls[k])), log_p_stop=_log(ls[k])))
    return dict(focus=i, copies=len(tr.ids)-1, replay_error=error, stages=stages, path=path)
