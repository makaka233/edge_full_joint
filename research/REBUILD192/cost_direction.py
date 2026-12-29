"""REBUILD192 offline attribution of paired cost gradients. No policy updates.

The selection acts on the period where physical holding area accrued. It
does not mask scores, truncate trajectories or reassign delayed costs to the
requests' arrival periods. A severe period can depend on earlier decisions.
"""
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from simulation.world192 import STEP
from training.learn192 import check_finite, return_to_go, unit


def _areas(e, steps):
    frames, exposure = e.tape["frames"], e.tape["exposure"]
    if len(e.traces) != steps or exposure.shape[0] != steps or len(frames) != steps * STEP:
        raise ValueError("period count")
    area = exposure.sum(1)
    if not (np.isfinite(area).all() and np.isfinite(frames[:, 3:5]).all()):
        raise ArithmeticError("nonfinite ledger")
    # Same per-advance and end-of-world checks as World.advance, including drain.
    np.testing.assert_allclose(area, frames[:, 3].reshape(steps, STEP).sum(1),
                               rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose(area.sum(), e.row["total"], rtol=1e-8, atol=1e-9)
    return area


@torch.enable_grad()
def _scores(actor, a, b):
    parameters = tuple(actor.parameters())
    scores, errors = [], []
    for ta, tb in zip(a.traces, b.traces):
        pa, _ = ta.replay(actor)
        pb, _ = tb.replay(actor)
        for pick, trace in ((pa, ta), (pb, tb)):
            logp = pick.detach().numpy()
            if logp.shape != trace.logp.shape:
                raise ArithmeticError("log replay length")
            error = float(np.max(np.abs(logp - trace.logp)))
            if not np.isfinite(error) or error > 1e-7:
                raise ArithmeticError(f"log replay {error}")
            errors.append(error)
        # Same scalar and parameter ordering as paired_gradient, without
        # touching the caller's .grad buffers or fitting any parameters.
        g = torch.autograd.grad(.5 * (pa.sum() - pb.sum()), parameters)
        scores.append(parameters_to_vector(g).detach())
    score = torch.stack(scores)
    check_finite(score)
    return score, max(errors)


def _pair(actor, a, b):
    steps = len(a.traces)
    if not steps:
        raise ValueError("empty episode")
    left, right = _areas(a, steps), _areas(b, steps)
    gap = return_to_go(a, b)  # also checks matching arrival hashes and histories
    peak = np.maximum(a.tape["frames"][:, 4], b.tape["frames"][:, 4])
    severe = peak.reshape(steps, STEP).max(1) > 10000
    score, err = _scores(actor, a, b)
    prefix = score.cumsum(0)
    direct = left - right
    # Use the original ledger, not differences of very large cumulative
    # numbers, when retaining a small residual in a severe system.
    def component(mask):
        step = np.where(mask, direct, 0.)
        future = step[::-1].cumsum()[::-1].copy()
        raw = torch.from_numpy(future) @ score
        check_finite(raw)
        rebuilt = (torch.from_numpy(step)[:, None] * prefix).sum(0)
        torch.testing.assert_close(rebuilt, raw, rtol=1e-8, atol=1e-5)
        return future, raw

    actual = torch.tensor(gap, dtype=torch.float64) @ score
    check_finite(actual)
    other_gap, other = component(~severe)
    flagged_gap, flagged = component(severe)
    # Only the two *raw* contributions are additive. The severe diagnostic
    # restores the intact contribution of every unaffected system.
    residual = other + flagged - actual
    torch.testing.assert_close(other + flagged, actual, rtol=1e-8, atol=1e-5)
    np.testing.assert_allclose(other_gap + flagged_gap, gap, rtol=1e-8, atol=1e-5)
    kept = flagged if severe.any() else actual

    # Match the logged training fields, including the reverse-sum/diff order.
    inc = -np.diff(np.r_[gap, 0.])
    parts = torch.from_numpy(inc)[:, None] * prefix
    torch.testing.assert_close(parts.sum(0), actual, rtol=1e-8, atol=1e-5)
    lengths = parts.norm(dim=1)
    report = dict(
        max_error=err, norm=float(actual.norm()), source_area_gap=inc.tolist(),
        severe=severe.tolist(), contribution_norm=lengths.tolist(),
        largest_part=float(lengths.max() / (lengths.sum() + 1e-20)),
        severe_part=float(lengths[severe].sum() / (lengths.sum() + 1e-20)),
        step_area_gap=direct.tolist(), score_norm=score.norm(dim=1).tolist(),
        return_to_go=gap.tolist(), other_return_to_go=other_gap.tolist(),
        severe_return_to_go=(flagged_gap if severe.any() else gap).tolist(),
        other_norm=float(other.norm()), severe_norm=float(kept.norm()),
        flagged_norm=float(flagged.norm()), raw_max_error=float(residual.abs().max()),
        area_max_error=float(np.max(np.abs(other_gap + flagged_gap - gap))),
    )
    return dict(actual=actual, other=other, severe=kept), report


def decompose(actor, episodes):
    """Return cost directions (before the minus sign and learning rate).

    Supply the unwrapped actor and four complete rollout Episodes in optimize
    order. Each pair is normalized independently with norm + 1e-12. An empty
    component contributes zero and still counts in the mean over two systems.
    """
    if len(episodes) != 4:
        raise ValueError("expected two pairs of episodes")
    pairs, reports = zip(*(_pair(actor, a, b)
                           for a, b in zip(episodes[::2], episodes[1::2])))
    directions = {name: sum(unit(p[name]) for p in pairs) / 2 for name in pairs[0]}
    for d in directions.values():
        check_finite(d)
    raw = sum(p["actual"] for p in pairs)
    actual = directions["actual"]
    directions["stats"] = dict(
        pair=list(reports), raw_norm=float(raw.norm()), direction_norm=float(actual.norm()),
        cosine=float(unit(raw) @ unit(actual)), max_error=max(p["max_error"] for p in reports),
        severe_pairs=sum(any(p["severe"]) for p in reports),
        severe_steps=sum(sum(p["severe"]) for p in reports),
        other_direction_norm=float(directions["other"].norm()),
        severe_direction_norm=float(directions["severe"].norm()),
    )
    return directions
