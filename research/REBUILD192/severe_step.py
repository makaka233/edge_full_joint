"""Single committed H7 step, offline. No sampling, optimizer or state writes.

    r = reconstruct(u, actor_before, four_replayed_episodes)
    old, new, omit, same_length = (r[k] for k in ('old','actual','other','matched'))

All vectors are *parameters* in actor.parameters() order. 'actual' comes from
the committed post-step checkpoint. 'other' keeps the actual histories,
actions and scores. For each arm independently it zeros only the area's term
in periods with a frame-end backlog >10000, or in the last period when the
natural drain took >900 seconds. The entire last area then goes, including
the open part. A flagged period can still influence every later cost.

For period t the term is (A_t - B_t) times the prefix sum of half the
path score differences. Removing A_t therefore also removes A_t as the
other arm's baseline. B_t stays unless independently flagged. No masking
of the paths, no subtraction from a rounded cumulative gap. Only raw
gradient components add. Original H7 unit normalization is applied anew
per pair, with both pairs in the denominator even when a vector is zero.

'matched' scales the resulting displacement to the saved displacement's
L2 length. It is None if there is no direction for a positive target.
This is an outcome-selected sensitivity analysis of a frozen batch, not an
unbiased estimator, a physical counterfactual, a policy KL or future gain.
"""
from hashlib import sha256
import io
import json

import numpy as np
import torch

from simulation.world192 import OUT, STEP
from training.agent192 import ContextActor
from training.learn192 import check_finite, return_to_go, unit, vector
from . import pressure_ext as audit
from .cost_direction import _areas, _scores


RUN = "h7_login"
REVISION = "745a25f4d2fae9111f5cf785d34899b11291065d"
LR = .04
TOL = 5.e-12
require = audit.require


def _signed_gap(left, right, masks):
    """Compute retained and removed *signed* area gaps directly from both ledgers."""
    ma, mb = masks
    kept = np.where(ma, 0., left) - np.where(mb, 0., right)
    removed = np.where(ma, left, 0.) - np.where(mb, right, 0.)
    return kept, removed


def _arm(e, steps):
    area = _areas(e, steps)
    f = e.tape["frames"]
    require(f.shape == (steps*STEP, 24) and (area >= 0).all() and (f[:, 4] >= 0).all()
            and np.equal(f[:, 4], np.floor(f[:, 4])).all(), "invalid physical ledger")
    end = steps*STEP*900.
    require(f[-1, 18] == end and f[-1, 19] == e.row["elapsed_physical"] >= end
            and f[-1, 23] == 0 and np.isfinite(f[-1, 19]), "invalid terminal frame")
    drain = float(f[-1, 19] - end)
    peak = f[:, 4].reshape(steps, STEP).max(1)
    severe = peak > 10000
    mask = severe.copy()
    mask[-1] |= drain > 900.
    return area, mask, dict(index=int(e.row["index"]), arm=int(e.row["arm"]),
                            frame_end_max=peak.astype(int).tolist(), over_10000=severe.tolist(),
                            drain_seconds=drain, long_drain=drain > 900., flagged=mask.tolist(),
                            period_area=area.tolist(), area=float(area.sum()),
                            flagged_area=float(area[mask].sum()))


def _compare(a, b):
    """'actual' and 'other' are L2 norms. Projections keep their sign."""
    check_finite(a)
    check_finite(b)
    n, m, err = map(lambda v: float(v.norm()), (a, b, a-b))
    return dict(actual=n, other=m, difference=err, relative=err/n if n else None,
                cosine=float((a/n) @ (b/m)) if n and m else None,
                difference_projection=float(((a-b)/n) @ (a/n)) if n else None)


def _pair(actor, a, b):
    steps = len(a.traces)
    require(steps > 0, "empty trajectory")
    left, ma, la = _arm(a, steps)
    right, mb, lb = _arm(b, steps)
    require(la["index"] == lb["index"] and (la["arm"], lb["arm"]) == (0, 1), "pair order")
    gap = return_to_go(a, b)
    score, err = _scores(actor, a, b)  # autograd.grad, no .grad assignment
    prefix = score.cumsum(0)
    kept, removed = _signed_gap(left, right, (ma, mb))

    def contribution(step_gap):
        future = step_gap[::-1].cumsum()[::-1].copy()
        raw = torch.from_numpy(future) @ score
        check_finite(raw)
        return future, raw

    actual = torch.as_tensor(gap, dtype=torch.float64) @ score
    other_gap, other = contribution(kept)
    removed_gap, flagged = contribution(removed)
    # Floating point cancellation can be large in a small actual gradient.
    # Bound the reconstruction residual relative to the unsigned source mass.
    mass = float((torch.from_numpy(left+right) @ score.abs().cumsum(0)).max())
    tol = 128*np.finfo(float).eps*max(1., mass)
    residual = float((other+flagged-actual).abs().max())
    require(residual <= tol, "raw costs do not reconstruct")
    for costs, g in ((left-right, actual), (kept, other), (removed, flagged)):
        by_period = torch.from_numpy(costs)[:, None]*prefix
        require(float((by_period.sum(0)-g).abs().max()) <= tol, "period attribution")
    np.testing.assert_allclose(removed_gap+other_gap, gap, rtol=0.,
                               atol=128*np.finfo(float).eps*max(1., (left+right).sum()))
    report = dict(raw=_compare(actual, other), unit=_compare(unit(actual), unit(other)),
                  score_replay_error=err, raw_max_error=residual, raw_error_limit=tol,
                  removed_raw_norm=float(flagged.norm()), actual_gap=(left-right).tolist(),
                  kept_gap=kept.tolist(), removed_gap=removed.tolist(),
                  return_to_go=gap.tolist(), other_return_to_go=other_gap.tolist(),
                  one_arm_only=int(np.count_nonzero(ma ^ mb)), both=int(np.count_nonzero(ma & mb)))
    return actual, other, report, [la, lb]


def _read_rows(path, skip, count):
    with path.open("rb") as f:
        rows = []
        for i in range(skip+count):
            line = f.readline()
            require(line.endswith(b"\n"), "incomplete ledger "+path.name)
            if i >= skip:
                rows.append(line)
    return rows


def _checkpoint(blob, u, actor):
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    require((state["variant"], state["seed"], state["update"]) == ("H7", 192941, u),
            "wrong H7 checkpoint")
    sd = state["actor"]
    params = dict(actor.named_parameters())
    require(sd.keys() == params.keys(), "actor parameter names")
    for name, p in params.items():
        require(sd[name].shape == p.shape and sd[name].dtype == p.dtype == torch.float64
                and p.device.type == "cpu" and p.requires_grad, "actor parameter layout")
    result = torch.cat([sd[name].detach().reshape(-1) for name in params])
    check_finite(result)
    return result


def _evidence(u, actor, episodes):
    folder = OUT/RUN
    hashes = {}

    def read(name):
        blob = (folder/name).read_bytes()
        hashes[name] = sha256(blob).hexdigest()
        return blob

    meta = json.loads(read("run.json"))
    budget, width = audit.launch(RUN, meta)
    require(meta["revision"] == REVISION and u <= budget["updates"] and width == 3387, "H7 source")
    line, = _read_rows(folder/"updates.jsonl", u-1, 1)
    update = json.loads(line)
    require(update["update"] == u and len(update["pair"]) == 2, "uncommitted update")
    old, new = (_checkpoint(read(f"w{i:05d}.pt"), i, actor) for i in (u-1, u))
    require(torch.equal(old, vector(actor)), "not the pre-update actor")
    lines = _read_rows(folder/"episodes.jsonl", 4*(u-1), 4)
    for j, (row, e) in enumerate(zip(lines, episodes, strict=True)):
        saved = json.loads(row)
        audit.classify(u, j, budget["seed"], saved)
        for k in ("seed", "split", "index", "arm", "update", "steps", "hash", "requests",
                  "total", "elapsed_physical", "backlog", "drain"):
            require(e.row[k] == saved[k], "source mismatch "+k)
        filename = f"e{u:05d}_{saved['index']}_{saved['arm']}.npz"
        paths = dict(paths=np.concatenate([q.ids for q in e.traces]),
                     logp=np.concatenate([q.logp for q in e.traces]),
                     count=np.array([len(q.ids) for q in e.traces]),
                     x=np.stack([q.x for q in e.traces]))
        require(len(e.traces) == budget["steps"] and all(q.factor is False for q in e.traces),
                "incomplete or non-H7 path")
        with np.load(io.BytesIO(read(filename)), allow_pickle=False) as z:
            for k in ("frames", "history", "exposure", *paths):
                np.testing.assert_array_equal(z[k], e.tape[k], err_msg=filename+" "+k)
                if k in paths:
                    np.testing.assert_array_equal(e.tape[k], paths[k], err_msg="trace "+k)
    return old, new, update, dict(run=RUN, revision=REVISION, sha256=hashes,
                                  update_line_sha256=sha256(line).hexdigest(),
                                  four_episode_lines_sha256=sha256(b"".join(lines)).hexdigest())


def _matched(old, actual, other):
    target = float((actual-old).norm())
    base = float((other-old).norm())
    if target == 0.:
        return old.clone(), "zero target"
    if base == 0.:
        return None, "no remaining direction for positive displacement"
    matched = old + (other-old)*(target/base)
    check_finite(matched)
    require(abs(float((matched-old).norm())-target) <= TOL, "unmatched displacement")
    return matched, "matched"


@torch.no_grad()
def reconstruct(u, actor, episodes):
    """Audit update u of h7_login. Supply four complete admission192.run
    Episodes in their original pair/arm order and the unchanged old actor.

    stats.raw compares norms of summed pair gradients. stats.direction
    compares the mean of pair units. stats.displacement and
    stats.matched_displacement compare changes from the saved old vector.
    All per-arm flags index the original 12 opportunities starting at 0.
    """
    require(type(u) is int and 1 <= u <= 1536 and len(episodes) == 4, "update or batch")
    require(type(actor) is ContextActor and not torch.is_inference_mode_enabled(),
            "expected an unwrapped H7 actor outside inference_mode")
    old, actual, logged, source = _evidence(u, actor, episodes)
    pairs = [_pair(actor, a, b) for a, b in zip(episodes[::2], episodes[1::2], strict=True)]
    reports = [p[2] for p in pairs]
    arms = [arm for pair in pairs for arm in pair[3]]
    raw, kept = (sum(p[j] for p in pairs) for j in (0, 1))
    direction, remaining = (sum(unit(p[j]) for p in pairs)/2 for j in (0, 1))
    replayed = old-LR*direction
    checkpoint_error = float((actual-replayed).abs().max())
    require(checkpoint_error <= TOL, "committed actor delta mismatch")
    for j, (item, saved) in enumerate(zip(reports, logged["pair"], strict=True)):
        # Original logs tag both arms jointly, without the new long-drain rule.
        a, b = arms[2*j:2*j+2]
        np.testing.assert_array_equal(np.logical_or(a["over_10000"], b["over_10000"]), saved["severe"])
        np.testing.assert_array_equal(-np.diff(np.r_[item["return_to_go"], 0.]), saved["source_area_gap"])
        np.testing.assert_allclose(item["raw"]["actual"], saved["norm"], rtol=TOL, atol=TOL)
        require(saved["max_error"] <= 1.e-7, "historical replay error")
    actual_delta = actual-old
    np.testing.assert_allclose([float(raw.norm()), float(direction.norm()), float(actual_delta.norm())],
                               [logged["raw_norm"], logged["direction_norm"], logged["delta"]],
                               rtol=TOL, atol=TOL)
    other = old-LR*remaining
    check_finite(other)
    matched, status = _matched(old, actual, other)
    area = sum(e["area"] for e in arms)
    flagged = sum(e["flagged_area"] for e in arms)
    stats = dict(update=u, source=source, pair=reports, arms=arms, lr=LR,
                 checkpoint_max_error=checkpoint_error, checkpoint_l2_error=float((actual-replayed).norm()),
                 replay_max_error=max(p["score_replay_error"] for p in reports),
                 raw=_compare(raw, kept), direction=_compare(direction, remaining),
                 displacement=_compare(actual_delta, other-old), matched_status=status,
                 matched_displacement=None if matched is None else _compare(actual_delta, matched-old),
                 arm_steps=sum(len(e["flagged"]) for e in arms),
                 flagged_steps=sum(sum(e["flagged"]) for e in arms),
                 over_10000_steps=sum(sum(e["over_10000"]) for e in arms),
                 long_drains=sum(e["long_drain"] for e in arms),
                 area=area, flagged_area=flagged, flagged_area_fraction=flagged/area if area else None)
    json.dumps(stats, allow_nan=False)
    return dict(old=old, actual=actual, other=other, matched=matched, stats=stats)
