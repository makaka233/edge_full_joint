"""Shared checks for settled two-week runs and the existing fixed R0 mapping."""
import json

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text("utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def map_layout(layout, cat, ram, ssd):
    """Permute whole columns, matching memory hosts by RAM and disk hosts by SSD."""
    needs = layout.T @ cat.stages[:, 6:]
    result = np.zeros_like(layout)
    source = cat.nodes[:, 1]
    for old, new, axis, limit in ((source == 24, ssd == 128, 0, ram),
                                  (source == 16, ram == 16, 1, ssd),
                                  (source == 32, ram == 32, 0, ram)):
        a, b = np.flatnonzero(old), np.flatnonzero(new)
        require(len(a) == len(b), "incompatible resource profile")
        left = a[np.argsort(needs[a, axis], kind="stable")]
        right = b[np.argsort(limit[b], kind="stable")]
        result[:, right] = layout[:, left]
    require(sorted(map(tuple, layout.T)) == sorted(map(tuple, result.T)), "R0 columns changed")
    return result


CAPACITY47 = ((3, 24, 192), (6, 32, 256), (3, 40, 384), (4, 16, 384),
              (8, 20, 448), (4, 24, 640), (4, 40, 640))
PREVIOUS = ((20, 128), (24, 128), (28, 128), (16, 320),
            (16, 384), (16, 448), (32, 384))


def fixed47(layout, cat, frame, *, extend=False):
    """Evaluation only. Recover the old group identity before mapping R0."""
    limits = frame[32:96].reshape(2, 32).T
    previous = np.empty_like(limits)
    for (count, ram, ssd), old in zip(CAPACITY47, PREVIOUS, strict=True):
        slots = (limits == [ram, ssd]).all(1)
        require(slots.sum() == count, "unexpected capacity group")
        previous[slots] = old
    x = map_layout(layout, cat, *previous.T)
    costs = cat.stages[:, 6:]
    if extend:
        # V is always the last stage of each chain. Never consult outcomes.
        last = np.flatnonzero(np.r_[np.diff(cat.stages[:, 0]) != 0, True])
        for j, room in enumerate(limits - x.T @ costs):
            fit = [i for i in last if not x[i, j] and (costs[i] <= room).all()]
            if fit:
                i = min(fit, key=lambda k: (not x[k-1, j], x[k].sum(), k))
                x[i, j] = 1
    require((x.T @ costs <= limits).all() and x.any(1).all(), "invalid fixed control")
    return x


def check_group(path):
    result = read(path)
    require(len(result["trajectories"]) == 8, "missing lanes")
    for lane in result["trajectories"]:
        r, steps = lane["report"], lane["steps"]
        require(len(steps) == 168 and r["done"] and r["arrived"] == r["completed"] > 0
                and r["delay"] > 0 and not r["pending"], "unsettled")
        audit = steps[-1]["audit"]
        require(sum(audit["counts"]) == r["arrived"] == sum(s["arrivals"] for s in steps),
                "arrivals differ")
        np.testing.assert_allclose([sum(audit["parts"]), sum(audit["delay"])],
                                   r["delay"], rtol=1e-7)
    return result


def compare(rows, a, b):
    changes = [1-x["mean_ms"]/y["mean_ms"] for x, y in
               zip(rows[a]["trajectories"], rows[b]["trajectories"], strict=True)]
    gain = 1-rows[a]["mean_ms"]/rows[b]["mean_ms"]
    faster = sum(v > 0 for v in changes)
    worse = sum(v < -.1 for v in changes)
    return dict(gain=gain, faster=faster, worse_over_10=worse, paired=changes,
                median=float(np.median(changes)), worst=min(changes),
                passed=gain >= .05 and faster >= 6 and worse <= 1)


def checkpoint(folder, tick, *, reference_segments=42):
    saved = torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=False)
    require(saved["tick"] == tick and saved["updates"] == tick//4 and
            len(saved["references"]) == min(tick//4, reference_segments), "incorrect committed boundary")
    weights = torch.load(folder/f"policy-{tick//4:03}.pt", map_location="cpu", weights_only=True)
    require(all(torch.equal(v, saved["model"][k]) for k, v in weights.items()),
            "checkpoint and policy differ")
    require(len(saved["optimizers"]) == 2, "missing optimizers")
    for opt in saved["optimizers"]:
        require(opt["state"] and all(int(v["step"]) == tick//4 for v in opt["state"].values()),
                "optimizer state mismatch")
    return saved


def verify_training(folder, groups, *, branch=False, matching=False):
    window = 3 if matching else 42
    saved = checkpoint(folder, 168*groups, reference_segments=window)
    if matching:
        require("critic" in saved and "predictor" not in saved and
                not saved["traces"].count_nonzero(), "terminal trace or value state")
    require(saved["group"] == groups and not saved["lanes"], "incomplete training")
    history = []
    for g in range(1, groups+1):
        result = check_group(folder/f"group-{g:03}.json")
        if matching:
            reports = [l["report"] for l in result["trajectories"]]
            mean = sum(r["delay"] for r in reports) / sum(r["arrived"] for r in reports)
            np.testing.assert_allclose([result["mean_ms"], result["performance_reward_s"]],
                                       [1000*mean, -mean])
        for j in range(42):
            number = 42*(g-1)+j+1
            u = read(folder/f"update-{number:03}.json")
            require(u["index"] == number and u["n"] == 32 and u["terminal"] == (j == 41)
                    and u["history_size"] == len(history), "boundary mismatch")
            if history:
                d, n = map(sum, zip(*history))
                np.testing.assert_allclose(u["reference_s"], d/n)
            if j == 41 and not (branch or matching):
                np.testing.assert_array_equal(u["boundary_values"], np.zeros(8))
            rows = [s for lane in result["trajectories"] for s in lane["steps"][4*j:4*j+4]]
            require(all(s["policy_version"] == number-1 for s in rows), "wrong version")
            require(u["arrived"] == sum(s["arrivals"] for s in rows), "wrong segment count")
            np.testing.assert_allclose(u["area_s"], sum(s["cost"] for s in rows)*147873600)
            if branch or matching:
                rewards = [s["cost"]*(-168) + rho*s["arrivals"]/880200
                           for rho, lane in zip(u["reference_s"], result["trajectories"], strict=True)
                           for s in lane["steps"][4*j:4*j+4]]
                r = np.array(rewards).reshape(8, 4)
                if matching:
                    if not history:
                        a = np.array([s["cost"] for s in rows]).reshape(8, 4).sum(1)*147873600
                        n = np.array([s["arrivals"] for s in rows]).reshape(8, 4).sum(1)
                        np.testing.assert_allclose(u["reference_s"], (a.sum()-a)/(n.sum()-n))
                    np.testing.assert_allclose(u["rewards"], r, atol=1e-10)
                    y = r.copy()
                    for t in (2, 1, 0):
                        y[:, t] += .75*y[:, t+1]
                    np.testing.assert_allclose(u["returns"], y, atol=1e-10)
                    w = np.array([2.734375, 2.3125, 1.75, 1.])
                    np.testing.assert_allclose(u["target_weight"], w)
                    np.testing.assert_allclose(u["advantages"], y-w*u["values"], atol=1e-10)
                    if j == 0:
                        require(u["history_grad"] == 0., "trace leaked across episodes")
                else:
                    np.testing.assert_allclose(u["returns"], r[:, ::-1].cumsum(1)[:, ::-1], atol=1e-10)
            history = (history+[(u["area_s"], u["arrived"])])[-window:]
    require(history == saved["references"], "reference window differs")
