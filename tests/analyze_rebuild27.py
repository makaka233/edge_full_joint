"""Offline paired demand analysis. No steps, policy inference, or seed selection."""
import numpy as np

import analyze_rebuild25 as audit25
import verify_rebuild25 as previous
from verify_rebuild27 import BASE, ROOT, MODES, FIXED, SEEDS, WEEK, FORK


def normalize(x):
    total = x.sum(axis=-1, keepdims=True)
    return np.divide(x, total, out=np.zeros_like(x, dtype=float), where=total > 0)


def distance(x, y):
    """Total variation in percent."""
    return 50 * np.abs(normalize(x) - normalize(y)).sum(axis=-1)


def stats(x):
    return dict(zip(("mean", "median", "p95", "max"), map(float, (np.mean(x), np.median(x),
                                                                   np.quantile(x, .95), np.max(x)))))


def counts(history, field):
    x = np.array([row[field] for row in history[:WEEK]], dtype=np.int64)
    return np.diff(x, axis=0, prepend=0)


def from_first_day(x):
    return distance(x[12:], x[:12].sum(axis=0))


def spatial_tv(x):
    """Distance between actual human joint shares and the product of their marginals."""
    human = x[:, :, :5]
    weights = normalize(human.sum(axis=-1))
    return np.sum(weights * distance(human, human.sum(axis=1, keepdims=True)), axis=-1)


class PairedAudit(audit25.RunAudit):
    def __init__(self, mode):
        super().__init__(ROOT/mode)
        self.mode = mode
        self.sources = {}

    def check(self, seed, name, periods, flags=None, origin=None, prefix=None):
        history = super().check(seed, name, periods, flags, origin, prefix)
        x, y = counts(history, "offered"), counts(history, "accepted")
        assert np.all((x >= y) & (y >= 0))
        for row in history:
            assert row["mode"] == MODES.index(self.mode)+1
            assert np.sum(row["offered"]) == row["audit"]["marks"]
            assert np.array_equal(np.sum(row["accepted"], axis=0), row["audit"]["counts"])
            tick = min(row["tick"], WEEK)
            observed = (row["sources"], row["offered"])
            assert self.sources.setdefault((seed, tick), observed) == observed
        return history


def demand_check(weeks):
    # Count each external stream once. All other paths have matched fingerprints.
    output = {}
    for s in SEEDS:
        a, b = [weeks[mode][s, FIXED[0]] for mode in MODES]
        for left, right in zip(a[:WEEK], b[:WEEK]):
            for key in ("sources", "long_events", "short_events"):
                assert left[key] == right[key]
        first, second = counts(a, "offered"), counts(b, "offered")
        assert np.array_equal(first[:, :, 5:], second[:, :, 5:])
        assert np.array_equal(first.sum(axis=-1), second.sum(axis=-1))
        output[s] = dict(long=a[WEEK-1]["long_events"], short=a[WEEK-1]["short_events"],
                         global_difference=stats(distance(first.sum(1), second.sum(1))))
    for mode in MODES:
        offered = np.stack([counts(weeks[mode][s, FIXED[0]], "offered") for s in SEEDS])
        strength = np.stack([from_first_day(x.sum(1)) for x in offered])
        spatial = np.stack([spatial_tv(x) for x in offered])
        joint_change = np.stack([from_first_day(x.reshape(WEEK, -1)) for x in offered])
        output[mode] = dict(strength=stats(strength), spatial=stats(spatial),
                            joint_change=stats(joint_change), rate=float(offered.sum()/(4*WEEK*7200)),
                            per_week={s: dict(strength=stats(u), spatial=stats(v), joint_change=stats(w))
                                      for s, u, v, w in zip(SEEDS, strength, spatial, joint_change)})
    return output


def analyze_arm(audit):
    weeks = {(s, k): audit.check(s, k, WEEK) for s in SEEDS for k in FIXED}
    switching = audit25.switches(audit, weeks)
    assert audit.periods == 1920 and len(audit.checked) == 28
    assert len(audit.streams) == WEEK*len(SEEDS)
    if isinstance(audit, PairedAudit):
        assert {p.stem for p in audit.root.glob("*.jsonl")} == audit.checked
    fixed = {k: audit25.summarize([weeks[s, k] for s in SEEDS], WEEK) for k in FIXED}
    winner = min(FIXED, key=lambda k: fixed[k]["ms"])
    chosen, holds, weekly = [], [], []
    per_week = {}
    for row in switching["hindsight"]:
        s, origin, choice = row["seed"], row["origin"], row["choice"]
        path = weeks[s, origin]
        holds.append(path)
        weekly.append(weeks[s, row["best"]])
        if choice != origin:
            tag = previous.filename(s, choice, origin=origin)
            path = path[:FORK] + previous.rows(audit.root/f"{tag}.jsonl")
        chosen.append(path)
        per_week[s] = {k: audit25.interval(weeks[s, k]) for k in FIXED}

    # Different fixed histories, not costs of a realizable switching path.
    windows = np.array([[audit25.interval(weeks[s, k], j, j+1 if j+1 < WEEK else None)
                         for k in FIXED] for s in SEEDS for j in range(WEEK)])
    floor = windows.min(axis=1)
    accepted = []
    for history in weeks.values():
        cumulative = np.array([r["audit"]["counts"] for r in history[:WEEK]])
        accepted.extend(from_first_day(np.diff(cumulative, axis=0, prepend=0)))
    gaps = {k: stats(100*(1-floor/windows[:, j])) for j, k in enumerate(FIXED)}
    after = audit25.summarize(chosen, WEEK)
    hold = audit25.summarize(holds, WEEK)
    best_each_week = audit25.summarize(weekly, WEEK)
    worst_week = {k: max(audit25.gain(costs[k], min(costs.values()))
                         for costs in per_week.values()) for k in FIXED}
    gains = [x["post_pct"] for x in switching["paths"]]
    report = dict(requests=audit.requests, periods=audit.periods, tails=audit.tails,
                  overall=audit25.summarize(list(weeks.values()), WEEK), fixed=fixed,
                  per_week=per_week, worst_week_pct=worst_week, switching=switching,
                  positive=sum(x>0 for x in gains),
                  sustained=sum(x["sustained"] for x in switching["paths"]),
                  best_post=max(gains), static=winner, hindsight=after,
                  prefix_hold=hold, best_each_week=best_each_week,
                  hindsight_vs_hold=audit25.gain(hold["ms"], after["ms"]),
                  hindsight_vs_weekly=audit25.gain(best_each_week["ms"], after["ms"]),
                  hindsight_vs_static=audit25.gain(fixed[winner]["ms"], after["ms"]),
                  admitted=stats(accepted), window_gaps=gaps,
                  wins=np.bincount(windows.argmin(axis=1), minlength=len(FIXED)).tolist())
    return weeks, report


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    manifest = audit25.read(ROOT/"manifest.json")
    status = audit25.read(ROOT/"status.json")
    if not status["complete"]:
        print("Unsettled runs retained. No completed-week claim.", status)
        return
    assert manifest["seeds"] == list(SEEDS) and manifest["modes"] == list(MODES)
    assert manifest["baseline"] == previous.digest(previous.ROOT/"analysis.json")
    for name, expected in manifest["dll"].items():
        assert previous.digest(BASE/name) == expected
    for k in FIXED:
        assert previous.digest(ROOT/f"{k}.bin") == manifest["hashes"][k]
        assert previous.digest(previous.ROOT/f"{k}.bin") == manifest["hashes"][k]
    _, baseline = analyze_arm(audit25.RunAudit(previous.ROOT))
    old = audit25.read(previous.ROOT/"analysis.json")
    assert old["switching"] == baseline["switching"] and old["fixed"] == baseline["fixed"]
    weeks = {}
    results = {"baseline": baseline}
    for mode in MODES:
        weeks[mode], results[mode] = analyze_arm(PairedAudit(mode))
    checks = demand_check(weeks)
    assert sum(results[m]["periods"] for m in MODES) == manifest["budget"] == 3840
    assert status["settled"] == 56
    previous.write(ROOT/"analysis.json", dict(commit=manifest["commit"], demand=checks, arms=results))
    for name, report in results.items():
        print(name, report["static"], report["positive"], report["sustained"],
              report["best_post"], report["hindsight_vs_static"])


if __name__ == "__main__":
    main()
