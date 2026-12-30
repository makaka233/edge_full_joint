"""Static diagnostic for the eight REBUILD199 systems. No event runs.

From the project root: python -B -m simulation.packing199

The per-host enumeration measures local whole-chain availability, not the
quality of a dispatch or the amount of traffic saved. Its oracle relaxes
global coverage and uses hindsight. No matrices go to policies or training.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from simulation.world199 import make


ROOT = Path("runs/results/REBUILD199")
SEEDS = tuple(range(1994101, 1994109))
NAMES = "ABCDEFGH"
METRICS = ("arrivals", "core_seconds_at_uniform_host", "logical_internal_MiB")
SUBSETS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
FLAGS = 1 << np.arange(8)


def subset_sums(ram):
    """All 2^n exact subset sums of input doubles on a common dyadic grid."""
    fractions = [float(x).as_integer_ratio() for x in ram]
    den = max(d for _, d in fractions)
    values = [v * (den // d) for v, d in fractions]
    assert min(values) > 0 and sum(values) <= np.iinfo(np.int64).max
    sums = np.empty(1 << len(values), dtype=np.int64)
    sums[0] = 0
    for i, value in enumerate(values):
        n = 1 << i
        np.add(sums[:n], value, out=sums[n:2*n])
    sums.sort()
    return den, sums


def identity(w):
    """Independent continuous business scales imply almost-sure injectivity.

    For each pair of distinct subsets, take any business where membership
    differs. Its nominal RAM subset sums are distinct, so conditioning on
    every other scale leaves at most one real value for its own scale that
    would equalise RAM. The union of all such null events is finite.
    Check the actual finite-precision generated instances separately.
    """
    local = {}
    for b, name in enumerate(NAMES):
        den, values = subset_sums(w["ref_r"][w["biz"] == b])
        assert np.diff(values).min() > 0
        local[name] = values / den
    den, values = subset_sums(w["r"])
    gap = int(np.diff(values).min())
    # IEEE nearest rounding for each summation, no cancellation. Error for
    # either order is at most gamma_{n-1} sum_i r_i. Input bytes are fixed.
    nu = (len(w["r"]) - 1) * 2.**-53
    double_gap_error = 2 * (nu / (1 - nu)) * (int(values[-1]) / den)
    return dict(nominal_ram_subsets_GiB=local, subsets=len(values),
                common_denominator=den, min_gap_numerator=gap,
                min_gap_GiB=gap / den, pair_roundoff_GiB=double_gap_error,
                unique_exact=gap > 0, unique_with_double_sums=gap / den > double_gap_error)


def winners(mask, objective):
    # Rows are whole-chain subsets. Discard only subsets contained in other
    # feasible subsets. All coverage metrics are nonnegative.
    subset = np.flatnonzero(mask)
    sup = subset[:, None] | FLAGS
    maximal = ~np.any(mask[sup] & ~SUBSETS[subset], axis=1)
    subset = subset[maximal]
    return subset[np.argmax(objective @ SUBSETS[subset].T, axis=1)]


def static_witness(feasible, attributes):
    """Construct one feasible, demand-blind layout for the readiness metric.

    This establishes a static lower witness only, never a latency bound.
    The 8 anchors are private to this proof. Each is hosted on a different
    site. Every other site is free, all sites may serve additional chains.
    """
    value = (attributes[:, 1:] / attributes[:, 1:].sum(axis=0)).sum(axis=1)
    score = SUBSETS @ value
    raw = np.where(feasible, score, -np.inf)
    best = np.max(raw, axis=1)
    anchor = np.zeros(len(raw), dtype=np.int32)
    for b in np.argsort(feasible[:, FLAGS].sum(axis=0), kind="stable"):
        loss = best - np.max(raw[:, SUBSETS[:, b]], axis=1)
        loss[anchor != 0] = np.inf
        if not np.isfinite(loss).any():
            raise ValueError("No anchor witness found")
        anchor[loss.argmin()] = FLAGS[b]
    allowed = (np.arange(256)[None, :] & anchor[:, None]) == anchor[:, None]
    result = np.argmax(np.where(allowed, raw, -np.inf), axis=1)
    assert feasible[np.arange(len(result)), result].all() and np.bitwise_or.reduce(result) == 255
    return result


def fractions(numerator, denominator):
    return dict(zip(METRICS, numerator / denominator))


def one(seed):
    supply = json.loads((ROOT / "supply" / f"{seed}.json").read_text(encoding="utf-8"))
    w = make(seed, 14)
    for group in ("transactions", "hardware"):
        for k, v in supply[group].items():
            if k in w:
                assert np.array_equal(w[k], v), (seed, k)
    np.testing.assert_allclose(w["demand"].mean(axis=0), supply["mean_demand"],
                               rtol=1.e-13, atol=0.)
    # Counts are integrated conditional intensities. A unit of work is
    # counted at mean reference cost across available hosts, independently
    # of how many feasible local copies exist. Final replies are excluded.
    arrivals = w["demand"] * 900.
    data = w["data"].copy()
    data[w["offset"][1:] - 1] = 0.
    group = lambda vector: np.add.reduceat(vector, w["offset"][:-1])
    attributes = np.stack([np.ones(8), group(w["work"].mean(axis=1)), group(data)], axis=-1)
    denominator = arrivals.sum(axis=(0, 1)) @ attributes
    assert abs(denominator[0] - supply["summary"]["count"]) < .001
    feasible = ((SUBSETS @ group(w["r"]) <= w["ram"][:, None]) &
                (SUBSETS @ group(w["s"]) <= w["ssd"][:, None]))
    assert np.array_equal(feasible[:, FLAGS].sum(axis=0),
                          [len(supply["services"][b]["fit_nodes"]) for b in NAMES])
    out = {}
    # Single common bundle. Remaining slots can vary arbitrarily, with no
    # credit here. Optimised independently for each metric, a posteriori.
    total = arrivals.sum(axis=(0, 1))
    patterns = np.flatnonzero(feasible.all(axis=0))
    common = (SUBSETS[patterns] * total) @ attributes
    out["common_bundle_oracle"] = common.max(axis=0)
    common_groups = ["".join(np.array(list(NAMES))[SUBSETS[patterns[i]]])
                     for i in common.argmax(axis=0)]
    # Static witness uses no future arrivals, including no demand prior.
    choice = static_witness(feasible, attributes)
    out["feasible_static_witness"] = np.sum(arrivals.sum(axis=0) * SUBSETS[choice], axis=0) @ attributes
    # For each demand window and access site enumerate all 256 subsets. The
    # maxima use a separate choice for each metric. Joint 50:50 support
    # uses the same choice for CPU and bytes. Normalisation is system-wide.
    joint = attributes[:, 1:] / denominator[1:]
    for title, step in (("static", len(arrivals)), ("4h", 16), ("15m", 1)):
        blocks = arrivals.reshape(-1, step, len(feasible), 8).sum(axis=1)
        maxima = np.zeros(3)
        selected = np.zeros(8)
        for j, fit in enumerate(feasible):
            a = blocks[:, j]
            for k in range(3):
                ids = winners(fit, a * attributes[:, k])
                maxima[k] += np.sum((a * SUBSETS[ids]) @ attributes[:, k])
            ids = winners(fit, a * joint.sum(axis=1))
            selected += (a * SUBSETS[ids]).sum(axis=0)
        out[f"{title}_separate_oracle"] = maxima
        out[f"{title}_common_choice_oracle"] = selected @ attributes
    for before, after in (("common_bundle_oracle", "static_separate_oracle"),
                          ("feasible_static_witness", "static_separate_oracle"),
                          ("static_separate_oracle", "4h_separate_oracle"),
                          ("4h_separate_oracle", "15m_separate_oracle")):
        assert np.all(out[before] <= out[after] + 1.e-9 * denominator)
    shares = {k: fractions(v, denominator) for k, v in out.items()}
    result = dict(seed=seed, hosts=len(feasible), identity=identity(w),
                  common_sets=len(patterns), common_best_subsets=dict(zip(METRICS, common_groups)),
                  readiness_shares=shares, unnormalised=out, total=denominator,
                  witness_copies=SUBSETS[choice].sum(axis=0))
    return result


def main():
    base = ROOT / "packing"
    base.mkdir(exist_ok=True, parents=True)
    def save(name, row):
        (base / name).write_text(json.dumps(row, default=lambda x: x.tolist(),
                                             allow_nan=False, indent=2) + "\n", encoding="utf-8")
    reports = []
    for seed in SEEDS:
        row = one(seed)
        save(f"{seed}.json", row)
        reports.append(row)
        print(seed, row["identity"]["min_gap_GiB"], row["identity"]["pair_roundoff_GiB"],
              row["common_best_subsets"])
    total = sum(r["total"] for r in reports)
    summary = dict(seeds=SEEDS, total=total,
                   min_gap_GiB=min(r["identity"]["min_gap_GiB"] for r in reports),
                   max_pair_roundoff_GiB=max(r["identity"]["pair_roundoff_GiB"] for r in reports),
                   unique=all(r["identity"]["unique_with_double_sums"] for r in reports),
                   readiness_shares={k: fractions(sum(r["unnormalised"][k] for r in reports), total)
                                     for k in reports[0]["unnormalised"]})
    save("summary.json", summary)
    print(json.dumps(summary, indent=2, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
