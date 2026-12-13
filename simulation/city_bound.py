"""Optimistic completed E2E bounds for a single static city layout."""
from fractions import Fraction
from math import ceil, floor, lcm

from .native.inputs import CITY, ENVIRONMENT, SERVICES


def _q(value):
    return Fraction(str(value))


def _pack(items, capacities):
    """Maximize covered CU with pooled storage and two packing inequalities."""
    # Per-node capacities include the same RAM/SSD tolerances as reward.legal.
    # Rounding to milli-GiB enlarges the feasible set, including on jittered nodes.
    k = len(capacities)
    ram = max(r for r, s in capacities)
    ssd = max(s for r, s in capacities)
    cap_r, cap_s = ceil(k * ram * 1000), ceil(k * ssd * 1000)
    scale = lcm(*(cu.denominator for _, _, cu in items))
    dp = {(0, 0, 0, 0): (0, ())}
    heavy_ram, heavy_ssd = [], []
    for label, (r, s), cu in items:
        if not cu or not any(r <= a and s <= b for a, b in capacities):
            continue
        # Two items using over half of the same maximum single-node resource
        # cannot coexist on any C. Count RAM and SSD classes separately.
        hr, hs = int(2 * r > ram), int(2 * s > ssd)
        if hr:
            heavy_ram.append(label)
        if hs:
            heavy_ssd.append(label)
        cost_r, cost_s = floor(r * 1000), floor(s * 1000)
        value = int(cu * scale)
        previous = dp.copy()
        for (a, b, i, j), (score, selected) in previous.items():
            state = (a + cost_r, b + cost_s, i + hr, j + hs)
            if state[0] > cap_r or state[1] > cap_s or i + hr > k or j + hs > k:
                continue
            if score + value > dp.get(state, (-1, ()))[0]:
                dp[state] = (score + value, selected + (label,))
    score, chosen = max(dp.values())
    return Fraction(score, scale), dict(
        selected=list(chosen), heavy_ram=heavy_ram, heavy_ssd=heavy_ssd,
        heavy_limit=k, pooled_ram_gib=cap_r / 1000, pooled_ssd_gib=cap_s / 1000)


def static_bound(counts, timeout_rate):
    """Lower bounds in ms for nonempty completed cohorts under a timeout cap.

    The selected items are indices in the relaxed packing (stages for split,
    services for whole). They do not necessarily form a realizable deployment.
    """
    if CITY is None:
        raise ValueError("Select a city resource profile before computing bounds")
    counts = list(counts)
    rate = _q(timeout_rate)
    if (len(counts) != 10 or any(int(v) != v or v < 0 for v in counts)
            or not sum(counts) or not 0 <= rate < 1):
        raise ValueError("Expected ten nonnegative integer counts, positive total and rate in [0,1)")
    counts = list(map(int, counts))
    n = sum(counts)
    allowed = min(n - 1, ceil(n * rate))
    c = [i for i, tier in enumerate(CITY["node_types"]) if tier == "C"]
    cpu = list(map(_q, ENVIRONMENT["cpu"]))
    slow = max(v for i, v in enumerate(cpu) if i not in c)
    fast = max(cpu)
    # Include a small guard for floating-point storage sums in the legal check.
    caps = [(_q(ENVIRONMENT["ram_node"][i]) + _q("0.000001001"),
             _q(ENVIRONMENT["ssd_node"][i]) + _q("0.000010001")) for i in c]
    ap = _q(ENVIRONMENT["ap_mbps"])
    work = list(map(_q, SERVICES["work"]))
    ram = list(map(_q, SERVICES["ram_stage"]))
    ssd = list(map(_q, SERVICES["ssd_stage"]))
    chains = SERVICES["services"]
    baseline = [_q(SERVICES["input"][chain[0]]) / ap + sum(work[t] for t in chain) / slow
                for chain in chains]
    total = sum(num * t for num, t in zip(counts, baseline))
    worst = max(t for num, t in zip(counts, baseline) if num)
    result = dict(n=n, timeout_allowance=allowed, baseline_ms=float(1000 * total / n),
                  max_request_ms=float(1000 * worst), c_nodes=c,
                  fastest_cpu=float(fast), fastest_non_c_cpu=float(slow))
    for mode in ("split", "whole"):
        items = []
        for j, chain in enumerate(chains):
            groups = [chain] if mode == "whole" else [[t] for t in chain]
            for group in groups:
                storage = sum(ram[t] for t in group), sum(ssd[t] for t in group)
                cu = counts[j] * sum(work[t] for t in group)
                items.append((j if mode == "whole" else group[0], storage, cu))
        covered, detail = _pack(items, caps)
        saving = covered * (1 / slow - 1 / fast)
        # Removing x requests subtracts at most x * worst from their ideal
        # total. The resulting lower bound decreases with x since total <= n*worst.
        bound = max(0, (total - saving - allowed * worst) / (n - allowed))
        result[mode + "_ms"] = floor(bound * 10**12) / 10**9
        result[mode] = dict(detail, cpu_saving_ms_per_request=float(1000 * saving / n))
    return result
