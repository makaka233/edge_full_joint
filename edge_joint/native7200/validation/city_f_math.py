"""Analytical controls for City F. No scheduler, simulator, updates or test arrivals."""
from fractions import Fraction
from itertools import product

import numpy as np

from .environment_b_design import resources, legal
from .environment_b_pair import require
from .environment_b_build import routes
from .city_value import encode


def design_fraction(rows, layers):
    """Maximise distance from either transition in complete-placement depth."""
    relevant = [r for r in rows if r["kind"] == "full" and r["r"] in (layers, layers+1)]
    require(len(relevant) == 2 and {r["r"] for r in relevant} == {layers, layers+1}
            and all(r["exact"] and r["lower_fraction"] == r["upper_fraction"] for r in relevant),
            "No certified reference interval")
    left, right = [Fraction(r["lower_fraction"]) for r in sorted(relevant, key=lambda r:r["r"])]
    require(0 < left < right <= 1, "Empty interval")
    return (left + right)/2


def scaled(hw, alpha):
    require(isinstance(alpha, Fraction) and 0 < alpha <= 1, "Use an exact fraction")
    result = dict(hw)
    for k, scale in (("ram_GiB", 4), ("ssd_GiB", 1)):
        raw = np.asarray(hw[k])*scale
        require((raw == raw.astype(int)).all(), "Original hardware granularity")
        units = raw.astype(int)*alpha.numerator//alpha.denominator
        require((units > 0).all(), "Zero capacity")
        result[k] = (units/scale).tolist()
    return result


def fastest(hw, x):
    """Exact per-AP shortest layered path for a fixed legal matrix, unloaded ms."""
    require(legal(x, hw), "Illegal layout")
    wire = routes(hw)[2]
    cost = np.asarray(hw["work_by_host_CU"])/hw["cpu_CU_s"]
    result = []
    for chain in hw["services"]:
        tail = 0.
        for k in reversed(chain):
            val = np.where(x[k], cost[k]+tail, np.inf)
            tail = (hw["input_Mbit"][k]*wire + val).min(axis=1)
        result.append(1000*(tail+hw["input_Mbit"][chain[0]]/hw["ap_Mbps"]))
    return np.stack(result, axis=1)


def prices(hw, x, old):
    size, cap = resources(hw)
    w = (2/32)*(size[:, None, :]/cap).sum(axis=2)
    return .08*w[x].sum(), .04*(w[x & ~old].sum()+.25*w[old & ~x].sum())


def threshold_ms(delta_hold, switch, periods):
    require(periods > 0 and switch >= 0, "Invalid switch or duration")
    return 100*(delta_hold + switch/periods)


def direct_costs(hw, amounts, plans, ledger):
    """Whole-block cost of switching vs keeping the previous matrix, same amounts."""
    weight = amounts/amounts.sum((1,2), keepdims=True)
    by_size = {(r["arm"], r["gs"]): r for r in ledger}
    timings = {}
    for arm, seq in plans.items():
        for i, x in enumerate(seq):
            holding, switch = prices(hw, x, seq[max(0, i-1)])
            item = by_size[arm, i+1]
            require(abs(holding-item["holding"]) < 1e-12 and
                    abs(switch-item["switch"]) < 1e-12, "Unmatched charges")
            key = encode(x)
            if key not in timings:
                delay = fastest(hw, x)
                require(np.isfinite(delay).all() and delay.max() < 1500,
                        "Unloaded optimum beyond timeout, revise diagnostic")
                timings[key] = (weight*delay).sum((1,2))
            item["idle_ms"] = float(timings[key][i])
    checks = []
    for arm in "CD":
        for i in (4, 8):
            x, old = plans[arm][i], plans[arm][i-1]
            holding, switch = prices(hw, x, old)
            delta = holding-prices(hw, old, old)[0]
            target = threshold_ms(delta, switch, 4)
            gain = (timings[encode(old)]-timings[encode(x)])[i:i+4].mean()
            checks.append(dict(arm=arm, start=i+1, flips=int((x != old).sum()),
                               delta_holding=delta, switch=switch,
                               required_ms_1gs=threshold_ms(delta, switch, 1),
                               required_ms_4gs=target, required_ms_12gs=threshold_ms(delta, switch, 12),
                               saving_idle_ms=gain, net_idle_equivalent_ms=gain-target))
    return checks, timings


def sensitivity(cost, bills, amounts):
    """G(t) = t*alignment - static_regret - switching at fixed block support.

    cost[i,b] is a four-GS sum of equivalent ms. All reported terms are
    per-GS averages. Schedules are fixed while varying the block mix.
    """
    probs = (amounts / amounts.sum((1,2), keepdims=True)).reshape(3,4,-1).mean(1)
    mix = probs.mean(0)
    mask = probs < mix
    limit = ((np.broadcast_to(mix, probs.shape)[mask]/(mix-probs)[mask]).min()
             if mask.any() else None)
    means = cost.mean(axis=1)
    records = []
    static = float(means.min()/4)
    for a, b, c in product(range(len(cost)), repeat=3):
        if a == b == c:
            continue
        seq = [a,b,c]
        actual = cost[seq, np.arange(3)].sum()/12
        typical = means[seq].sum()/12
        regret = max(0., typical-static)
        switching = (bills[a,b]+bills[b,c])/12
        alignment = typical-actual
        ratio = float((regret+switching)/alignment) if alignment > 1e-10 else None
        records.append(dict(sequence=seq, mix_gain=alignment, static_regret=regret,
                            switch_ms=switching, net_ms=alignment-regret-switching,
                            break_even=ratio))
    ratios = [r for r in records if r["break_even"] is not None]
    first = min(ratios, key=lambda r:r["break_even"]) if ratios else None
    best = max(records, key=lambda r:r["net_ms"]) if records else None
    value = first["break_even"] if first else None
    return dict(max_tv=float(.5*np.abs(probs-mix).sum(1).max()),
                max_mix_factor=None if limit is None else float(limit), first_factor=value,
                crosses_in_domain=bool(value is not None and (limit is None or value < limit)),
                first_route=None if first is None else first["sequence"],
                best_change=None if best is None else best["sequence"],
                mix_gain=None if not best else best["mix_gain"],
                static_regret=None if not best else best["static_regret"],
                switch_ms=None if not best else best["switch_ms"],
                net_ms=None if not best else best["net_ms"])


def finite_schedule(hw, plans, timings, kind, amounts):
    """Full enumeration on the same limited set, including every constant schedule."""
    pool = {}
    for a in ("AC" if kind == "full" else "ABCD"):
        for i in (0, 4, 8):
            x = plans[a][i]
            pool.setdefault(encode(x), x)
    labels = list(pool)
    cost = np.stack([timings[key]+100*prices(hw, x, x)[0]
                     for key, x in pool.items()]).reshape(len(pool), 3, 4).sum(axis=2)
    bills = np.array([[100*prices(hw, new, old)[1] for new in pool.values()]
                      for old in pool.values()])
    static = float(cost.sum(1).min()/12)
    sequences = []
    for a, b, c in product(range(len(pool)), repeat=3):
        k = cost[a,0]+cost[b,1]+cost[c,2]
        sequences.append(((k+bills[a,b]+bills[b,c])/12, (a,b,c), k/12))
    dynamic, indices, _ = min(sequences)
    free = min(v[2] for v in sequences)
    require(free <= dynamic+1e-10 and dynamic <= static+1e-10, "Static inclusion")
    diagnostics = sensitivity(cost, bills, amounts)
    require(abs(max(0.,diagnostics["net_ms"] or 0.)-(static-dynamic)) < 1e-9, "Invalid decomposition")
    return dict(kind=kind, layouts=len(labels), schedules=len(sequences),
                best_static_ms_eq=static, best_dynamic_ms_eq=dynamic,
                timing_gain_ms_eq=static-dynamic, free_switch_gain_ms_eq=static-free,
                static_matrix=labels[int(cost.sum(1).argmin())],
                dynamic_matrices=[labels[i] for i in indices], **diagnostics)
