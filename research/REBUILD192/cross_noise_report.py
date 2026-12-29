"""Pure array analysis of two-system, two-arm H6 source replays."""
import numpy as np


def require(value, message):
    if not value:
        raise ValueError(message)


def terms(scores, area, baseline):
    """Shape [system, arm, time, parameter]. No gradient normalisation here."""
    s, y, b = [np.asarray(a, dtype=np.float64) for a in (scores, area, baseline)]
    require(s.ndim == 4 and s.shape[:2] == (2, 2) and s.shape[:3] == y.shape
            and b.shape == (s.shape[2],) and all(np.isfinite(a).all() for a in (s, y, b))
            and (y >= 0).all(), "bad scores or physical area")
    future = np.cumsum(y[:, :, ::-1], axis=2)[:, :, ::-1]
    # Preserve the actual return_to_go subtraction and summation order.
    diff = np.cumsum((y[:, 0]-y[:, 1])[:, ::-1], axis=1)[:, ::-1]
    g = np.einsum("it,itd->id", diff, .5*(s[:, 0]-s[:, 1]))
    result = {"raw": g}
    for name, v in (("zero", future), ("past", future-b)):
        z = .5*np.einsum("iat,iatd->id", v[:, ::-1], s)
        own = .5*np.einsum("iat,iatd->id", v, s)
        np.testing.assert_allclose(g+z, own, rtol=1.e-9, atol=1.e-5)
        result[name] = z
    require(all(np.isfinite(a).all() for a in result.values()), "nonfinite estimate")
    return result


def unit(x):
    return x/(np.linalg.norm(x, axis=-1, keepdims=True)+1.e-12)


def quadratic(row, name):
    """Q(lambda) = q0 + lambda*cross + lambda**2 * qz."""
    g, z = row["terms"]["raw"], row["terms"][name]
    a, b = g[0]-g[1], z[0]-z[1]
    return np.array([.5*(a@a), a@b, .5*(b@b)])


def coefficient(q):
    require(np.isfinite(q).all() and q[2] >= 0, "invalid calibration terms")
    return 0. if q[2] == 0 else -float(q[1])/(2*float(q[2]))


def weights(rows, population):
    """Use only for a complete stratum sample, never for the timing probe."""
    selected = np.asarray([r["severe"] for r in rows], bool)
    n1 = int(selected.sum())
    n0 = len(rows)-n1
    require(len({r["update"] for r in rows}) == len(rows)
            and 2 <= n0 <= population-n1 and n1 > 0, "bad census or sample")
    w = np.where(selected, 1., (population-n1)/n0)
    np.testing.assert_allclose(w, [r["weight"] for r in rows], rtol=1.e-14, atol=0)
    return w, selected


def fit(rows, population=128):
    w, _ = weights(rows, population)
    out = {}
    for name in ("zero", "past"):
        items = np.stack([quadratic(r, name) for r in rows])*w[:, None]
        total = items.sum(0)
        # Re-sum after omission to avoid catastrophic cancellation.
        omit = {r["update"]: coefficient(np.delete(items, i, axis=0).sum(0)) for i, r in enumerate(rows)}
        out[name] = dict(lam=coefficient(total), identified=bool(total[2] > 0),
                         sum_quadratic=total.tolist(), leave_one_fit_out=omit)
    return out


def per_update(row, name, lam):
    g, z = row["terms"]["raw"], row["terms"][name]
    h = g+lam*z
    v, raw = unit(h), unit(g)
    gap = h[0]-h[1]
    # The two systems are independent *before* outcome stratification.
    return dict(q=float(.5*(gap@gap)), pair_squares=(h*h).sum(axis=1).tolist(),
                cross_unit=float(.5*((g[0]@v[1])+(g[1]@v[0]))),
                cross_raw=float(.5*((g[0]@h[1])+(g[1]@h[0]))),
                unit_delta=float(np.linalg.norm((v-raw).mean(0))),
                unit_step=float(np.linalg.norm(v.mean(0))),
                cos_with_raw=(v*raw).sum(1).tolist())


def summary(rows, calibration, population=128):
    """SRS without replacement only in the ordinary-update stratum."""
    w, severe = weights(rows, population)
    u = [r["update"] for r in rows]
    labels = np.array([r["severe_pairs"] for r in rows], bool)
    require(labels.shape == (len(rows), 2) and np.array_equal(labels.any(1), severe),
            "bad risk metadata")
    modes = dict(raw=("zero", 0.), own=("zero", 1.), primary=("zero", calibration["zero"]["lam"]),
                 own_past=("past", 1.), fitted_past=("past", calibration["past"]["lam"]))
    stats = [{k: per_update(r, *pair) for k, pair in modes.items()} for r in rows]
    base = np.array([record["raw"]["q"] for record in stats])
    require(w@base > 0, "zero reference variance")
    n0, N0 = int((~severe).sum()), population-int(severe.sum())

    def ratio(y, x):
        return float(y/x) if x > 0 else None

    def concentration(values):
        weighted = w*values
        i = int(np.argmax(abs(weighted)))
        return dict(mean=float(weighted.sum()/population), largest_update=u[i],
                    largest_absolute_share=ratio(abs(weighted[i]), abs(weighted).sum()),
                    weighted_sum_without_largest=float(np.delete(weighted, i).sum()))

    methods = {}
    for k, (name, lam) in modes.items():
        dat = [item[k] for item in stats]
        fetch = lambda key: np.asarray([x[key] for x in dat])
        current = fetch("q")
        delta = current-base
        gap = float((w@delta)/population)
        se = float(N0/population*np.sqrt((1.-n0/N0)*np.var(delta[~severe], ddof=1)/n0))
        full = ratio(w@current, w@base)
        loo = {}
        for i, update in enumerate(u):
            take = np.arange(len(rows)) != i
            loo[update] = ratio(w[take]@current[take], w[take]@base[take])
        fit_loo = {}
        if k in ("primary", "fitted_past"):
            for j, alt in calibration[name]["leave_one_fit_out"].items():
                q = [per_update(r, name, alt)["q"] for r in rows]
                fit_loo[int(j)] = ratio(w@q, w@base)
        pair_sq = fetch("pair_squares")*w[:, None]
        contrib = w*current
        methods[k] = dict(lam=lam, single_system_trace=float(w@current/population),
            mean_of_two_trace=float(w@current/(2*population)), variance_ratio=full,
            trace_difference=gap, ordinary_sampling_se=se, ordinary_upper=gap+1.96*se,
            adverse_updates=int((delta > 0).sum()), severe_contribution=ratio(contrib[severe].sum(), contrib.sum()),
            severe_pair_square_share=ratio(pair_sq[labels].sum(), pair_sq.sum()),
            top_weighted_pair_square_share=ratio(pair_sq.max(), pair_sq.sum()),
            trace_concentration=concentration(current), cross_unit=concentration(fetch("cross_unit")),
            cross_raw=concentration(fetch("cross_raw")), mean_unit_delta=float(w@fetch("unit_delta")/population),
            largest_unit_delta=float(fetch("unit_delta").max()), leave_one_out=loo, refit_without_one=fit_loo)
    return dict(systems_per_update=2, population=population, severe_census=int(severe.sum()),
                ordinary_population=N0, ordinary_sample=n0, methods=methods,
                rows=[dict(update=i, weight=float(a), estimates=rec) for i, a, rec in zip(u, w, stats)])


def verdict(calibration, holdout):
    r = holdout["methods"]["primary"]
    if not calibration["zero"]["identified"]:
        return "unidentified"
    if r["variance_ratio"] >= 1:
        return "variance_reduction_rejected"
    sensitive = list(r["leave_one_out"].values())+list(r["refit_without_one"].values())
    if not r["refit_without_one"] or any(v is None or v >= 1 for v in sensitive) or r["ordinary_upper"] >= 0:
        return "unresolved"
    return "raw_variance_signal_only"
