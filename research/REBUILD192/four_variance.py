"""Equal four-episode budgets at ONE frozen policy and physical horizon.

Systems X are iid. Within X the four arms share the external tape and start
state, with independent policy draws conditional on all shared randomness.
No post-outcome selection. Scores are gradients of log trajectory probabilities
for each period, before weighting, clipping or normalization. The last period's
area includes settlement and every earlier score can affect every later cost.
"""
import numpy as np


PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def _array(x, ndim):
    x = np.asarray(x)
    if x.dtype != np.float64 or x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError(f"expected a finite nonempty {ndim}D float64 array")
    return x


def pairing(scores, areas):
    """Return raw h_ab in [3,2,P] order (01,23), (02,13), (03,12)."""
    s, a = _array(scores, 3), _array(areas, 2)
    if s.shape[0] != 4 or a.shape != s.shape[:2] or (a < 0).any():
        raise ValueError("expected [4,T,P] scores and nonnegative [4,T] areas")
    out = np.empty((3, 2, s.shape[2]), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for j, pairs in enumerate(PAIRS):
            for k, (left, right) in enumerate(pairs):
                # Subtract before accumulating. In particular a large common
                # terminal cost must not erase a small earlier difference.
                future = np.cumsum((a[left]-a[right])[::-1])[::-1]
                out[j, k] = np.einsum("t,tp->p", future, .5*(s[left]-s[right]))
    return _array(out, 3)


def _dot(x, y):
    return np.einsum("...p,...p->...", x, y)


def _terms(h):
    left, right = h[:, :, 0], h[:, :, 1]
    p = .5*(left+right)
    # Randomly select one of three disjoint pairings. U integrates out this
    # choice exactly. R is its conditional variance, hence a divisor of 3.
    u = p[:, 0]+((p[:, 1]-p[:, 0])+(p[:, 2]-p[:, 0]))/3
    residual, difference = p-u[:, None, :], left-right
    hh, disjoint = _dot(h, h), _dot(left, right)
    local = dict(self_norm2=hh.mean((1, 2)), same_dot=disjoint.mean(1), u_norm2=_dot(u, u),
                 W=.5*_dot(difference, difference).mean(1), R=_dot(residual, residual).mean(1))
    # Compute differences directly for precision when every system has a
    # large common component. No [n,n,P] array or resampled gradient tensors.
    off = np.einsum("ip,jp->ij", u, u)
    np.fill_diagonal(off, 0.)
    dist = np.zeros_like(off)
    for i in range(1, len(u)):
        d = u[:i]-u[i]
        dist[i, :i] = _dot(d, d)
    if not all(np.isfinite(x).all() for x in (*local.values(), off, dist)):
        raise ValueError("nonfinite system moments")
    return local, off, dist, hh, disjoint


def _estimates(terms, counts):
    """One row of multiplicities per resample. Distinct draw slots can repeat a system."""
    local, off, dist = terms[:3]
    m = counts.sum(1)
    den = m*(m-1)
    out = {k:np.einsum("bi,i->b", counts, x)/m for k, x in local.items()}
    cross = np.einsum("bi,bj,ij->b", counts, counts, off)
    cross += np.einsum("bi,i->b", counts*(counts-1), local["u_norm2"])
    out["cross_dot"] = cross/den
    # S^2(U) = sum_{i<j} ||U_i-U_j||^2/[m(m-1)]. This also equals
    # mean ||U||^2 - cross_dot. Use the distance form for large offsets.
    v4 = np.einsum("bi,bj,ij->b", counts, counts, dist)/den
    w, r = out["W"], out["R"]
    # same_dot estimates E||E[h|X]||^2 using disjoint pairs, cross_dot estimates
    # ||E h||^2 using different systems. Choose the less cancellation-prone
    # expression for their difference. Negative estimates are retained.
    same, other = out["same_dot"], out["cross_dot"]
    b = np.where(np.abs(same)+np.abs(other) <= v4+r+.5*w, same-other, v4+r-.5*w)
    out.update(B=b, variance_2x2=.5*(v4+r+.5*w), variance_1x4=v4, gain=r-.5*b)
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("nonfinite variance estimate")
    return out


def report(values, *, draws=10000, seed=192941):
    """Estimate trace variances for 2 systems x 2 arms and 1 system x 4 arms.

    B is the between-system variance of the conditional mean gradient. W is
    the mean within-system variance of h. R is the mean pairing variance.
    Positive gain = variance_2x2 - variance_1x4 = R - B/2 favors all six pairs.
    Intervals resample whole systems. No independence of the six pairs is assumed.
    """
    h = _array(values, 4)
    n = len(h)
    if n < 2 or h.shape[1:3] != (3, 2):
        raise ValueError("need [n,3,2,P] with >=2 independent systems")
    if type(draws) is not int or draws < 2 or type(seed) is not int or seed < 0:
        raise ValueError("draws >= 2 and a nonnegative integer seed required")
    rng = np.random.default_rng(seed)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        terms = _terms(h)
        local, off, _, hh, disjoint = terms
        weights = np.ones((1, n))
        central = {k:float(x[0]) for k, x in _estimates(terms, weights).items()}
        samples = {k:np.empty(draws) for k in central}
        for start in range(0, draws, 256):
            m = min(256, draws-start)
            ids = rng.integers(0, n, size=(m, n))
            counts = np.zeros((m, n))
            np.add.at(counts, (np.arange(m)[:, None], ids), 1.)
            for k, x in _estimates(terms, counts).items():
                samples[k][start:start+m] = x
        ci = {k:np.quantile(x, [.025, .975]).tolist() for k, x in samples.items()}
        deleted = _estimates(terms, weights-np.eye(n)) if n > 2 else None
        ranges = {k:[float(x.min()), float(x.max())] for k, x in deleted.items()} if deleted else None
        systems = []
        for i in range(n):
            raw = {k:float(v[i]) for k, v in local.items()}
            systems.append(dict(position=i, **raw, h_norm2=hh[i].tolist(),
                                disjoint_dots=disjoint[i].tolist(),
                                cross_dot=float(off[i].sum()/(n-1)),
                                delete={k:float(x[i]) for k, x in deleted.items()} if deleted else None))
        shares = {k:(np.abs(x)/np.abs(x).sum()).tolist() if x.any() else None for k, x in local.items()}
    return dict(systems=n, parameters=h.shape[-1], draws=draws, seed=seed, **central, ci95=ci,
                leave_one=ranges, per_system=systems, absolute_shares=shares,
                notes=["One frozen policy, iid external systems and four conditionally iid arms per system.",
                       "Raw gradients only. Equal episode counts need not imply equal compute or system coverage.",
                       "Positive gain favors 1x4. Negative B or cross_dot is possible at finite sample size.",
                       "Positions are zero-based. self_norm2 averages the six uncentered squared pair norms.",
                       "same_dot uses disjoint pairs. cross_dot excludes self slots, including in resamples.",
                       "95% percentile intervals resample whole systems with replacement. At n=2 deletion is undefined.",
                       "No inference about normalized steps, future cost or final reliability."])
