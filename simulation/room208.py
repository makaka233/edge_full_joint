"""Offline, tape-conditional opportunity diagnostics. No decisions or future policy inputs.

All reported floors relax competition and joint placement unless specified.
The whole-service floor requires a single host holding all stages. The staged
floor permits any individually feasible stage and does not assume that all
of a path's replicas can coexist. Neither proves a realizable deployment.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ALPHAS = (0., .25, .5, .75, .9, 1.)


def _window_cpu(t, service, off, day, window):
    """Smallest window-peak CPU consistent with the saved all-frame solo cost.

    Write z_i = size*(eps_i-.85)*day_i. Their sum is known from the trace,
    and 0 <= z_i <= .3*size*day_i. The extra cost in a shorter interval is
    linear in z_i with slope (window_i-day_i)/day_i. Filling the least
    expensive increments first solves this single-equality LP exactly.
    """
    size = t[:, 15]
    value = t[:, 8]-t[:, 3]
    for s, (l, u) in enumerate(zip(off, off[1:])):
        use = service == s
        if not use.any() or np.array_equal(day[l:u], window[l:u]):
            continue
        x = size[use]
        diff = window[l:u]-day[l:u]
        slope = diff/day[l:u]
        residual = np.maximum(0., value[use]-.85*x*day[l:u].sum())
        increment = .85*x*diff.sum()
        for i in np.argsort(slope):
            take = np.minimum(residual, .30*x*day[l+i])
            increment += slope[i]*take
            residual -= take
        value[use] += increment
    return value


def _weights(size, source, n, bins):
    """Weights on the two size endpoints bracketing each request, grouped by AP.

    Minimum path cost is a minimum of affine functions of positive size, hence
    concave. Chords lower-bound the actual minimum. Solving at the mean size
    instead would give an upper bound and invalidate this diagnostic.
    """
    lo, hi = size.min(), size.max()
    if lo == hi:
        return np.array([lo]), np.bincount(source, minlength=n)[None, :]
    grid = np.linspace(lo, hi, bins+1)
    z = np.clip((size-lo)/(hi-lo)*bins, 0., bins)
    k = np.minimum(z.astype(int), bins-1)
    w = np.zeros((bins+1, n))
    np.add.at(w, (k, source), 1-(z-k))
    np.add.at(w, (k+1, source), z-k)
    return grid, w


def _paths(grid, counts, inv, prop, inbound, middle, fit, delta):
    """Minimum wire alone, then minimum ((1-alpha)*wire + CPU excess) per alpha.

    Current ingress payload is known. Every intermediate multiplier is >= .8.
    The peak capacity of the tightest traversed resource bounds a fluid rate.
    Propagation is per remote transfer, independent of payload.
    """
    size = grid[:, None, None]
    wire_weight = np.array([1., *(1-a for a in ALPHAS)])[:, None, None, None]
    cpu_weight = np.array([0., *([.85]*len(ALPHAS))])[:, None]
    def layer(i):
        charge = cpu_weight*delta[i]
        return np.where(fit[i], charge, np.inf)[:, None, :]*grid[None, :, None]
    tail = layer(-1)
    for i in range(len(middle)-1, -1, -1):
        travel = prop + (.8*middle[i])*size*inv
        tail = layer(i)+(wire_weight*travel+tail[:, :, None, :]).min(axis=-1)
    entry = prop + inbound*size*inv
    best = (wire_weight*entry+tail[:, :, None, :]).min(axis=-1)
    return (best*counts).sum(axis=(1, 2))


def _shared(w, floors, end, fit, minimum, biz, mass, excess):
    """Price the shared CPU supply, leaving placement and routing unrestricted.

    For any prices p[j] in [1/peak[j],2/peak[j]], one second of occupied
    CPU time costs at least the priced work minus (p[j]*cpu[t,j]-1)_+.
    Charge the latter only once per host and second across concurrent jobs.
    The stage price increment d[i] above its individual minimum m[i] is
    min_j p[j]*work[i,j]-m[i]. Each stage has >= .85*size workload. Remaining
    realized solo seconds in a service pay at least min_i d[i]/m[i] extra.

    Integrate up to end + 2*max(floor) with the engine's final frame frozen.
    Any request finishing later already exceeds twice its solo floor, hence
    exceeds its entire priced charge, even with no capacity debit. This guard
    is a proof device, never a cutoff or a bound on actual settlement time.
    This bounds J alone. A request finishing late due entirely to a long
    transfer does not establish any additional lower bound on J-W.
    """
    frames = int(np.ceil(end/300))
    supply = w['cpu'][:frames]
    peak = supply.max(0)
    extra = 2*float(floors.max())
    seconds = np.full(frames, 300.)
    seconds[-1] = end-300*(frames-1)+extra
    stages, n = fit.shape
    b = len(mass)
    # Variables p, d, service excess ratios, and frame/node debits.
    i, j = np.nonzero(fit)
    k = np.arange(stages)
    r = np.arange(supply.size)
    rows = np.arange(len(i)+stages+len(r))
    cols1 = np.r_[j, n+stages+biz, r % n]
    cols2 = np.r_[n+i, n+k, n+stages+b+r]
    values = np.r_[-w['work'][i,j], minimum, supply.ravel(),
                   np.ones(len(i)), -np.ones(stages+len(r))]
    obj = np.r_[np.zeros(n), -.85*mass[biz], -excess, np.repeat(seconds,n)]
    matrix = coo_matrix((values, (np.tile(rows,2), np.r_[cols1,cols2])),
                        shape=(len(rows),len(obj))).tocsc()
    result = linprog(obj, A_ub=matrix, b_ub=np.r_[-minimum[i], np.zeros(stages), np.ones(len(r))],
                     bounds=list(zip(1/peak,2/peak))+[(0.,None)]*(len(obj)-n), method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    # Every such price gives a valid inequality. Re-evaluate it directly,
    # independently of the LP objective and primal feasibility tolerance.
    price = np.clip(result.x[:n], 1/peak, 2/peak)
    inc = np.where(fit, w['work']*price, np.inf).min(1)-minimum
    ratio = np.minimum.reduceat(inc/minimum, w['offset'][:-1])
    charge = .85*(mass[biz] @ inc) + excess @ ratio
    debit = seconds @ np.maximum(supply*price-1., 0.).sum(1)
    return dict(floor_ms=float((floors.sum()+max(0.,charge-debit))*1000/len(floors)),
                price_increment_s=float(charge), debit_s=float(debit), guard_s=extra)


def analyze(w, raw, end=None, *, bins=8):
    """Evaluate a complete request trace. Optional end is the arrival horizon in seconds.

    With end supplied, CPU and wire peaks use only executed supply frames.
    All later completions use the final executed frame in the simulator.
    CPU opportunity is a difference of ideal solo CPU times, with simultaneous
    peak supply and no sharing. It cannot upper-bound the actual deployment
    benefit under contention. A missing complete-service site gives None for
    the whole comparison, without discarding that service from staged totals.
    """
    t = np.asarray(raw)
    if (t.ndim != 2 or not len(t) or t.shape[1] != 16 or not np.isfinite(t).all()
            or not np.array_equal(np.sort(t[:,0]), np.arange(len(t)))
            or np.any(t[:,2:7] < 0) or np.any(t[:,15] <= 0)
            or np.max(np.abs(t[:,7]-t[:,2]-t[:,3:7].sum(1))) > 2e-8):
        raise ValueError('invalid request records')
    if not isinstance(bins, int) or bins < 1:
        raise ValueError('positive number of intervals required')
    if end is not None and not t[:,2].max() < end <= 300*min(len(w['cpu']), len(w['bw'])):
        raise ValueError('invalid arrival horizon')
    off = w['offset']
    b, n = len(off)-1, len(w['ram'])
    service, source = t[:,1].astype(int), t[:,14].astype(int)
    if not (np.all((t[:,1] == service) & (0 <= service) & (service < b)) and
            np.all((t[:,14] == source) & (0 <= source) & (source < n))):
        raise ValueError('invalid service or source')
    biz = np.repeat(np.arange(b), np.diff(off))
    fit = ((w['r'][:,None] <= w['ram']+1.e-9) & (w['s'][:,None] <= w['ssd']+1.e-9))
    day = np.where(fit, w['work']/w['cpu'].max(0), np.inf).min(1)
    if not np.isfinite(day).all() or np.any(day <= 0):
        raise ValueError('unservable stage or nonpositive work')
    size = t[:,15]
    nominal = size*np.add.reduceat(day, off[:-1])[service]
    realized = t[:,8]-t[:,3]
    if np.any((realized < .85*nominal-2e-10) | (realized > 1.15*nominal+2e-10)
              | (realized > t[:,5]+2e-8)):
        raise ValueError('inconsistent offline floor')
    frames = None if end is None else int(np.ceil(end/300))
    solo = w['work']/w['cpu'][:frames].max(0)
    minimum = np.where(fit, solo, np.inf).min(1)
    adjusted = _window_cpu(t, service, off, day, minimum)
    if np.any(adjusted > t[:,5]+2e-8):
        raise ValueError('window floor exceeds observed CPU')
    mass = np.bincount(service, size, minlength=b)
    basis = .85*size*np.add.reduceat(minimum, off[:-1])[service]
    excess = np.bincount(service, np.maximum(0., adjusted-basis), minlength=b)
    delta = solo-minimum[:,None]
    inv = (w['routes']/w['bw'][:frames].max(0)).max(2)
    rows, missing = [], []
    staged = np.zeros(1+len(ALPHAS))
    whole = np.zeros_like(staged)
    gap = 0.
    for s, (l, u) in enumerate(zip(off, off[1:])):
        use = service == s
        if not use.any():
            continue
        grid, counts = _weights(size[use], source[use], n, bins)
        args = grid, counts, inv, w['prop'], w['inputs'][s]
        cost = _paths(*args, w['data'][l:u-1], fit[l:u], delta[l:u])
        staged += cost
        eligible = ((w['r'][l:u].sum() <= w['ram']+1e-9) &
                    (w['s'][l:u].sum() <= w['ssd']+1e-9))
        unit_gap = None
        if eligible.any():
            diff = delta[l:u].sum(0)
            unit_gap = float(diff[eligible].min())
            gap += mass[s]*unit_gap
            whole += _paths(*args, (), eligible[None,:], diff[None,:])
        else:
            missing.append(s)
        rows.append(dict(service=s, q=int(use.sum()), size_sum=float(mass[s]),
                         whole_sites=int(eligible.sum()), stage_s_per_size=float(minimum[l:u].sum()),
                         nominal_saving_s_per_size=unit_gap))
    scale = 1000./len(t)
    floors = adjusted+t[:,3]
    floor = float(floors.sum())
    observed = (t[:,7]-t[:,2]).sum()-np.asarray(ALPHAS)*(t[:,4]+t[:,6]).sum()
    if np.any(floor+staged[1:] > observed+2.e-8*len(t)):
        raise ValueError('path floor exceeds observed delay')
    shared = None if end is None else _shared(w,floors,end,fit,minimum,biz,mass,excess)
    if shared and shared['floor_ms'] > (t[:,7]-t[:,2]).mean()*1000+2.e-5:
        raise ValueError('shared CPU floor exceeds observed delay')
    return dict(q=len(t), services=rows, missing_whole_services=missing,
                upload_ms=float(t[:,3].mean()*1000),
                all_frame_cpu_floor_ms=float(realized.mean()*1000),
                stage_cpu_floor_ms=float(adjusted.mean()*1000),
                nominal_solo_saving_ms=None if missing else float(gap*scale),
                solo_saving_interval_ms=None if missing else [.85*gap*scale,1.15*gap*scale],
                stage_wire_floor_ms=float(staged[0]*scale),
                whole_wire_floor_ms=None if missing else float(whole[0]*scale),
                stage_path_floor_ms=float((floor+staged[1])*scale),
                whole_path_floor_ms=None if missing else float((floor+whole[1])*scale),
                stage_j_minus_alpha_w_ms={str(a):float((floor+c)*scale)
                                          for a,c in zip(ALPHAS,staged[1:])},
                shared_cpu=shared,
                lower_ms=max(float((floor+staged[1])*scale),shared['floor_ms'] if shared else 0.))


def aggregate(reports):
    """Apply the minimum wire fraction only to the full request population.

    If sum W >= .15 sum T, then (1-.15 alpha) sum T >= sum(T-alpha W).
    One common alpha is required across all systems. The shared CPU guard
    certifies total time only and is compared separately without rescaling.
    """
    reports = list(reports)
    if not reports or any(r['q'] <= 0 for r in reports):
        raise ValueError('empty report or request population')
    q = sum(r['q'] for r in reports)
    pooled = {str(a):sum(r['q']*r['stage_j_minus_alpha_w_ms'][str(a)] for r in reports)/q
              for a in ALPHAS}
    if not all(np.isfinite(v) and v >= 0. for v in pooled.values()):
        raise ValueError('invalid path lower bound')
    conditional = {str(a):pooled[str(a)]/(1-.15*a) for a in ALPHAS}
    key = max(conditional, key=conditional.get)
    shared = None
    if all(r.get('shared_cpu') is not None for r in reports):
        shared = sum(r['q']*r['shared_cpu']['floor_ms'] for r in reports)/q
    return dict(q=q, stage_j_minus_alpha_w_ms=pooled, conditional_bounds_ms=conditional,
                best_bound_ms=conditional[key], best_alpha=float(key),
                shared_cpu_floor_ms=shared, lower_ms=max(conditional[key], shared or 0.))
