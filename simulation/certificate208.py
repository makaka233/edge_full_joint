"""Read-only audit of the fixed common dispatch experiment, never a policy input."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from simulation.control203 import verify
from simulation.physical205 import REQUEST_COLUMNS, summary
from simulation.review207 import occupancy, read


KINDS = ('whole', 'colocate', 'relaxed')
ARMS = tuple((k, m) for k in KINDS for m in ('eta', 'social'))
ALPHAS = (0., .5, .8, .9, .925, .95, .975)
TAPE = [0, 1, 2, 3, 14, 15]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(x, y, message):
    require(np.allclose(x, y, atol=2e-8, rtol=2e-9), message)


def clocks(raw, end):
    """Check the raw request clock, even for completions after the final arrival window."""
    require(raw.ndim == 2 and raw.shape[1] == len(REQUEST_COLUMNS) and len(raw)
            and np.isfinite(raw).all(), 'invalid trace')
    require(np.all(np.diff(raw[:, 7]) >= 0), 'completion order')
    t = raw[raw[:, 0].argsort()]
    require(np.array_equal(t[:, 0], np.arange(len(t))), 'missing or repeated request')
    require(t[0, 2] >= 0 and t[-1, 2] < end and np.all(np.diff(t[:, 2]) >= 0), 'release clock')
    elapsed = t[:, 7] - t[:, 2]
    require(np.all(t[:, 3:7] >= 0) and np.all(t[:, 5] > 0)
            and np.all(t[:, 8] > t[:, 3]) and np.all(elapsed+2e-8 >= t[:, 8]), 'delay support')
    error = float(np.max(np.abs(elapsed - t[:, 3:7].sum(axis=1))))
    require(error < 2e-8, 'delay decomposition')
    return t, elapsed, error


def _digest(x):
    return sha256(np.ascontiguousarray(x, dtype='<f8')).hexdigest()


def _audit(path, config, seed, w, kind, mode):
    folder = path / f'{seed}_{kind}_{mode}'
    end = config['horizon']
    report = read(folder)
    ideal = kind == 'relaxed'
    require((report['sha'], report['seed'], report['kind'], report['mode'], report['horizon'],
             report['relaxation'], report['eligibility']) ==
            (config['sha'], seed, kind, mode, end, ideal, 'diagnostic only' if ideal else 'legal'),
            'cell provenance')
    with np.load(folder / 'account.npz') as account:
        rec = dict(account)
    raw = np.load(folder / 'requests.npy')
    t, elapsed, error = clocks(raw, end)
    meta = summary(rec, end, w)['meta']
    require(meta['ideal'] == ideal and meta['social'] == (mode == 'social')
            and meta['deployments'] == 1, 'wrong engine mode or redeployment')
    target = rec['target']
    if ideal:
        require(np.all(target == 1), 'invalid relaxation')
    else:
        verify(w, target)
        require(np.array_equal(target, target[w['offset'][w['biz']]]), 'incomplete service copy')
    target_hash = sha256(target.astype(np.uint8).tobytes()).hexdigest()
    require(report['target_sha'] == target_hash, 'target mismatch')
    tape = _digest(t[:, TAPE])
    floor = _digest(t[:, 8])
    require(report['tape'] == tape and report['request_audit']['floor_sha256'] == floor,
            'request digest mismatch')
    q = len(t)
    require(q == report['all_requests'] == rec['seen'].sum(), 'request count')
    same(meta['area'], elapsed.sum(), 'integrated outstanding requests')
    same(meta['last_request_s'], t[:, 7].max(), 'last completion')
    same(meta['time'], max(float(end), t[:, 7].max()), 'physical clock')
    same(-report['raw_reward'], elapsed.sum(), 'reward')
    same(report['delay_ms'], elapsed.mean()*1000, 'request mean')
    # Reconstruct intrinsic work from each independent realization, comparing
    # the offline floor with the work actually executed across the fleet.
    peak = np.max(w['speed'] * w['cpu'])
    same((t[:, 8]-t[:, 3]).sum()*peak, rec['offered'] @ w['speed'], 'intrinsic work')
    b, src = t[:, 1].astype(int), t[:, 14].astype(int)
    require(np.all((b == t[:, 1]) & (b >= 0) & (b < len(w['inputs']))) and
            np.all((src == t[:, 14]) & (src >= 0) & (src < len(w['ram']))), 'access or service')
    census = np.zeros_like(rec['seen'])
    np.add.at(census, (src, b), 1)
    require(np.array_equal(census, rec['seen']), 'arrival census')
    visits = np.zeros_like(rec['visits'])
    count = np.diff(w['offset'])[b]
    for pos in range(5):
        active = pos < count
        dest = t[active, 9+pos].astype(int)
        stage = w['offset'][b[active]] + pos
        require(np.all(t[~active, 9+pos] == -1) and
                np.all((dest == t[active, 9+pos]) & (dest >= 0) & (dest < target.shape[1]))
                and np.all(target[stage, dest]), 'unavailable stage or invalid path')
        if kind == 'whole':
            require(np.all(dest == t[active, 9]), 'broken whole binding')
        np.add.at(visits, (stage, dest), 1)
    require(np.array_equal(visits, rec['visits']), 'stage census')
    require(meta['stages_choices'] == (q if kind == 'whole' else count.sum()), 'action count')
    costs = np.column_stack((elapsed, t[:, 3:7]))
    for values, idx in zip(costs.T, (2, 3, 19, 4, 20)):
        same(np.bincount(b, weights=values, minlength=len(w['inputs'])), rec['stats'][:, idx],
             'cost by service')
    return t, costs.sum(0), dict(tape=tape, floor=floor, target=target_hash,
                                 rng=[meta['hash_hi'], meta['hash_lo']], error_s=error,
                                 drain_s=meta['time']-end)


def _means(costs, q):
    J, up, first, cpu, middle = (float(v) for v in costs*(1000./q))
    return dict(J=J, upload=up, ingress=first, cpu=cpu, middle=middle, wire=first+middle,
                wire_fraction=(first+middle)/J)


def limits(lower_s, q, whole_ms, colocate_ms):
    """Conditional certificate for this panel, independent of candidate policies.

    For *each common* alpha, occupancy gives sum(T-alpha W) >= L(alpha).
    If sum W >= .15 sum T, then (1-.15 alpha) sum T >= L(alpha).
    The wire condition is pooled, so maximize only after summing systems.
    The legal observed controls witness attainable costs. Improving either
    control can only tighten the corresponding ceiling on the candidate.
    Neither a heuristic all-sites run nor a CPU lower bound is an achievable
    upper bound for a legal deployment.
    """
    require(q > 0 and lower_s and all(0 <= a < 1 and np.isfinite(v) and v >= 0
                                    for a, v in lower_s.items()), 'invalid bound')
    bounds = {str(a): float(v*1000/q/(1-.15*a)) for a, v in lower_s.items()}
    caps = dict(whole_social=.8*whole_ms,
                colocate_social=min(.85*colocate_ms, colocate_ms-30.), absolute=400.)
    lower = max(200., max(bounds.values()))
    margins = {k: lower-u for k, u in caps.items()}
    return dict(conditional_bounds_ms=bounds, best_bound_ms=max(bounds.values()),
                admissible_lower_ms=lower, caps_ms=caps, conflict_ms=margins,
                incompatible=max(margins.values()) > 1e-5)


def certify(path: Path) -> dict:
    config = read(path, 'run.json')
    require(config['state'] == 'settled' and config['study'] == 'diagnostic'
            and config['formal_acceptance'] is False and config['request_columns'] == REQUEST_COLUMNS
            and config['horizon'] == 900 and sorted(config['seeds']) == list(range(207101, 207105))
            and sorted(map(tuple, config['arms'])) == sorted(ARMS), 'incomplete dispatch panel')
    totals = {f'{k}_{m}': np.zeros(5) for k, m in ARMS}
    lower = dict.fromkeys(ALPHAS, 0.)
    systems = []
    q = 0
    for seed in config['seeds']:
        with np.load(path / f'{seed}_world.npz') as archive:
            w = dict(archive)
        pairs, systems_costs, targets = {}, {}, {}
        reference = None
        for kind, mode in ARMS:
            key = f'{kind}_{mode}'
            t, costs, audit = _audit(path, config, seed, w, kind, mode)
            if reference is None:
                reference = t
                q += len(t)
            require(np.array_equal(t[:, TAPE+[8]], reference[:, TAPE+[8]]), 'unpaired stream')
            require(pairs.setdefault('rng', audit['rng']) == audit['rng'], 'generator mismatch')
            which = 'relaxed' if kind == 'relaxed' else 'legal'
            require(targets.setdefault(which, audit['target']) == audit['target'], 'different targets')
            totals[key] += costs
            systems_costs[key] = costs
            pairs[key] = audit
        for a in ALPHAS:
            bound = occupancy(w, reference, config['horizon'], a)
            for c in systems_costs.values():
                require(bound <= c[0]-a*(c[2]+c[4])+1e-6, 'lower bound violated')
            lower[a] += bound
        systems.append(dict(seed=seed, q=len(reference), tape=pairs['whole_eta']['tape'],
                            floor=pairs['whole_eta']['floor'], targets=targets,
                            max_clock_error_s=max(pairs[k]['error_s'] for k in systems_costs),
                            max_drain_s=max(pairs[k]['drain_s'] for k in systems_costs),
                            legal_ms={k:float(c[0]*1000/len(reference))
                                      for k,c in systems_costs.items() if not k.startswith('relaxed')}))
    legal, relaxed, changes = {}, {}, {}
    for key, costs in totals.items():
        metrics = _means(costs, q)
        logged = config['metrics'][key]
        require(logged['q'] == q and logged['relaxation'] == key.startswith('relaxed'), 'panel arm')
        for field, value in metrics.items():
            same(value, logged[field], field)
        (relaxed if key.startswith('relaxed') else legal)[key] = metrics
    for kind in ('whole', 'colocate'):
        old, new = legal[kind+'_eta'], legal[kind+'_social']
        changes[kind] = dict(saved_ms=old['J']-new['J'], saved_fraction=1-new['J']/old['J'],
                             cpu_saved_ms=old['cpu']-new['cpu'], wire_saved_ms=old['wire']-new['wire'])
    return dict(sha=config['sha'], dll=config['dll'], q=q, systems=systems,
                horizon_s=config['horizon'], formal_acceptance=False, legal=legal,
                relaxed_diagnostic_only=relaxed, changes=changes,
                scope='Fixed development requests only. No stability or population inference.',
                **limits(lower, q, legal['whole_social']['J'], legal['colocate_social']['J']))
