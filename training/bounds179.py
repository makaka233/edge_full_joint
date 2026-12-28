"""Frozen REBUILD179 lower bounds and recovery after one real random deployment.

Only the evaluation stream is read. No trajectory or lower bound enters training.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from time import monotonic

import numpy as np

from training.assess179 import PANELS, checkpoint, policy
from training.flow179 import ROOT, World, quantiles
from training.run179 import ORDER, clock, digest, prev_phys, read, rng, verify_accounting, write


WARM_SEEDS = tuple(range(179960, 179966))
FROZEN = ('L1', 'G1', 'S1', 'P1', '178003')
# virtual_queue.hpp take_due allows completion within 1e-8 seconds OR
# 1e-8 units of work. All capacities here exceed one unit/s. Allow an
# additional numerical margin per visit for the simulator's floating clock.
VISIT_MARGIN = 1.e-7


def route_tables(s):
    """Serial store-and-forward. There is no return hop after the last CPU."""
    bandwidth = s['links'][:, 2]
    routes = s['routes']
    if np.any(bandwidth < 1.) or not np.isin(routes, [0., 1.]).all():
        raise ValueError('invalid physical route table')
    return routes @ (1./bandwidth), routes.sum(-1)


def relaxed(stages, nodes, cpu, tables):
    """Minimum downstream residence K[origin,service] with unlimited replicas.

    Each stage may choose any individually feasible host. All CPU and wired
    rates are upper bounds, all arrivals keep their original work and input.
    The suffix carries the chosen destination to the next stage as its source.
    """
    travel, hops = tables
    if (not all(np.isfinite(x).all() for x in (stages, nodes, cpu, travel, hops))
            or np.any(cpu < 1.) or np.any(stages[:, 3:5] <= 0)):
        raise ValueError('invalid resource frame')
    k = np.zeros((len(cpu), 8))
    access = np.zeros(8)
    for service in range(8):
        chain = stages[stages[:, 0] == service]
        if (not len(chain) or not np.all(chain[:, 2] == len(chain))
                or not np.array_equal(chain[:, 1], np.arange(len(chain)))):
            raise ValueError('stage ordering')
        access[service] = max(0., chain[0, 4]/300. - VISIT_MARGIN)
        for stage in chain[::-1]:
            feasible = (nodes[:, 1:3] >= stage[6:8]).all(1)
            if not np.any(feasible):
                raise ValueError('unplaceable stage')
            compute = np.maximum(0., stage[3]/cpu - VISIT_MARGIN)
            wire = np.maximum(0., travel*stage[4] - VISIT_MARGIN*hops)
            continuation = np.where(feasible, compute + k[:, service], np.inf)
            k[:, service] = (wire + continuation[None, :]).min(1)
    return k, access


def history_counts(history, valid, expected):
    """The next observation's newest eight bins are the previous period."""
    raw = history[:8]*900.
    rounded = np.rint(raw)
    if (not np.all(valid[:8]) or not np.allclose(raw, rounded, rtol=0., atol=1.e-7)
            or np.any(rounded < 0) or int(rounded.sum()) != expected):
        raise ValueError('incomplete history or mismatched arrival totals')
    counts = rounded.astype(np.int64)
    return counts[1:].sum(0), counts[0]


def final_counts(first_dispatches, known, expected):
    """No next observation at horizon. Undispatched users are still on access.

    At each (origin, service) all first-stage dispatches through the final
    ordinary boundary belong to scored requests. Subtracting all earlier
    arrivals and clipping at zero leaves a lower bound on final arrivals.
    """
    certain = np.maximum(first_dispatches - known, 0)
    residual = expected - int(certain.sum())
    if residual < 0:
        raise ArithmeticError('too many first-stage dispatches')
    return certain, residual


def _rows(case, folder):
    rows = [json.loads(line) for line in (folder/case['log']).read_text('utf8').splitlines()]
    if (len(rows) != case['periods'] or case['arrived'] != case['completed']
            or case['arrived'] != rows[-1]['arrived'] or rows[-1]['pending']
            or any(r['index'] != i or r['seed'] != case['seed'] for i, r in enumerate(rows))):
        raise ValueError('incomplete evaluation')
    for key in ('access_s', 'request_s'):
        np.testing.assert_allclose(math.fsum(r[key] for r in rows), case[key], rtol=1.e-9)
    return rows


def bound_case(case, folder, tables):
    """One complete external stream, including arrivals which cross boundaries.

    For bins ending >=900 s before the next frame, T=900 and current CPU rates
    suffice for requests with delay D<T. In the last bin use T=7200 and the
    per-node maximum across the two possible frames. The last frame is fixed
    through settlement. For D>=T, D>=max(T,A), A being actual access time.
    With rho=max K/T <=1 this implies D >= K + (1-rho)A in BOTH cases.
    The access queue has exogenous input, no downstream feedback and no drops.
    Also D>=K+input/300 (up to tolerance) if that sum is <=T. We report both
    bounds, and use their maximum on the complete stream only.
    """
    rows = _rows(case, folder)
    first = np.zeros((32, 8), dtype=np.int64)
    known = np.zeros_like(first)
    frames = []
    count = 0
    for i, row in enumerate(rows):
        with np.load(folder/row['trace'], allow_pickle=False) as trace:
            stages = trace['stages']
            nodes = trace['nodes']
            od = trace['od'][stages[:, 1] == 0].sum(2).T
            if (int(trace['fingerprint'][0]) != row['input_hash']
                    or not np.array_equal(od, np.rint(od)) or np.any(od < 0)
                    or not np.array_equal(stages[stages[:, 1] == 0, 0], np.arange(8))):
                raise ValueError('inconsistent physical trace')
            np.testing.assert_allclose(trace['dwell'][2992:].sum(), row['access_s'])
            first += od.astype(np.int64)
            if i:
                previous = frames[-1]
                early, last = history_counts(trace['history'], trace['valid'], previous['n'])
                previous.update(early=early, last=last)
                known += early + last
                np.testing.assert_array_equal(nodes[:, 1:3], previous['nodes'][:, 1:3])
            frames.append(dict(stages=stages, nodes=nodes, n=row['arrived']-count))
            count = row['arrived']
    certain, residual = final_counts(first, known, frames[-1]['n'])
    if residual > rows[-1]['boundary_pending']:
        raise ArithmeticError('unassigned arrivals exceed boundary inventory')
    frames[-1].update(early=certain, last=np.zeros_like(certain))

    details = []
    rho = 0.
    for i, f in enumerate(frames):
        cap = f['nodes'][:, 0]
        terminal = i == len(frames)-1
        ahead = cap if terminal else np.maximum(cap, frames[i+1]['nodes'][:, 0])
        downstream = access = 0.
        for key, cpu, span in (('early', cap, 900.), ('last', ahead, 7200.)):
            n = f[key]
            if not n.any() and not (terminal and key == 'early'):
                continue
            k, a = relaxed(f['stages'], f['nodes'], cpu, tables)
            if not terminal:
                if np.max(k+a) > span:
                    raise ArithmeticError('service baseline exceeds frame guarantee')
                rho = max(rho, float(k.max()/span))
            downstream += float((n*k).sum())
            access += float((n*a).sum())
            if terminal:
                # Independent minima remain valid without assuming that their
                # minimizers have the same service identity.
                downstream += residual*float(k.min())
                access += residual*float(a.min())
        details.append(dict(index=i, n=f['n'], downstream_s=downstream,
                            access_service_s=access, input_hash=rows[i]['input_hash']))
    ksum = math.fsum(x['downstream_s'] for x in details)
    amin = math.fsum(x['access_service_s'] for x in details)
    physical = ksum + amin
    observed = ksum + (1.-rho)*case['access_s']
    lower = max(physical, observed)
    if not 0 < lower <= case['request_s']:
        raise ArithmeticError('invalid lower bound')
    return dict(seed=case['seed'], arrived=count, unknown_final=residual,
                downstream_s=ksum, rho=rho, access_s=case['access_s'],
                service_bound_s=physical, observed_access_bound_s=observed,
                lower_s=lower, lower_mean_s=lower/count, actual_s=case['request_s'],
                gap_upper_s=(case['request_s']-lower)/count, periods=details)


def main_bounds(dll, source):
    base = ROOT/f'main_{source}'
    with World(dll, PANELS['main'][0][0], 1) as env:
        tables = route_tables(env.observe())
    bounds = []
    for seed, scenario, periods in PANELS['main']:
        case = read(base/f'case_0096_{seed}.json')
        if (case['source'], case['step'], case['seed'], case['scenario'], case['periods']) != (
                source, 96, seed, scenario, periods):
            raise ValueError('main panel provenance mismatch')
        bounds.append(bound_case(case, base, tables))
    n = sum(b['arrived'] for b in bounds)
    floor = sum(b['lower_s'] for b in bounds)/n
    comparisons = {}
    missing = []
    for actor in (*ORDER, '178003'):
        folder = ROOT/f'main_{actor}'
        paths = [folder/f"case_0096_{b['seed']}.json" for b in bounds]
        if not all(p.is_file() for p in paths):
            missing.append(actor)
            continue
        totals = []
        for b, path in zip(bounds, paths):
            row = read(path)
            if (row['source'] != actor or row['step'] != 96 or row['scenario'] != 'base'
                    or row['seed'] != b['seed'] or row['arrived'] != b['arrived']
                    or [r['input_hash'] for r in _rows(row, folder)] !=
                       [r['input_hash'] for r in b['periods']]):
                raise ValueError('unpaired main panel')
            np.testing.assert_allclose(row['access_s'], b['access_s'], rtol=1.e-8, atol=1.e-4)
            if row['request_s'] < b['lower_s']:
                raise ArithmeticError('panel violates lower bound')
            totals.append(row['request_s'])
        actual = math.fsum(totals)/n
        comparisons[actor] = dict(mean_s=actual, gap_upper_s=actual-floor)
    return dict(source=source, cases=bounds, arrived=n, lower_mean_s=floor,
                service_lower_mean_s=sum(b['service_bound_s'] for b in bounds)/n,
                comparisons=comparisons, incomplete_main=missing, visit_margin_s=VISIT_MARGIN,
                limitation='Relaxed path bound. Gaps are upper limits on improvement, '
                           'not attainable gains. Ignores simultaneous capacity use, '
                           'CPU/link sharing, the fixed dispatcher and information limits.')


def _action(a):
    return {key: a[key] for key in ('x', 'z', 'actions', 'logp', 'logz')}


def origin(folder, dll, seed, initial, horizon=9):
    """Exactly one step-0 sample. Never resample on the basis of backlog size."""
    file = folder/f'origin_{seed}.json'
    if file.exists():
        return read(file)
    start = monotonic()
    state = folder/f'origin_{seed}.bin'
    tape = folder/f'origin_{seed}.npz'
    draw = rng(seed, 80, 0)
    with World(dll, seed, 1+horizon) as live:
        a = initial.draw(live.observe(), draw)
        y = live.step(a['x'])
        if y['done'] or y['tail'] or y['pending'] != y['boundary_pending']:
            raise RuntimeError('premature settlement')
        live.save(state)
        np.savez_compressed(tape, **_action(a), **prev_phys(y))
        rec = dict(seed=seed, draw=draw, state=state.name, tape=tape.name,
                   fp=list(map(int, live.fingerprint())), start=live.metrics(),
                   copies=int(a['x'].sum()), cost_s=y['cost'], seconds=monotonic()-start,
                   files={p.name:digest(p) for p in (state, state.with_suffix('.bin.demand'), tape)})
    write(file, rec)
    return rec


def _record(env, y, draw, a, path, inference):
    fp = np.asarray(env.fingerprint(), dtype=np.uint64)
    d = y['dwell']
    np.savez_compressed(path, **_action(a), fingerprint=fp, dwell=d,
                        boundary_dwell=y['boundary_dwell'])
    return dict(draw=draw, trace=path.name, input_hash=int(fp[0]), arrived=int(y['arrived']),
                boundary_pending=int(y['boundary_pending']), copies=int(a['x'].sum()),
                forced=bool(a.get('forced', a['logp'][-1] == 0.)), inference_s=inference,
                cpu_s=float(d[:704].sum()), wire_s=float(d[704:2992].sum()),
                access_s=float(d[2992:].sum()), cost=y['cost'], done=bool(y['done']),
                tail_s=y['tail'])


def _score(start, rows, env, old_hist):
    """Count warm owners exactly once and remove all pre-origin completions."""
    end = env.metrics()
    new, error = verify_accounting(start, end, [{'y':row} for row in rows])
    n = start['pending'] + new
    hist = Counter(env.latencies()['histogram'])
    hist.subtract(old_hist)
    if min(hist.values()) < 0 or sum(hist.values()) != n:
        raise ArithmeticError('unbalanced recovery histogram')
    totals = {k:math.fsum(r[k] for r in rows)
              for k in ('cpu_s', 'wire_s', 'access_s', 'cost', 'tail_s', 'inference_s')}
    residual = totals.pop('cost')
    np.testing.assert_allclose(residual, totals['cpu_s']+totals['wire_s']+totals['access_s'],
                               atol=1.e-4, rtol=3.e-8)
    boundary = [r['boundary_pending'] for r in rows]
    # Recovery is an observed boundary metric, not the settlement-side pending=0.
    severe = [t for t, backlog in enumerate(boundary, 1) if backlog > 10000]
    stable = max(severe, default=0)+1
    return dict(periods=len(rows), new=new, owners=n, initial_pending=start['pending'],
                initial_age_s=start['age'], max_conservation_error_s=error, end=end,
                residual_s=residual, residual_mean_s=residual/n,
                cohort_e2e_s=residual+start['age'], cohort_mean_s=(residual+start['age'])/n,
                whole_stream_mean_s=end['delay']/end['arrived'],
                peak=max(boundary), last_boundary=boundary[-1], pending_10k=len(severe),
                first_sustained_le10k=stable if stable <= len(rows) else None,
                forced=sum(r['forced'] for r in rows), rows=rows,
                histogram=dict(+hist), **quantiles(+hist), **totals)


def recover(folder, dll, initial, source, actor, short=3, horizon=9):
    """Run the common prefix once. Fork before its last shared decision executes."""
    seed = initial['seed']
    stem = f'recovery_{seed}_{source}'
    file = folder/(stem+'.json')
    if file.exists():
        return read(file)
    t0 = monotonic()
    start = initial['start']
    if not 0 < short < horizon or start['periods'] != 1+horizon:
        raise ValueError('invalid recovery horizon')
    rows = []
    with np.load(folder/initial['tape'], allow_pickle=False) as tape:
        prev = prev_phys(tape)
    with World.load(dll, folder/initial['state']) as live:
        if live.metrics() != start:
            raise ArithmeticError('recovery origin changed')
        old_hist = live.latencies()['histogram']
        for i in range(1, horizon+1):
            draw = rng(seed, 80, i)
            state = live.observe()
            now = monotonic()
            a = actor.draw(state, draw, prev)
            inference = monotonic()-now
            if i == short:
                with live.fork(periods=1+short) as branch:
                    y3 = branch.step(a['x'])
                    r3 = _record(branch, y3, draw, a, folder/(stem+'_settled.npz'), inference)
                    early = _score(start, rows+[r3], branch, old_hist)
                if live.metrics()['t'] != short:
                    raise RuntimeError('scoring branch modified its parent')
            y = live.step(a['x'])
            row = _record(live, y, draw, a, folder/f'{stem}_{i:02}.npz', inference)
            if i == short:
                for key in ('od', 'boundary_dwell', 'served', 'bins', 'interference', 'columns'):
                    np.testing.assert_array_equal(y3[key], y[key])
                for key in ('input_hash', 'arrived', 'boundary_pending'):
                    if row[key] != r3[key]:
                        raise ArithmeticError('unpaired score branch')
                np.testing.assert_allclose(y3['cost'], y['cost'] + y3['tail'],
                                           rtol=3.e-8, atol=1.e-4)
            rows.append(row)
            prev = prev_phys(y)
        full = _score(start, rows, live, old_hist)
    result = dict(seed=seed, source=source, initial=initial, seconds=monotonic()-t0,
                  horizons={str(short):early, str(horizon):full})
    write(file, result)
    return result


def pooled(cases):
    hist = Counter()
    for c in cases:
        hist.update(c['histogram'])
    keys = ('owners', 'new', 'initial_pending', 'initial_age_s', 'periods', 'residual_s',
            'cohort_e2e_s', 'forced', 'pending_10k', 'cpu_s', 'wire_s', 'access_s',
            'tail_s', 'inference_s')
    t = {k:sum(c[k] for c in cases) for k in keys}
    if t['owners'] != sum(hist.values()):
        raise ArithmeticError('pooled request count')
    return dict(**t, **quantiles(hist), residual_mean_s=t['residual_s']/t['owners'],
                cohort_mean_s=t['cohort_e2e_s']/t['owners'],
                peak=max(c['peak'] for c in cases),
                last_boundary_peak=max(c['last_boundary'] for c in cases),
                any_10k=sum(c['pending_10k'] > 0 for c in cases),
                conservation_max_s=max(c['max_conservation_error_s'] for c in cases))


def execute(args, dll, folder, sha):
    """Resume at completed seed-policy boundaries. No partial result is scored."""
    start = monotonic()
    manifest = folder/'recovery_plan.json'
    key = dict(initial=digest(checkpoint('P1', 0)),
               policies={s:digest(checkpoint(s, 96)) for s in FROZEN},
               main_run=digest(ROOT/'main_P1'/'run.json'), seeds=list(WARM_SEEDS),
               horizons=[3, 9], rng_domain=80)
    if args.source != 'P1' or read(ROOT/'main_P1'/'run.json')['key']['dll'] != digest(dll):
        raise ValueError('incompatible main evaluation')
    if manifest.is_file():
        if key != read(manifest)['key']:
            raise ValueError('changed weights, seeds or main evaluation')
    else:
        write(manifest, dict(key=key, commit=sha, start=clock()))
    bounds = main_bounds(dll, args.source)
    write(folder/'bounds.json', bounds)
    print(json.dumps(dict(panel='bounds', lower_mean_s=bounds['lower_mean_s'],
                          comparisons=bounds['comparisons'])), flush=True)
    initial = policy('P1', 0)
    actors = {s:policy(s, 96) for s in FROZEN}

    def one(seed):
        warm = origin(folder, dll, seed, initial)
        for name, expected in warm['files'].items():
            if digest(folder/name) != expected:
                raise ValueError('modified warm state')
        out = {}
        external = None
        for s, actor in actors.items():
            result = recover(folder, dll, warm, s, actor)
            if result['initial'] != warm or result['source'] != s:
                raise ValueError('recovery origin mismatch')
            h = result['horizons']
            arrivals = [(r['input_hash'], r['arrived']) for r in h['9']['rows']]
            if external is not None and arrivals != external:
                raise ValueError('different recovery streams')
            external = arrivals
            out[s] = h
            print(json.dumps(dict(panel='bounds', seed=seed, source=s,
                                  initial_pending=warm['start']['pending'],
                                  mean_s=[c['cohort_mean_s'] for c in h.values()],
                                  peak=h['9']['peak'])), flush=True)
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(one, WARM_SEEDS))
    aggregate = {s:{h:pooled([r[s][h] for r in records]) for h in ('3', '9')} for s in FROZEN}
    write(folder/'summary.json', dict(complete=True, commit=sha, end=clock(),
          seconds=monotonic()-start, bounds='bounds.json', lower_mean_s=bounds['lower_mean_s'],
          comparisons=bounds['comparisons'], recovery=aggregate, seeds=list(WARM_SEEDS),
          initial_pending=[r['P1']['3']['initial_pending'] for r in records],
          scopes='Each horizon includes warm unfinished owners plus new arrivals. '
                 'Residual excludes prior age. Cohort E2E includes prior age exactly once. '
                 'Horizons share their prefix. No selection on initial backlog.'))
