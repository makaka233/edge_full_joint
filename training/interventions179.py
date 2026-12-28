"""Frozen REBUILD179 probes A-D, F and paired exploration.

The first period is intervened on, the second always uses the original
policy on the resulting physical state, then the cohort settles. No result
from this panel is fed back to the policy or used to choose the probes.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from itertools import combinations, permutations
import json
import os
from time import monotonic

import numpy as np
import torch

from agents.policy179 import STOP, N
from training.assess179 import policy
from training.flow179 import World
from training.run179 import clock, digest, prev_phys, read, rng, verify_accounting, write

SCENES = range(179940, 179956)
DRAWS = 3
MIN_GAIN_MS = 2.
WARM = 3
# Eligibility retries only check structural constraints. The unfiltered
# first draw remains the anchor for every exploration and ablation.
ATTEMPTS = 8


def _seed(scene, domain, i=0):
    return rng(scene, 81, domain, i)


def _pick(random, items):
    return items[int(random.integers(len(items)))]


def _exchanges(x, stages, random):
    """Two disjoint equal-size identity switches. Prefer adjacent levels
    of the same two chains, then common endpoints. Tie breaks use no cost.
    """
    pairs = []
    for i, j in combinations(range(len(stages)), 2):
        if not np.array_equal(stages[i, 6:8], stages[j, 6:8]):
            continue
        left = np.flatnonzero(x[i] > x[j])
        right = np.flatnonzero(x[j] > x[i])
        if len(left) and len(right):
            pairs.append((i, j, left.tolist(), right.tolist()))
    scores = []
    for a, b in combinations(pairs, 2):
        if set(a[:2]) & set(b[:2]):
            continue
        adjacent = all(stages[u, 0] == stages[v, 0] and
                       abs(stages[u, 1]-stages[v, 1]) == 1 for u, v in zip(a[:2], b[:2]))
        shared = sum(bool(set(u) & set(v)) for u, v in zip(a[2:], b[2:]))
        scores.append((int(adjacent), shared, random.random(), a, b))
    if not scores:
        return None
    adjacent, shared, _, a, b = max(scores, key=lambda case: case[:3])
    p, q = list(a[:2]), list(b[:2])
    for u, v in zip(a[2:], b[2:]):
        common = sorted(set(u) & set(v))
        if common:
            p.append(_pick(random, common))
            q.append(p[-1])
        else:
            p.append(_pick(random, u))
            q.append(_pick(random, v))
    return dict(first=p, second=q, adjacent=adjacent, shared=shared)


def _switch(x, desc):
    i, j, u, v = desc
    if (x[i, u], x[j, v], x[i, v], x[j, u]) != (1, 1, 0, 0):
        raise ValueError('not a four-bit exchange')
    y = x.copy()
    y[i, u], y[j, v], y[i, v], y[j, u] = 0, 0, 1, 1
    return y


def _move(x, s, random):
    """Uniform over feasible empty (stage, destination) then occupied source."""
    sizes = s['stages'][:, 6:8]
    left = s['nodes'][:, 1:3] - x.T @ sizes
    free = (x == 0) & (sizes[:, None, :] <= left[None]).all(-1)
    candidates = np.argwhere(free)
    if len(candidates):
        i, v = _pick(random, candidates)
        u = _pick(random, np.flatnonzero(x[i]))
        y = x.copy()
        y[i, u], y[i, v] = 0, 1
        return y
    return None


def _unlabelled(_module, args):
    """Erase only competitor labels, preserving the two measurements, their
    cross-stage alignment and validity. Canonicalize slots by measurement
    vectors, otherwise original sorted slots can still leak label order.
    """
    event, = args
    if event.shape[-1] != 48:
        raise ValueError('unexpected resource schema')
    out = event.clone()
    out[..., 21:25] = 0.
    out[..., 27:31] = 0.
    a, b = out[..., 20], out[..., 26]
    first = (a != b).int().argmax(dim=0, keepdim=True)
    flip = (a.gather(0, first) > b.gather(0, first)).squeeze(0)
    out[:, flip, 20:32] = out[:, flip, 20:32].roll(6, -1)
    return (out,)


def _path_kl(old, new, actor):
    """KL increments evaluated at old realized prefixes, not an exact
    expectation over all possible paths. Gaussian sigma is unchanged in F.
    """
    out = {'z': float(.5*((old['mu']-new['mu']) / actor.sigma).square().sum())}
    for k in ('stop', 'stage', 'site'):
        p, q = old[k], new[k]
        keep = torch.isfinite(p)
        if not torch.equal(keep, torch.isfinite(q)):
            raise ValueError('different physical support')
        out[k] = float((p[keep].exp()*(p[keep]-q[keep])).sum())
    return out


def _conditional(actor, s, prev, z, x0, x1, off=None):
    """Exact odds given a common prefix, fixed latent and a constrained
    suffix. Sum over all remaining insertion orders and final STOP. This
    is neither the unconditional probability of a matrix nor a gradient.
    """
    prefix = np.flatnonzero(x0 & x1)
    models = [actor] if off is None else [actor, off]
    logs = np.empty((len(models), 2))
    for label, x in enumerate((x0, x1)):
        tail = np.flatnonzero((x0 != x1) & (x == 1))
        if not 1 <= len(tail) <= 2:
            raise ValueError('expected one or two remaining insertions')
        scores = []
        for seq in permutations(tail.tolist()):
            a = dict(actions=np.r_[prefix, list(seq), STOP].astype(np.int64), x=x, z=z)
            cache = actor.prepare(s, prev, a)
            scores.append([float(net.replay(s, prev, a, cache=cache)['logp'][len(prefix):].sum())
                           for net in models])
        logs[:, label] = np.logaddexp.reduce(scores, axis=0)
    if not np.isfinite(logs).all():
        raise ArithmeticError('nonfinite conditional log probability')
    return {name: dict(log_mass=pair.tolist(), p_change=float(np.exp(pair[1]-np.logaddexp(*pair))))
            for name, pair in zip(('full', 'off'), logs)}


def _record(data, name, a):
    for k in ('x', 'actions', 'logp', 'z', 'logz', 'forced'):
        data[name+'_'+k] = a[k]


def _prefix_option(a):
    """Earliest optional STOP, a stopping time before the local decision."""
    count = np.zeros(22, int)
    for k, step in enumerate(a['actions']):
        if count.min() and a['choices'][k] > 1:
            return k
        if step == STOP:
            return None
        count[step//N] += 1


def _quantity(actor, s, prev, scene, a, k, mats, data):
    """Force continuation at the first optional STOP. All subsequent
    decisions are drawn afresh, including the first added site's identity.
    """
    def change(kind, step, stage, lp, sampled):
        if kind == 'stop' and step == k:
            if not np.isfinite(lp).all():
                raise ValueError('not a free stop')
            probabilities.append(float(np.exp(lp[1])))
            return 0

    probabilities = []
    prefix = a['actions'][:k]
    b = actor.draw(s, _seed(scene, 4), prev,
                   intervention=dict(actions=prefix, z=a['z'], hook=change))
    _record(data, 'A_continue', b)
    cut = np.zeros_like(a['x'])
    cut.flat[prefix] = 1
    extra = cut.copy()
    extra.flat[b['actions'][k]] = 1
    mats.update(A_stop=cut, A_add=extra, A_continue=b['x'])
    return dict(k=k, p_stop=probabilities[0], original_stop=bool(a['actions'][k] == STOP),
                add=int(b['actions'][k]))


@torch.no_grad()
def _plan(actor, s, prev, scene, data, draws=DRAWS):
    """Freeze all first-period arms *before* observing any scored outcome."""
    off = deepcopy(actor)
    off.interactions = False
    rng0 = _seed(scene, 1)
    anchor = actor.draw(s, rng0, prev)
    _record(data, 'base', anchor)
    mats, info = {'base': anchor['x']}, {}
    x = anchor['x']
    # Removal is a fixed-other-703-bit comparison, unlike free continuation.
    removable = np.flatnonzero((x == 1) & (x.sum(1, keepdims=True) > 1))
    if len(removable):
        delete = int(_pick(np.random.default_rng(_seed(scene, 2)), removable))
        mats['A_delete'] = x.copy()
        mats['A_delete'].flat[delete] = 0
        info['delete'] = delete

    # Structural retries use no physics. Document the precise anchor of
    # each test, even if it differs from the unfiltered base.
    for attempt in range(ATTEMPTS):
        a = anchor if not attempt else actor.draw(s, _seed(scene, 1, attempt), prev)
        if attempt:
            _record(data, 'retry'+str(attempt), a)
        if 'A' not in info:
            k = _prefix_option(a)
            if k is not None:
                info['A'] = dict(attempt=attempt, **_quantity(actor, s, prev, scene, a, k, mats, data))
        if 'B' not in info:
            b = _move(a['x'], s, np.random.default_rng(_seed(scene, 5, attempt)))
            if b is not None:
                mats.update(B_base=a['x'], B_move=b)
                info['B'] = dict(attempt=attempt,
                    odds=_conditional(actor, s, prev, a['z'], a['x'], b))
        if 'D' not in info:
            switches = _exchanges(a['x'], s['stages'], np.random.default_rng(_seed(scene, 6, attempt)))
            if switches:
                x00 = a['x']
                x10 = _switch(x00, switches['first'])
                x01 = _switch(x00, switches['second'])
                x11 = _switch(x10, switches['second'])
                mats.update(D00=x00, C_D10=x10, D01=x01, D11=x11)
                for x1 in (x10, x01, x11):
                    sizes = s['stages'][:, 6:8]
                    if (not np.array_equal(x1.T @ sizes, x00.T @ sizes) or
                            not np.array_equal(x1.sum(1), x00.sum(1))):
                        raise RuntimeError('invalid identity switch')
                info['D'] = dict(attempt=attempt, **switches, odds=[
                    _conditional(actor, s, prev, a['z'], u, v, off)
                    for u, v in ((x00, x10), (x01, x11), (x00, x01), (x10, x11))])
        if all(k in info for k in ('A', 'B', 'D')):
            break

    original = actor.replay(s, prev, anchor)
    if np.max(np.abs(original['logp'].numpy()-anchor['logp'])) > 1.e-7:
        raise RuntimeError('path replay mismatch')
    permutation = np.random.default_rng(_seed(scene, 7)).permutation(len(s['valid']))
    if not s['valid'].all():
        raise RuntimeError('full history required')
    shifted = dict(s, history=s['history'][permutation], valid=s['valid'][permutation])
    anonymous = deepcopy(actor)
    anonymous.resource.register_forward_pre_hook(_unlabelled)
    data['permutation'] = permutation
    info['F'] = {}
    for label, model, state in (('time', actor, shifted), ('anonymous', anonymous, s),
                                ('off', off, s)):
        key = 'F_'+label
        alt = model.draw(state, rng0, prev)
        _record(data, key, alt)
        mats[key] = alt['x']
        contrast = model.replay(state, prev, anchor)
        info['F'][label] = dict(path_kl=_path_kl(original, contrast, actor),
                                flips=int(np.count_nonzero(x != alt['x'])))

    broad = deepcopy(actor)
    broad.temp.fill_(max(1.5*float(actor.temp), float(actor.temp)+.1))
    info['temperature'] = dict(native=float(actor.temp), broad=float(broad.temp))
    info['draws'] = draws
    for i in range(draws):
        for label, model in (('native', actor), ('broad', broad)):
            a = model.draw(s, _seed(scene, 8, i), prev)
            key = f'{label}{i}'
            mats[key] = a['x']
            _record(data, key, a)
    return mats, info


def _score(live, actor, start, scene, rep, y0, fp0):
    draw = _seed(scene, 9, rep)
    act = actor.draw(live.observe(), draw, prev_phys(y0))
    y1 = live.step(act['x'])
    fp1 = live.fingerprint()
    arrivals, error = verify_accounting(start, live.metrics(), [{'y': y0}, {'y': y1}])
    cost = float(y0['cost']+y1['cost'])
    d = y0['dwell']+y1['dwell']
    peaks = [int(y['boundary_pending']) for y in (y0, y1)]
    row = dict(next_seed=draw, new=arrivals, completed=int(y1['completed'])-start['completed'],
               accounting_error=error, fingerprints=[int(fp0[0]), int(fp1[0])],
               arrivals=[int(y0['arrived'])-start['arrived'], arrivals],
               boundary_pending=peaks, severe=sum(v > 10000 for v in peaks),
               tail_s=float(y1['tail']), cost_s=cost, charge_ms=1000.*cost/arrivals,
               cpu_s=float(d[:704].sum()), wire_s=float(d[704:2992].sum()),
               access_s=float(d[2992:].sum()), first_s=float(y0['cost']),
               second_s=float(y1['cost']))
    return row, act, y1['dwell'], fp1


@torch.no_grad()
def _branch(live, actor, scene, x, double):
    """Replicate only the continuation randomness. Both replicas share
    exactly the same first-period state and all exogenous streams.
    """
    start = live.metrics()
    y0 = live.step(x)
    fp0 = live.fingerprint()
    out = []
    if double:
        with live.fork() as second:
            out.append(_score(second, actor, start, scene, 1, y0, fp0))
    out.insert(0, _score(live, actor, start, scene, 0, y0, fp0))
    return y0['dwell'], fp0, out


def _run_arms(live, actor, scene, mats, data, workers):
    # Duplicate first matrices with the same state and randomness are
    # physically identical. Alias their results without dropping observations.
    groups = {}
    for name, x in mats.items():
        data[name+'_x'] = x
        groups.setdefault(x.tobytes(), []).append(name)
    units = list(groups.values())
    paired = lambda name: name == 'base' or name.startswith(('native', 'broad'))
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k in range(0, len(units), workers):
            with ExitStack() as contexts:
                batch = units[k:k+workers]
                branches = [contexts.enter_context(live.fork()) for _ in batch]
                jobs = [pool.submit(_branch, w, actor, scene, mats[names[0]], any(map(paired, names)))
                        for names, w in zip(batch, branches)]
                # On a failing branch, join all its siblings before releasing worlds.
                try:
                    results = [job.result() for job in jobs]
                finally:
                    for future in jobs:
                        future.exception()
            for names, (d0, fp0, outcomes) in zip(batch, results):
                name = names[0]
                data[name+'_dwell'] = d0
                data[name+'_fp'] = np.array(fp0, np.uint64)
                for rep, (row, act, d1, fp1) in enumerate(outcomes):
                    tag = name+'_follow'+str(rep)
                    _record(data, tag, act)
                    data[tag+'_dwell'] = d1
                    data[tag+'_fp'] = np.array(fp1, np.uint64)
                    for label in names:
                        if not rep or paired(label):
                            rows[label+('_check' if rep else '')] = dict(row, physical=name,
                                follow=tag, copies=int(mats[name].sum()))
    if len({tuple(r['fingerprints']+r['arrivals']) for r in rows.values()}) != 1:
        raise RuntimeError('different external inputs across paired branches')
    periods = len(units)+len({row['follow'] for row in rows.values()})
    return rows, periods


def _cross(cases, odds):
    """Change in expected cost for a randomized two-context challenge.
    Compare the actual conditional choice to a constant choice with the
    same marginal frequency. No best-outcome selection or learned oracle.
    """
    c00, c10, c01, c11 = cases
    response = {}
    for direction, index, d0, d1 in (('first', 0, c10-c00, c11-c01),
                                     ('second', 2, c01-c00, c11-c10)):
        values = dict(delta0_ms=d0, delta1_ms=d1, reversal=int(d0*d1 < 0))
        for key in ('full', 'off'):
            p0, p1 = [odds[i][key]['p_change'] for i in (index, index+1)]
            values[key+'_response'] = p1-p0
            values[key+'_gain_ms'] = .25*(p1-p0)*(d0-d1)
        values['extra_gain_ms'] = values['full_gain_ms']-values['off_gain_ms']
        response[direction] = values
    return response


def _exploration(rows, draws):
    results = {}
    for label in ('native', 'broad'):
        tests = []
        for i in range(draws):
            d = {}
            for suffix in ('', '_check'):
                start, candidate = rows['base'+suffix], rows[label+str(i)+suffix]
                gain = start['charge_ms']-candidate['charge_ms']
                hit = gain >= MIN_GAIN_MS and candidate['severe'] <= start['severe']
                d['gain_ms'+suffix] = gain
                d['hit'+suffix] = int(hit)
            d['confirmed'] = d['hit']*d['hit_check']
            tests.append(d)
        first = next((j+1 for j, t in enumerate(tests) if t['confirmed']), None)
        results[label] = dict(tests=tests, first_confirmed=first)
    return results


def _effects(rows, info):
    """Each output is one matched, scene-level diagnostic. Positive gains
    favor the original policy over the perturbation unless labeled otherwise.
    """
    c = {k: v['charge_ms'] for k, v in rows.items()}
    values = {}
    if 'A' in info:
        d = c['A_continue']-c['A_stop']
        values.update(A_continue_minus_stop_ms=d, A_add_minus_stop_ms=c['A_add']-c['A_stop'],
                      A_stop_gain_vs_half_ms=(info['A']['p_stop']-.5)*d)
    if 'delete' in info:
        values['A_preserve_gain_ms'] = c['A_delete']-c['base']
    if 'B' in info:
        d = c['B_move']-c['B_base']
        values.update(B_gain_ms=d, B_conditional_gain_vs_half_ms=(.5-info['B']['odds']['full']['p_change'])*d)
    if 'D' in info:
        p = info['D']['odds'][0]['full']['p_change']
        a, b, d, e = [c[k] for k in ('D00', 'C_D10', 'D01', 'D11')]
        values.update(C_gain_ms=b-a, C_conditional_gain_vs_half_ms=(.5-p)*(b-a),
                      D_both_minus_base_ms=e-a, D_interaction_ms=e-b-d+a,
                      D_abs_interaction_ms=abs(e-b-d+a))
        for direction, items in _cross((a, b, d, e), info['D']['odds']).items():
            for k, v in items.items():
                values[f'D_{direction}_{k}'] = v
    for key, f in info['F'].items():
        values[f'F_{key}_gain_ms'] = c['F_'+key]-c['base']
        values[f'F_{key}_flips'] = f['flips']
        values[f'F_{key}_path_kl'] = sum(f['path_kl'].values())
    exploration = _exploration(rows, info['draws'])
    for k, group in exploration.items():
        tests = group['tests']
        for name in tests[0]:
            values[k+'_'+name] = sum(t[name] for t in tests)/len(tests)
        values[k+'_any_confirmed'] = int(group['first_confirmed'] is not None)
        values[k+'_severe'] = sum(rows[k+str(i)]['severe'] > 0 for i in range(len(tests)))/len(tests)
    for k, value in list(values.items()):
        if k.startswith('native_'):
            tail = k[len('native_'):]
            values['broad_minus_native_'+tail] = values['broad_'+tail]-value
    return values, exploration


def _case(actor, dll, folder, scene, workers, sha, draws=DRAWS):
    result = folder/f'case_{scene}.json'
    archive = folder/f'case_{scene}.npz'
    if result.exists():
        record = read(result)
        if (record['seed'] != scene or record['info']['draws'] != draws
                or record['sha256'] != digest(archive)):
            raise ValueError('incompatible case or evidence mismatch')
        return record
    begin = monotonic()
    data = {}
    warm = []
    with World(dll, scene, WARM+2) as live:
        prev = None
        for i in range(WARM):
            draw = _seed(scene, 0, i)
            a = actor.draw(live.observe(), draw, prev)
            _record(data, f'warm{i}', a)
            y = live.step(a['x'])
            warm.append(dict(draw=draw, cost_s=float(y['cost']), pending=int(y['pending']),
                             input_hash=int(live.fingerprint()[0])))
            prev = prev_phys(y)
        start = live.metrics()
        s = live.observe()
        for key, values in (('s_', s), ('prev_', prev)):
            for name, value in values.items():
                data[key+name] = value
        mats, info = _plan(actor, s, prev, scene, data, draws)
        rows, periods = _run_arms(live, actor, scene, mats, data, workers)
        if live.metrics() != start:
            raise RuntimeError('evaluation changed parent world')
    effects, exploration = _effects(rows, info)
    tmp = archive.with_suffix('.npz.new')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, archive)
    record = dict(seed=scene, warm=warm, initial=start, info=info, rows=rows,
                  effects=effects, exploration=exploration, periods=WARM+periods,
                  archive=archive.name, sha256=digest(archive), seconds=monotonic()-begin,
                  commit=sha, end=clock())
    write(result, record)
    return record


def _summarize(cases):
    table = {}
    for name in sorted(set().union(*(case['effects'] for case in cases))):
        subset = [case for case in cases if name in case['effects']]
        x = np.array([case['effects'][name] for case in subset])
        weights = [case['rows']['base']['new'] for case in subset]
        table[name] = dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                           positive=int((x > 0).sum()), negative=int((x < 0).sum()),
                           scene_se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None)
        if name.endswith(('_ms', '_ms_check')):
            table[name]['arrival_weighted'] = float(np.average(x, weights=weights))
    arms = {}
    for key in sorted(set().union(*(case['rows'] for case in cases))):
        subset = [case['rows'][key] for case in cases if key in case['rows']]
        arms[key] = dict(n=len(subset), charge_ms=1000.*sum(a['cost_s'] for a in subset)
                        /sum(a['new'] for a in subset), severe_boundaries=sum(a['severe'] for a in subset),
                        peak=max(max(a['boundary_pending']) for a in subset))
    return dict(scenes=[case['seed'] for case in cases], effects=table, arms=arms,
                n=sum(c['periods'] for c in cases), seconds=sum(c['seconds'] for c in cases),
                coverage={k:sum(k in case['info'] for case in cases) for k in ('A','B','D','F')},
                missing={k:[case['seed'] for case in cases if k not in case['info']]
                         for k in ('A','delete','B','D','F')},
                mechanism='matched 2-period warm incremental cost per new arrival; C = D10 vs D00',
                validation='independent continuation noise only, same arrivals and first deployment')


def execute(args, dll, folder, sha):
    """Called by study179, which verifies the source, version and resume key."""
    actor = policy(args.source, 96)
    cases = []
    for scene in SCENES:
        record = _case(actor, dll, folder, scene, args.workers, sha)
        cases.append(record)
        print(json.dumps(dict(panel='interventions', scene=scene, periods=record['periods'],
                              seconds=record['seconds'])), flush=True)
    write(folder/'summary.json', _summarize(cases))
