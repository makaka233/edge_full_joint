"""Preregistered matched_d3 case diagnostics. No arm is a training example."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from simulation.catalog192 import BUS, FIRST, M, draw, key, provision
from simulation.world192 import OUT, STEP, World
from training.agent192 import estimate, sample
from training.management192 import config
from training.run192 import start, write
from training.validate192 import get


SOURCE = OUT / 'matched_d3'
TAG = 'd3_fresh-48-unit'
WEIGHTS = 'fcdd349599f7c49af84b976bef85142a52eabf0f5321bd8f039724ff8c9ca6c5'
STEPS = 12
# Index -> zero-based step, stage, original node, preregistered A/B additions.
CASES = {5: (6, 12, 4, (21, 11)), 7: (1, 12, 5, (22, 0)), 11: (9, 6, 8, (16, 9))}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def pressure(s, x, rates, cap):
    """Uniform dispatch and current capacities only. No future measurements."""
    prob = x / x.sum(1, keepdims=True)
    freq = rates.sum(0)
    work = s.work * freq[BUS, None] / cap[:s.n]
    src = np.zeros((s.n, len(freq)))
    np.add.at(src, s.entry, rates)
    before = np.roll(prob, 1, axis=0) * freq[BUS, None]
    before[FIRST[:-1]] = src.T
    mb = (before * s.mb[:M, None]).T @ prob
    mb += (prob[FIRST[1:] - 1] * s.mb[M:, None]).T @ src.T
    link = mb.ravel() @ s.paths.reshape(s.n * s.n, -1)
    return work, np.r_[(work * prob).sum(0), link / cap[s.n:s.n+s.edges]]


def plan(s, cap, tr, rates, model):
    """Use the full original action, its final legal mask and pre-step state."""
    _, stage, node, fixed = CASES[s.index]
    x = tr.x
    n = s.n
    viable = tr.mask[-1, :-1].reshape(M, n)
    count = x.sum(1).astype(int)
    work, load = pressure(s, x, rates, cap)
    np.testing.assert_allclose(load, tr.load, rtol=1e-10, atol=1e-12)
    cpu = load[:n]
    if not x[stage, node] or cpu.argmax() != node:
        raise ArithmeticError('reference overload differs')

    def sites(i, extra, used=()):
        ok = viable[i].copy()
        if used:
            ok[list(used)] = False
        score = cpu + work[i] / (count[i] + extra)
        return [int(j) for j in np.argsort(score, kind='stable') if ok[j]]

    calc = sites(stage, 2)[:2]
    a, b = [(stage, j) for j in fixed]
    arms = {'base': [], 'A': [a], 'B': [b], 'AB': [a, b]}
    notes = dict(registered=fixed, calculated=calc, match=tuple(calc) == fixed,
                 policy='registered nodes take priority over computed order, never project',
                 n_available=viable[stage].sum(), source=node, stage=stage,
                 nominal_pressure=cpu, stage_pressure_at_source=work[:, node]*x[:, node]/count)
    if s.index != 11:
        arms['three'] = [(stage, j) for j in sites(stage, 3)[:3]]
    else:
        # Uniform dispatch. Adding the next replica of an existing stage
        # reduces its contribution W/k at the source to W/(k+1).
        drops = sorted(((work[i, node] / (k * (k+1)), int(i))
                        for i in np.flatnonzero(x[:, node])
                        for k in range(count[i], count[i] + int(viable[i].sum()))),
                       key=lambda z: (-z[0], z[1]))
        residual = cpu[node] - np.cumsum([v for v, _ in drops])
        sufficient = np.flatnonzero(residual <= 1.)
        order = [i for _, i in drops[:int(sufficient[0])+1]] if len(sufficient) else []
        extras = np.bincount(order, minlength=M)
        by_cost = sorted(order, key=lambda i: -np.median(work[i])/(count[i]+extras[i]))
        used = set()
        action = []
        for i in by_cost:
            eligible = sites(i, extras[i], used)
            if not eligible:
                break
            used.add(eligible[0])
            action.append((i, eligible[0]))
        notes.update(source_bound=residual[:len(order)], extra_count=extras)
        arms.update(M=[p for p in action if p[0] == stage],
                    C=[p for p in action if p[0] != stage], MC=action)

    # The response is evaluated for diagnostics only, after assignment.
    def response(load):
        grid = np.arange(model.table.shape[1]) / (model.table.shape[1]-1)
        u = load / (1. + load)
        return np.array([np.interp(u[:n], grid, model.table[0]).sum(),
                         np.interp(u[n:], grid, model.table[1]).sum()])

    chosen = {}
    checks = {}
    expected = dict(base=0, A=1, B=1, AB=2, three=3, M=8, C=8, MC=16)
    for label, additions in arms.items():
        row = checks[label] = dict(additions=additions)
        if (len(set(additions)) != expected[label] or
                any(not viable[i, j] or x[i, j] for i, j in additions)):
            row.update(missing='registered additions unavailable at the original prefix')
            continue
        y = x.copy()
        for i, j in additions:
            y[i, j] = 1
        _, load_y = pressure(s, y, rates, cap)
        row.update(cpu_source=load_y[node], max_cpu=load_y[:n].max(),
                   max_wire=load_y[n:].max(), cpu_wire_response_delta=response(load_y)-response(load))
        chosen[label] = y
    return chosen, dict(rule=notes, arms=checks)


def propose(w, step, policy):
    actor, fore, response, factor, _ = policy
    seed = key('dev', w.s.index, 'eval')
    noise = key('dev', w.s.index, ('actor', seed, 0, step))
    rates = estimate(fore, w.history[:w.t]).double().numpy()
    tr = sample(w, actor, response, rates, np.random.default_rng(noise), factor=factor)
    return rates, tr


def check_proposal(step, proposal, data):
    rates, tr = proposal
    first = int(data['count'][:step].sum())
    sl = slice(first, first + int(data['count'][step]))
    for actual, ref in ((rates, data['rates'][step]), (tr.x, data['x'][step]),
                        (tr.ids, data['paths'][sl]), (tr.logp, data['logp'][sl]),
                        (tr.load, data['load'][step])):
        np.testing.assert_array_equal(actual, ref)


def advance(w, step, proposal, action, data, original):
    rates, tr = proposal
    t = step * STEP
    if w.t != t or w.end != STEPS * STEP:
        raise ArithmeticError('physical clock or horizon')
    w.check(action)
    initial = w.residual.copy()
    pins, cached = w.pins.copy(), w.cached.copy()
    _, planned = pressure(w.s, action, rates, w.caps[t])
    res, pairs, _ = w.advance(action)
    f = slice(t, t+STEP)
    np.testing.assert_array_equal(w.previous, action)
    np.testing.assert_array_equal(w.history[f], data['history'][f])
    np.testing.assert_array_equal(w.out[f, 18], 900.*np.arange(t+1, t+STEP+1))
    # Only the last frame of step 11 may contain a drain.
    live = w.out[t:min(w.t, w.end-1)]
    np.testing.assert_array_equal(live[:, 19], live[:, 18])
    offered = np.stack((initial[:, 1], res[:, 1], w.caps[f].sum(0)*900.))
    if original:
        check_proposal(step, proposal, data)
        for actual, ref in ((w.out[f], data['frames'][f]), (offered, data['offered'][step]),
                            (w.exposure[-1], data['exposure'][step]), (w.pulls[-1], data['pulls'][step])):
            np.testing.assert_array_equal(actual, ref)
    return dict(x=action, proposal=tr.x, rates=rates, proposal_ids=tr.ids,
                proposal_logp=tr.logp, proposal_load=tr.load, load=planned,
                count=len(tr.ids), initial=initial, pins=pins, cached=cached,
                offered=offered, measured=offered[:2].sum(0)/offered[2],
                resource_steps=res, pair_steps=pairs, digest=w.digest[0])


def section(w, a, b):
    """Area is incurred inside the interval, including any older requests."""
    frames = w.out[a*STEP:b*STEP]
    visits = int(frames[:, 0].sum())
    dt = np.sum(w.exposure[a:b], axis=0)
    n, k = w.s.n, w.s.n+w.s.edges
    return dict(arrivals=visits, completed=int(frames[:, 1].sum()),
                active_start=int(w.out[a*STEP-1, 4]) if a else 0,
                boundary_end=int(frames[-1, 4]), peak_frame_end=int(frames[:, 4].max()),
                severe_frames=int(np.sum(frames[:, 4] > 10000)),
                area=dt.sum(), area_per_arrival=dt.sum()/max(1, visits),
                cpu_wire_radio_setup=[dt[:n].sum(), dt[n:k].sum(), dt[k:-1].sum(), dt[-1]])


def save(w, records, label, folder, ref):
    ix = w.s.index
    t = CASES[ix][0]
    whole = w.summary()
    if whole['hash'] != ref['hash'] or whole['requests'] != ref['requests']:
        raise ArithmeticError('unmatched external stream')
    if label == 'base':
        for k in ('total', 'delay', 'elapsed_physical', 'backlog'):
            if whole[k] != ref[k]:
                raise ArithmeticError('changed baseline '+k)
    metrics = dict(current=section(w, t, t+1), later=section(w, t+1, STEPS),
                   remaining=section(w, t, STEPS), whole=whole,
                   drain_seconds=w.out[-1, 19]-w.end*900.,
                   backlog=w.out[:, 4].reshape(STEPS, STEP).astype(int),
                   area_by_step=np.sum(w.exposure, axis=1))
    np.testing.assert_allclose(metrics['current']['area'] + metrics['later']['area'],
                               metrics['remaining']['area'], rtol=1e-10)
    stem = f'{ix}_{label}'
    data = {k: (np.concatenate if k in ('proposal_ids', 'proposal_logp') else np.stack)
            ([v[k] for v in records]) for k in records[0]}
    np.savez_compressed(folder/(stem+'.npz'), **data, frames=w.out, history=w.history,
                        hist=w.hist, exposure=w.exposure, pulls=w.pulls, resources=w.resources_sum,
                        pairs=w.pairs_sum, capacity=w.caps, interventions=np.any(data['x'] != data['proposal'], axis=(1, 2)))
    write(folder/(stem+'.json'), metrics)
    return metrics


def run_case(ix, policy, folder):
    step = CASES[ix][0]
    tape = SOURCE/f'{ix}_{TAG}_0.npz'
    with np.load(tape) as source:
        data = dict(source)
    ref = read(SOURCE/f'{ix}.json')[TAG][0]
    s = provision(draw('dev', ix))
    arms = {}
    with World(s, STEPS*STEP, management=config(s, 100.)) as w:
        prefix = []
        for t in range(step):
            p = propose(w, t, policy)
            prefix.append(advance(w, t, p, p[1].x, data, True))
        p = propose(w, step, policy)
        check_proposal(step, p, data)
        variants, design = plan(s, w.caps[w.t], p[1], p[0], policy[2])
        design.update(index=ix, step=step, clock_seconds=w.t*900,
                      tape_sha256=hashlib.sha256(tape.read_bytes()).hexdigest(),
                      source=TAG, proposal_probabilities_only=True)
        for name, matrix in list(variants.items()):
            try:
                w.check(matrix)
            except ValueError as exc:
                if name == 'base':
                    raise
                design['arms'][name]['missing'] = str(exc)
                del variants[name]
        write(folder/f'{ix}_plan.json', design)
        for label, matrix in variants.items():
            with w.branch() as branch:
                for k in ('previous', 'history', 'pins', 'residual', 'cached', 'out', 'hist',
                          'digest', 'resources_sum', 'pairs_sum', 'exposure', 'pulls'):
                    np.testing.assert_array_equal(getattr(w, k), getattr(branch, k))
                records = prefix.copy()
                for t in range(step, STEPS):
                    prop = p if t == step else propose(branch, t, policy)
                    action = matrix if t == step else prop[1].x
                    records.append(advance(branch, t, prop, action, data, label == 'base'))
                if label == 'base':
                    for arr, k in ((branch.hist, 'hist'), (branch.resources_sum, 'resources'),
                                   (branch.pairs_sum, 'pairs')):
                        np.testing.assert_array_equal(arr, data[k])
                arms[label] = save(branch, records, label, folder, ref)
                print(ix, label, arms[label]['whole']['delay'], arms[label]['whole']['backlog'], flush=True)
    effects = {}
    for a, b, ab in [('A', 'B', 'AB'), ('M', 'C', 'MC')]:
        if {a, b, ab} <= arms.keys():
            effects[ab] = {part: arms[ab][part]['area']-arms[a][part]['area']-
                           arms[b][part]['area']+arms['base'][part]['area']
                           for part in ('current', 'later', 'remaining')}
    summary = dict(arms=arms, interaction_area=effects,
                   missing={k: v['missing'] for k, v in design['arms'].items() if 'missing' in v})
    write(folder/f'{ix}.json', summary)
    return summary


@torch.no_grad()
def main(argv):
    cli = argparse.ArgumentParser()
    cli.add_argument('--run', required=True)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = start(args)
    start_time = time.perf_counter()
    policy = get('d3_fresh', 48, 'unit')
    if policy[-1] != WEIGHTS or read(SOURCE/'sources.json')[TAG] != WEIGHTS:
        raise ArithmeticError('source checkpoint hash')
    if policy[3] != 'renew' or not policy[2].unit:
        raise ArithmeticError('wrong frozen policy')
    meta = read(SOURCE/'run.json')
    if meta['dll'] != read(folder/'run.json')['dll']:
        raise ArithmeticError('engine fingerprint')
    result = {str(ix): run_case(ix, policy, folder) for ix in CASES}
    write(folder/'summary.json', dict(source_revision=meta['revision'], weights=WEIGHTS,
                                     cases=result, wall=time.perf_counter()-start_time))
