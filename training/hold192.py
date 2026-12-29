"""Frozen H6-896 cadence controls for HOLD.md. No learned T, fitting or selection."""
import argparse
from dataclasses import dataclass, fields
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from simulation.catalog192 import draw, key, provision
from simulation.world192 import OUT, ROOT, STEP, World
from training.run192 import start, write


SYSTEMS = tuple(range(19299011, 19299019))
STEPS = 36
CHECKS = (2, 12, 24, 36)
PERIODS = dict(every=1, h24=12, h48=24, keep=None)
SOURCE = 'h6_joint'
AT = 896
WEIGHT = '598e2c9afa10a929252e7ad86b1c904b297ceba8602a4d1a0ad59729dd7c751e'
META = 'cfa45a7bae5ecc536a6a742ff5f5954f60c78779e69710ab099e65a40966bbdd'
NATIVE = '423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54'


def require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def schedule(name):
    period = PERIODS[name]
    return (0,) if period is None else tuple(range(0, STEPS, period))


def digest(arrays):
    """Canonical hash of named, typed numerical arrays, independent of ZIP metadata."""
    h = sha256()
    for k, value in sorted(arrays.items()):
        a = np.asarray(value)
        require(a.dtype.kind in 'biuf' and np.isfinite(a).all(), f'invalid array {k}')
        h.update(json.dumps([k, a.dtype.str, a.shape]).encode() + b'\n')
        h.update(a.tobytes(order='C'))
    return h.hexdigest()


def same(a, b, name):
    u, v = np.asarray(a), np.asarray(b)
    require(u.dtype == v.dtype and u.shape == v.shape and u.tobytes() == v.tobytes(), name)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def archive(path, arrays):
    raw = digest(arrays)
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(arrays) and digest(f) == raw, 'NPZ round trip')
    return dict(file=path.name, arrays_sha256=raw, file_sha256=file_hash(path))


@dataclass(frozen=True)
class Action:
    x: np.ndarray
    path: np.ndarray
    logp: np.ndarray
    rate: np.ndarray
    load: np.ndarray
    seed: int
    error: float
    market: np.ndarray | None = None
    indices: np.ndarray | None = None


def generate(w, t, model, options):
    """Use precisely the original arm-0 event key at the physical opportunity t."""
    from training import ensemble192 as h6
    require(w.t == t * STEP, 'deployment clock')
    s = w.s
    actor, fore, resp, counts = model
    rate = h6.estimate(fore, w.history[:w.t]).double().numpy()
    seed = key(s.split, s.index, ('actor', options.seed, 0, t))
    rng = np.random.default_rng(seed)
    market = indices = None
    if t == 0:
        market, indices = h6.integrate(s.split, s.index, counts, rate.sum(0))
        tr, error = h6.policy(w, actor, resp, rate, rng, market)
    else:
        tr = h6.sample(w, actor, resp, rate, rng)
        replay, _ = tr.replay(actor)
        error = float(np.max(np.abs(replay.numpy() - tr.logp)))
    require(error <= 1.e-7, 'action replay')
    return Action(tr.x, tr.ids, tr.logp, rate, tr.load, seed, error, market, indices)


def check_paths(z, name):
    moves = np.flatnonzero(z['count'])
    require(tuple(moves) == schedule(name), 'calls vs physical clock')
    np.testing.assert_array_equal(z['call_steps'], moves)
    require(len(moves) == len(z['rates']) == len(z['load']) == len(z['actor_keys'])
            == len(z['errors']) and np.max(z['errors']) <= 1.e-7, 'sparse traces')
    offset = 0
    for t, (n, x) in enumerate(zip(z['count'], z['x'], strict=True)):
        if not n:
            same(x, z['x'][t-1], 'matrix changed on hold')
            require(not z['pulls'][t].any() and z['exposure'][t, -1] == 0, 'cold hold')
            continue
        ids = z['paths'][offset:offset+n]
        require(len(ids) == n and ids[-1] == x.size and n == x.sum()+1, 'STOP')
        np.testing.assert_array_equal(np.sort(ids[:-1]), np.flatnonzero(x))
        offset += n
    require(offset == len(z['paths']) == len(z['logp']), 'unaccounted actions')


def simulate(w, first, name, infer):
    """Single continuous arm. A hold consumes no D random variates or predictions."""
    calls = schedule(name)
    actions, count, matrices = [], [], []
    ledgers = {k: [] for k in ('resources_step', 'pairs_step', 'offered', 'measured', 'arrival_digest')}
    state = {k: [getattr(w, k).copy()] for k in ('pins', 'cached', 'residual')}
    require(not w.t and not w.history.any() and not w.previous.any()
            and all(not v[0].any() for v in state.values()), 'not a fresh estate')
    actor_s = engine_s = 0.
    for t in range(STEPS):
        begin = perf_counter()
        if t in calls:
            a = first if t == 0 else infer(w, t)
            actions.append(a)
            x = a.x.copy()
            count.append(len(a.path))
        else:
            x = w.previous.copy()
            count.append(0)
        actor_s += perf_counter() - begin
        begin = perf_counter()
        w.advance(x)
        engine_s += perf_counter() - begin
        same(x, w.previous, 'changed action')
        matrices.append(x)
        require(w.t == STEP*(t+1), 'skipped supply or history')
        require(np.all(w.cached >= np.maximum(x, state['pins'][-1]))
                and np.all(w.cached >= w.pins), 'lost deployment or draining image')
        missing = (x > state['cached'][-1])
        layers = w.management[0]
        np.testing.assert_allclose(w.pulls[-1], [np.count_nonzero(missing & (layers[:, None] > 0)),
                                                 missing.sum(1) @ layers], rtol=1.e-12, atol=1.e-9)
        base = state['residual'][-1][:, 1]
        res, pairs, _ = w.last
        supply = w.caps[w.t-STEP:w.t].sum(0)*900.
        ledgers['resources_step'].append(res)
        ledgers['pairs_step'].append(pairs)
        ledgers['offered'].append(np.stack((base, res[:, 1], supply)))
        ledgers['measured'].append(((base+res[:, 1])/supply)[:len(first.load)])
        ledgers['arrival_digest'].append(w.digest[0])
        for k, v in state.items():
            v.append(getattr(w, k).copy())
    z = dict(history=w.history, x=np.stack(matrices), frames=w.out, hist=w.hist,
             pulls=np.asarray(w.pulls), resources=w.resources_sum, pairs=w.pairs_sum,
             exposure=np.asarray(w.exposure), paths=np.concatenate([a.path for a in actions]),
             logp=np.concatenate([a.logp for a in actions]), count=np.array(count),
             rates=np.stack([a.rate for a in actions]), load=np.stack([a.load for a in actions]),
             market=first.market, indices=first.indices, call_steps=np.array(calls),
             actor_keys=np.array([a.seed for a in actions], dtype=np.uint64),
             errors=np.array([a.error for a in actions]))
    z.update({k: np.stack(v) for k, v in {**state, **ledgers}.items()})
    check_paths(z, name)
    row = w.summary()
    points = checkpoints(z, row)
    row.update(points=points, calls=len(calls), changes=int(np.any(z['x'][1:] != z['x'][:-1],
               axis=(1, 2)).sum()), post_initial_actor_s=actor_s, engine_s=engine_s,
               max_error=float(z['errors'].max()))
    return row, z


def checkpoints(z, row):
    f, exposure = z['frames'], z['exposure']
    require(f.shape == (STEPS*STEP, 24) and len(exposure) == STEPS, 'horizon')
    np.testing.assert_array_equal(f[:, 18], 900.*np.arange(1, len(f)+1))
    np.testing.assert_array_equal(f[:-1, 19], f[:-1, 18])
    np.testing.assert_array_equal(f[:, 0], z['history'].sum((1, 2)))
    np.testing.assert_array_equal((f[:, 0]-f[:, 1]).cumsum(), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    require(f[-1, 19] >= f[-1, 18] and f[-1, 23] == 0 and
            f[:, 0].sum() == z['hist'].sum() == row['requests'] > 0, 'final drain')
    np.testing.assert_allclose(exposure.sum(1), f[:, 3].reshape(STEPS, STEP).sum(1),
                               rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(f[:, 3].cumsum(), f[:, 21], rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(f[:, 2].cumsum(), f[:, 20], rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose([f[-1, 20], f[-1, 21], f[-1, 22], exposure.sum(),
                                f[:, 8:11].sum()+exposure[:, -1].sum()], row['total'], rtol=2.e-8)
    points = {}
    for step in CHECKS:
        p = f[:STEP*step]
        end = p[-1]
        area, closed = end[21], end[20]
        n = int(p[:, 0].sum())
        require(n > 0 and area >= closed - 2.e-8*(1+area), 'negative pending area')
        points[str(step)] = dict(arrivals=n, finished=int(p[:, 1].sum()),
            area_s=area, finished_s=closed, pending_area_s=area-closed,
            area_per_arrival_s=area/n, boundary=int(end[4]), after=int(end[23]),
            max_boundary=int(p[:, 4].max()), severe_frames=int((p[:, 4] > 10000).sum()),
            elapsed_s=end[19], startup_s=exposure[:step, -1].sum(),
            pulls=int(z['pulls'][:step, 0].sum()), pull_mbit=z['pulls'][:step, 1].sum(),
            arrival_digest=int(z['arrival_digest'][step-1]), settled=step == STEPS)
    return points


def compare_prefix(a, b, n):
    """Identical physical prefix before the first cadence difference."""
    for k in ('frames', 'history'):
        same(a[k][:n*STEP], b[k][:n*STEP], k)
    for k in ('pins', 'cached', 'residual'):
        same(a[k][:n+1], b[k][:n+1], k)
    for k in ('x', 'pulls', 'exposure', 'offered', 'resources_step', 'pairs_step', 'count'):
        same(a[k][:n], b[k][:n], k)


def verify(rows, data, ref, opts, caps):
    require(tuple(rows) == tuple(data) == tuple(PERIODS), 'missing arm')
    every = data['every']
    require(set(ref.tape) == set('history x frames hist pulls resources pairs exposure paths logp '
                                 'count rates load measured offered market indices'.split()),
            'unexpected reference schema')
    for k, a in ref.tape.items():
        same(every[k], a, 'H6 control mismatch: '+k)
    physics = {k: v for k, v in rows['every'].items() if k not in
               ('points', 'calls', 'changes', 'post_initial_actor_s', 'engine_s', 'max_error')}
    require(all(ref.row[k] == v for k, v in physics.items()), 'H6 physics row')
    for name, z in data.items():
        same(z['history'], every['history'], 'AP and application history')
        same(z['arrival_digest'], every['arrival_digest'], 'per-opportunity arrival identity')
        same(z['frames'][:, 0], every['frames'][:, 0], 'per-frame arrivals')
        same(z['offered'][:, 2], every['offered'][:, 2], 'physical supply')
        for t in range(STEPS):
            same(z['offered'][t, 2], caps[t*STEP:(t+1)*STEP].sum(0)*900., 'supply mismatch')
        row = rows[name]
        require(row['requests'] == ref.row['requests'] and
                row['hash'] == int(z['arrival_digest'][-1]) == ref.row['hash'], 'request mismatch')
        seeds = [key('audit', ref.row['index'], ('actor', opts.seed, 0, t)) for t in schedule(name)]
        same(z['actor_keys'], np.asarray(seeds, dtype=np.uint64), 'skipped key')
        compare_prefix(every, z, 1)
    compare_prefix(data['h24'], data['keep'], 12)
    compare_prefix(data['h48'], data['keep'], 24)
    h = digest(ref.tape)
    require(h == digest({k: every[k] for k in ref.tape}), 'reference hash')
    return dict(h6_arrays_sha256=h, h6_fields=sorted(ref.tape), physics=sorted(physics),
                initial_x_sha256=digest(dict(x=every['x'][0])),
                incoming_sha256=digest(dict(digests=every['arrival_digest'], history=every['history'])))


def one(index, model, folder):
    from training import ensemble192 as h6
    from training.management192 import config
    begin = perf_counter()
    s = provision(draw('audit', index))
    opts = SimpleNamespace(seed=key('audit', index, 'eval'), steps=STEPS)
    tape = s.exogenous(STEPS*STEP)
    management = config(s, 100.)
    inputs = {v.name: getattr(s, v.name) for v in fields(s) if v.name != 'split'}
    inputs.update(cdf=tape[0], caps=tape[1], layers=management[0], speed=management[1])
    source_hash = digest(inputs)
    def new_world():
        return World(s, STEPS*STEP, dispatch=0, tape=tape, management=management)

    # Obtain one real cold-start draw before ANY arm has experienced an arrival.
    with new_world() as w:
        first = generate(w, 0, model, opts)
    cold_s = perf_counter() - begin
    rows, data = {}, {}
    for name in PERIODS:
        with new_world() as w:
            rows[name], data[name] = simulate(w, first, name, lambda v, t: generate(v, t, model, opts))
        require(digest(inputs) == source_hash, 'mutable external inputs')
    ref = h6.run(s, tape, *model, None, 0, opts)
    require(digest(inputs) == source_hash, 'reference changed external inputs')
    checks = verify(rows, data, ref, opts, tape[1])
    files = dict(inputs=archive(folder/f'{index}_inputs.npz', inputs))
    for name, z in data.items():
        files[name] = archive(folder/f'{index}_{name}.npz', z)
    result = dict(index=index, split='audit', seed=opts.seed, arrival=key('audit', index, 'arrival'),
                  dispatch=key('audit', index, ('S', 0)), integration=key('audit', index, 'past_counts'),
                  input_sha256=source_hash, checks=checks, files=files, arms=rows,
                  init_and_first_s=cold_s, reference=ref.row, wall_s=perf_counter()-begin)
    write(folder/f'{index}.json', result)
    print(index, 'seconds', result['wall_s'], 'delay_s', [r['delay'] for r in rows.values()], flush=True)


def report(results):
    require(tuple(r['index'] for r in results) == SYSTEMS, 'system order/inventory')
    snapshots = {}
    for t in map(str, CHECKS):
        panel = {k: [r['arms'][k]['points'][t] for r in results] for k in PERIODS}
        n = np.array([p['arrivals'] for p in panel['every']])
        levels, costs, risks = {}, {}, {}
        for k, all_points in panel.items():
            np.testing.assert_array_equal([p['arrivals'] for p in all_points], n)
            a = np.array([p['area_s'] for p in all_points])
            b = np.array([p['max_boundary'] for p in all_points])
            costs[k], risks[k] = a, b > 10000
            levels[k] = dict(area_s=a.sum(), area_per_arrival_s=a.sum()/n.sum(),
                finished=sum(p['finished'] for p in all_points),
                finished_s=sum(p['finished_s'] for p in all_points),
                pending_area_s=sum(p['pending_area_s'] for p in all_points),
                median_system_s=np.median(a/n), boundary=sum(p['boundary'] for p in all_points),
                after=sum(p['after'] for p in all_points), peak=b.max(), severe=risks[k].sum(),
                severe_frames=sum(p['severe_frames'] for p in all_points),
                startup_s=sum(p['startup_s'] for p in all_points),
                pulls=sum(p['pulls'] for p in all_points), pull_mbit=sum(p['pull_mbit'] for p in all_points))
            if int(t) == STEPS:
                arm = [r['arms'][k] for r in results]
                levels[k].update(delay_s=sum(r['total'] for r in arm)/n.sum(),
                    drain_over_900s=sum(r['elapsed_physical'] > STEPS*STEP*900+900 for r in arm),
                    changes=sum(r['changes'] for r in arm))
        pairs = {}
        for i, j in combinations(PERIODS, 2):
            delta = costs[j]-costs[i]
            loo = (delta.sum()-delta)/(n.sum()-n)
            pairs[j+'_minus_'+i] = dict(delta_per_arrival_s=delta.sum()/n.sum(),
                by_system_s=delta/n, wins=(delta < 0).sum(), ties=(delta == 0).sum(),
                new_severe=(risks[j] & ~risks[i]).sum(), avoided_severe=(risks[i] & ~risks[j]).sum(),
                leave_one_out_s=[loo.min(), loo.max()])
        snapshots[t] = dict(arrivals=n.sum(), arms=levels, pairs=pairs, settled=int(t) == STEPS)
    return snapshots


def source_hashes(folder):
    meta = OUT/SOURCE/'run.json'
    require(file_hash(meta) == META, 'H6 run metadata')
    src = json.loads(meta.read_bytes())
    now = json.loads((folder/'run.json').read_bytes())
    dll = OUT/'native'/src['dll']
    require(now['dll'] == src['dll'] and file_hash(dll) == NATIVE, 'native source')
    paths = [Path(__file__), ROOT/'training/deployment.py', ROOT/'research/REBUILD192/HOLD.md',
             ROOT/'tests/test_hold192.py', meta, dll, OUT/SOURCE/f'w{AT:05d}.pt']
    for k, v in src['hashes'].items():
        p = next(d/k for d in (ROOT/'training', ROOT/'simulation', ROOT/'simulation/edge192')
                 if (d/k).is_file())
        require(now['hashes'].get(k) == v == file_hash(p), f'changed H6 source {k}')
        paths.append(p)
    return {str(p.resolve().relative_to(ROOT)): file_hash(p) for p in paths}


def main(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--run', required=True)
    parser.add_argument('--workers', type=int, choices=(1,), required=True)
    args = parser.parse_args(argv)
    import torch
    from training.ensemble192 import frozen
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    require(file_hash(OUT/SOURCE/f'w{AT:05d}.pt') == WEIGHT, 'H6 weight')
    out = start(args)
    hashes = source_hashes(out)
    model, checkpoint = frozen(SOURCE, AT)
    require(checkpoint == WEIGHT, 'loaded H6 weight')
    write(out/'design.json', dict(hashes=hashes, checkpoint=checkpoint, split='audit',
          systems=SYSTEMS, calls={k: schedule(k) for k in PERIODS}, steps=STEPS,
          frames_per_step=STEP, checkpoints=CHECKS, verify='independent full ensemble192.run'))
    with torch.no_grad():
        for index in SYSTEMS:
            one(index, model, out)
    require(hashes == source_hashes(out), 'source changed during run')
    records = [json.loads((out/f'{i}.json').read_bytes()) for i in SYSTEMS]
    for r in records:
        for spec in r['files'].values():
            require(file_hash(out/spec['file']) == spec['file_sha256'], 'archive changed')
    data = report(records)
    evidence = {p.name: file_hash(p) for p in sorted(out.glob('*.json'))}
    write(out/'summary.json', dict(systems=SYSTEMS, snapshots=data, json_sha256=evidence,
                                  seconds=perf_counter()-begin))
    print('settled', {k: v['delay_s'] for k, v in data['36']['arms'].items()}, flush=True)
