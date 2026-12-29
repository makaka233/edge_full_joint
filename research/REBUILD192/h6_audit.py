"""Audit H6 mixtures from completed physical records. Never run a rollout or fit.

python -B -m research.REBUILD192.h6_audit --run h6_joint --through 8 --out h6_first_audit
python -B -m research.REBUILD192.h6_audit --run h6_check --through 2 --dev h6_check_eval --out h6_check_audit

The interface run has its own seed and is never scored against H5. The
committed prefix ends at the last requested complete update line. Validation
uses the matching checkpoint after that update; training uses the state before.
"""
import argparse
import io
import json
import math
import os
import subprocess
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import torch

from . import field_audit as field, compatibility as compat, shared_audit as shared
from .learning_curves import require, series, validate, verify_updates
from .paired_runs import ROOT, digest, folder, inspect, read
from simulation.catalog192 import FIRST, key
from training.agent192 import ContextActor, Forecast


H6 = 'h6_joint'
CHECK = 'h6_check'
REV = 'fe993b129e7d712de2e7338bbc04b1fb584a508c'
MANIFEST = 'f439e21d1631aac3b0845400b54352964663cf5555c846b95b17b86da0adc046'
EXTRA = {'observations', 'integration_error'}
KEYS = {'market', 'indices'}
K = 32


def save(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, allow_nan=False, indent=1, default=lambda a: a.tolist())


def address(split, index, purpose):
    """Independent transcription of domain-separated 192-v1 stream addresses."""
    raw = f'192-v1/{split}/{index}/{purpose}'.encode()
    value = int.from_bytes(bytes.fromhex(digest(raw))[:8], 'little')
    require(value == key(split, index, purpose), 'random stream key mismatch')
    return value


def source(meta, h5=False):
    rev, tag = (field.EXPOSURE, field.MANIFEST) if h5 else (REV, MANIFEST)
    require(meta['revision'] == rev and digest(compat.canonical(meta['hashes'])) == tag
            and not meta.get('world_dll'), 'unexpected source revision or manifest')
    require(meta['dll'] == '9a84bd4bcb3fb0518a67.dll'
            and digest((ROOT/'native'/meta['dll']).read_bytes()) == shared.ORIGINAL,
            'wrong native library')
    paths = {}
    for f, sha in meta['hashes'].items():
        prefix = 'simulation/' if f in ('world192.py', 'catalog192.py') else (
            'training/' if f.endswith('.py') else 'simulation/edge192/')
        paths[prefix+f] = sha
    requests = ''.join(f'{rev}:{p}\n' for p in paths).encode()
    stream = io.BytesIO(subprocess.check_output(
        ['git', '--no-replace-objects', 'cat-file', '--batch'], cwd=compat.ROOT, input=requests))
    for path, expected in paths.items():
        record = stream.readline().split()
        require(len(record) == 3 and record[1] == b'blob', f'missing Git source {path}')
        data = stream.read(int(record[2]))
        require(stream.readline() == b'\n' and digest(data) == expected, f'wrong Git bytes {path}')
    require(not stream.read(), 'trailing Git records')
    for path in ('simulation/catalog192.py', 'training/agent192.py', 'training/forecast192.py',
                 'training/ensemble192.py', 'training/bracket192.py'):
        if path in paths:
            require(digest((compat.ROOT/path).read_bytes()) == paths[path], f'local import mismatch {path}')
    return dict(revision=rev, git_files=len(paths), manifest=tag, library=shared.ORIGINAL,
                command=meta['argv'][1:], hashes=meta['hashes'])


def prefix(path, n, seed, budget):
    def lines(file, count):
        with (path/file).open('rb') as f:
            data = [f.readline() for _ in range(count)]
        require(all(line.endswith(b'\n') for line in data), f'uncommitted prefix {file}')
        return data

    logs = lines('updates.jsonl', n)
    data = lines('episodes.jsonl', 4*n)
    plan = dict(steps=12, pairs=2, seed=seed, updates=budget)
    final = path/'summary.json'
    summary = read(final) if n == budget and final.is_file() else None
    verify_updates(logs, series(validate(data, plan, summary), 1))
    updates = [json.loads(line) for line in logs]
    episodes = [json.loads(line) for line in data]
    for u, step in enumerate(updates, 1):
        compat.canonical(step)
        require(step['update'] == u and len(step['pair']) == 2 and step['delta'] > 0
                and math.isclose(step['delta'], .04*step['direction_norm'], abs_tol=1.e-12)
                and all(0 <= p['max_error'] <= 1.e-7 for p in step['pair']), f'bad update {u}')
        for slot, row in enumerate(episodes[4*u-4:4*u]):
            estate = address('fit', seed, ('estate', u, slot//2))
            require((row['split'], row['index'], row['arm'], row['update']) ==
                    ('fit', estate, slot % 2, u), f'bad training order {u} {slot}')
    info = dict(update_sha=digest(b''.join(logs)), episode_sha=digest(b''.join(data)),
                replay_error=max(p['max_error'] for s in updates for p in s['pair']),
                requests=sum(e['requests'] for e in episodes),
                underflow=sum(e['exp_underflow'] for e in episodes))
    return dict(path=path, updates=updates, episodes=episodes, info=info)


def distribution(split, i, counts, mean):
    seed = address(split, i, 'past_counts')
    if not len(counts):
        return mean[None], np.empty(0, dtype=np.int64), []
    choice = np.random.default_rng(seed).choice(len(counts), min(K, len(counts)), replace=False)
    selected = counts[choice].astype(np.float64)
    centers = selected.mean(0)
    zero = np.flatnonzero(centers == 0)
    # Leave a column at the forecast mean if there was no demand in the
    # selected subpopulation, even if nonselected observations are positive.
    expected = np.broadcast_to(mean, selected.shape).copy()
    active = centers > 0
    expected[:, active] *= selected[:, active]/centers[active]
    return expected, choice, zero.tolist()


def fixture():
    """Exercise the actual integration helper without invoking the world."""
    from training.ensemble192 import integrate
    mean = np.arange(1, 9, dtype=float)/7.
    tests = []
    for split in ('fit', 'dev'):
        for n in (0, 2, 32, 37):
            counts = (np.arange(8*n, dtype=np.int64).reshape(n, 8)+1)
            counts[:, 3] = 0
            if n > K:
                _, ids, _ = distribution(split, 83, counts, mean)
                counts[~np.isin(np.arange(n), ids), 3] = 5
            expected, ids, _ = distribution(split, 83, counts, mean)
            market, selected = integrate(split, 83, counts, mean)
            np.testing.assert_array_equal(selected, ids)
            np.testing.assert_array_equal(market, expected)
            np.testing.assert_array_equal(market[:, 3], mean[3])
            tests.append(dict(split=split, n=n, scenario_count=len(market), ids=ids))
    require(not np.array_equal(tests[3]['ids'], tests[7]['ids']), 'undifferentiated random domains')
    return tests


def state(run, u, seed, counts, prior):
    h6 = run['path'].name != field.H5
    raw = (run['path']/f'w{u:05d}.pt').read_bytes()
    data = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    if h6:
        require(data.pop('variant') == 'H6', 'unmarked H6 state')
        stored = data.pop('counts').numpy()
        require(stored.dtype == np.int64 and stored.shape == (2*u, 8), 'bad history shape')
        np.testing.assert_array_equal(stored, counts)
    require((data['seed'], data['update']) == (seed, u), 'wrong checkpoint seed or step')
    fields, err = field.state_fields(data, field.H5)
    actor = torch.cat([a.flatten() for a in data['actor'].values()])
    require(actor.numel() == 3387, 'unexpected Actor dimensions')
    delta = 0.
    if u:
        delta = float((actor-prior).norm())
        require(math.isclose(delta, run['updates'][u-1]['delta'], abs_tol=1.e-12), 'wrong update norm')
    else:
        torch.manual_seed(seed)
        init = ContextActor().state_dict()
        torch.manual_seed(address('fit', seed, 'forecast'))
        forecast = Forecast().state_dict()
        require(shared.tensor_sha(init) == fields['actor']
                and shared.tensor_sha(forecast) == fields['forecast']
                and torch.equal(torch.get_rng_state(), data['torch_rng'])
                and not data['optimizer']['state']
                and all(not torch.count_nonzero(t) for t in data['response'].values()),
                'state does not match fresh random initialization')
        if not h6:
            require(digest(raw) == field.INIT, 'wrong H5 initialization')
    record = dict(sha256=digest(raw), fields=fields, actor_delta=delta, table_error=err)
    return record, actor, data['forecast']


def market_check(a, row, counts):
    split, i = row['split'], row['index']
    mean = a['rates'][0].sum(0)
    require(row['observations'] == len(counts) and 0 <= row['integration_error'] <= 1.e-7,
            'bad integration metadata')
    market, ids = a['market'], a['indices']
    require(ids.dtype == np.int64 and market.dtype == np.float64 and np.isfinite(market).all()
            and (market >= 0.).all() and len(np.unique(ids)) == len(ids)
            and ((ids >= 0) & (ids < len(counts))).all(), 'invalid or future history index')
    expected, selected, zeros = distribution(split, i, counts, mean)
    np.testing.assert_array_equal(ids, selected)
    np.testing.assert_array_equal(market, expected)
    np.testing.assert_allclose(market.mean(0), mean, rtol=1.e-12, atol=1.e-13)
    sample = address(split, i, 'past_counts')
    actions = [address(split, i, ('actor', row['seed'], arm, t))
               for arm in (0, 1) for t in range(row['steps'])]
    streams = actions+[sample, address(split, i, 'arrival'),
                       address('dev' if split == 'fit' else 'fit', i, 'past_counts')]
    require(len(streams) == len(set(streams)), 'random key collision')
    return dict(index=i, split=split, observations=len(counts), scenarios=len(market),
                indices=ids.tolist(), zero_columns=zeros, market_seed=sample,
                mean_error=float(abs(market.mean(0)-mean).max()),
                market_sha=digest(market.tobytes()), actor_key_sha=digest(compat.canonical(actions)))


def tape(path, row, counts=None):
    """Accept only H6's two documented additional fields. Validate the common ledger."""
    inspect(row, path)
    with np.load(path, allow_pickle=False) as z:
        keys = compat.KEYS | (KEYS if counts is not None else set())
        require(len(z.files) == len(keys) and set(z.files) == keys, f'tape fields {path}')
        a = dict(z)
    nodes = row['nodes']
    t, size = row['steps'], 22*nodes
    x, ids, lp, n = (a[k] for k in ('x', 'paths', 'logp', 'count'))
    require(x.shape == (t, 22, nodes) and x.sum(2).all() and np.isin(x, [0, 1]).all()
            and n.shape == (t,) and (n > 0).all() and ids.shape == lp.shape == (n.sum(),)
            and np.isfinite(lp).all() and (lp <= 1.e-10).all() and ((ids >= 0) & (ids <= size)).all()
            and (ids[n.cumsum()-1] == size).all(), 'bad action records')
    packed = ids+np.repeat(np.arange(t)*(size+1), n)
    visits = np.bincount(packed, minlength=t*(size+1)).reshape(t, size+1)
    np.testing.assert_array_equal(visits[:, :-1], x.reshape(t, size))
    np.testing.assert_array_equal(visits[:, -1], 1)
    h, f, res, exp = (a[k] for k in ('history', 'frames', 'resources', 'exposure'))
    require(h.shape == (8*t, 32, 8) and h.dtype == np.int32 and (h >= 0).all()
            and a['rates'].shape == (t, 32, 8) and np.isfinite(a['rates']).all()
            and (a['rates'] >= 0).all() and f[-1, 23] == 0 and f[-1, 4] == row['drain']
            and np.diff(FIRST)@h.sum((0, 1)) == row['decisions'] == a['pairs'][:, :, 0].sum(),
            'bad history or drain')
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(res[:, 0], res[:, 5])
    np.testing.assert_allclose(exp[:, :-1].sum(0), res[:, 2], rtol=2.e-8, atol=1.e-6)
    np.testing.assert_allclose(exp.sum(1), f[:, 3].reshape(t, 8).sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose([*f[-1, 20:23], exp.sum()], row['total'], rtol=2.e-8)
    old, work, cap = a['offered'].transpose(1, 0, 2)
    require((cap > 0).all() and (old[0] == 0).all(), 'bad starting inventory or capacity')
    np.testing.assert_array_equal((old+work)[:, :-32]/cap[:, :-32], a['measured'])
    return a


def identity(row, a):
    return dict(index=row['index'], requests=row['requests'], arrival_hash=row['hash'],
                history=digest(a['history'].tobytes()), capacities=digest(a['offered'][:, 2].tobytes()))


def replay_rates(net, a):
    # Inference only, before using the batch's history to extend counts.
    h = torch.from_numpy(a['history']).float()
    for t, saved in enumerate(a['rates']):
        rate = net(h[None, :8*t], torch.tensor([8*t]))[0]
        np.testing.assert_array_equal(rate.numpy(), saved)


def inspect_pair(runs, u, pair, counts, net):
    info = dict(update=u, pair=pair, sources={})
    first = []
    for run in runs:
        name = run['path'].name
        idx = 4*(u-1)+2*pair
        rows = run['episodes'][idx:idx+2]
        steps, peaks, hashes = [], [], []
        is_h6 = name != field.H5
        for arm, row in enumerate(rows):
            path = run['path']/f"e{u:05d}_{row['index']}_{arm}.npz"
            a = tape(path, row, counts if is_h6 else None)
            hashes.append(digest(path.read_bytes()))
            stamp = identity(row, a)
            require(info.setdefault('external', stamp) == stamp, 'different external inputs')
            require(info.setdefault('rates_sha', digest(a['rates'].tobytes())) == digest(a['rates'].tobytes()),
                    'different forecasts on identical histories')
            if is_h6:
                market = market_check(a, row, counts)
                require(info.setdefault('integration', market) == market, 'arm-specific scenario draw')
                if arm == 0:
                    replay_rates(net, a)
                    new = a['history'][:8].sum((0, 1), dtype=np.int64)
            if u == 1:
                # Check every shared field by dtype, shape, and uncompressed bytes.
                common = {k: (a[k].dtype.str, a[k].shape, digest(a[k].tobytes())) for k in compat.KEYS}
                untimed = {k: v for k, v in row.items() if k not in compat.TIMING | EXTRA}
                evidence = dict(episode=digest(compat.canonical(untimed)), arrays=common)
                if is_h6:
                    first.append(evidence)
                else:
                    require(first[arm] == evidence, 'different first trajectory or ledger')
            steps.append(a['exposure'].sum(1))
            peaks.append(a['frames'][:, 4].reshape(-1, 8).max(1))
        logged = run['updates'][u-1]['pair'][pair]
        gap = (steps[0]-steps[1])[::-1].cumsum()[::-1]
        np.testing.assert_array_equal(-np.diff(np.r_[gap, 0]), logged['source_area_gap'])
        np.testing.assert_array_equal(np.maximum(*peaks) > 10000, logged['severe'])
        info['sources'][name] = hashes
    if u == 1:
        info['first_records'] = first
    return new, info


def development(names, run, states, counts):
    evidence = []
    source_run = run['path'].name
    for name in names:
        root = folder(name)
        meta = read(root/'run.json')
        args = meta['argv']
        require(args[1:8] == ['study192', 'ensemble', 'validate', '--run', name, '--source', source_run]
                and meta['dll'] == run['meta']['dll'] and meta['hashes'] == run['meta']['hashes'],
                'different validation version or source')
        first, num, steps = (int(args[args.index('--'+arg)+1]) for arg in ('first', 'systems', 'steps'))
        sources = read(root/'sources.json')
        summary = read(root/'summary.json')['results']
        at = [int(x) for x in args[args.index('--at')+1:]]
        require(set(sources) == set(summary) == {f'{source_run}-{k}-base' for k in at}, 'bad dev labels')
        for i in range(first, first+num):
            original = None
            rows = read(root/f'{i}.json')
            require(rows.keys() == sources.keys(), 'incomplete dev system')
            for u in at:
                label = f'{source_run}-{u}-base'
                require(0 <= u < len(states) and sources[label] == states[u][source_run]['sha256'],
                        'unknown validation checkpoint')
                row, = rows[label]
                require((row['index'], row['split'], row['seed'], row['arm'], row['steps'], row['update'])
                        == (i, 'dev', address('dev', i, 'eval'), 0, steps, None), 'bad validation key')
                path = root/f'{i}_{label}_0.npz'
                rollout = tape(path, row, counts[:2*u])
                stamp = identity(row, rollout)
                require(original is None or stamp == original, 'external validation inputs changed')
                original = stamp
                market = market_check(rollout, row, counts[:2*u])
                evidence.append(dict(run=name, at=u, sha=digest(path.read_bytes()),
                                     external=stamp, integration=market))
    return evidence


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--run', choices=(CHECK, H6), default=H6)
    parser.add_argument('--through', type=int)
    parser.add_argument('--out', required=True)
    parser.add_argument('--dev', nargs='*', default=[])
    args = parser.parse_args()
    destination = folder(args.out)
    require(not destination.exists(), 'output already exists')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    formal = args.run == H6
    seed, budget = (192941, 1536) if formal else (192981, 2)
    path = folder(args.run)
    meta = read(path/'run.json')
    require(meta['argv'][1:] == ['study192', 'ensemble', 'learn', '--run', args.run, '--seed',
                                str(seed), '--steps', '12', '--pairs', '2', '--updates', str(budget),
                                '--workers', '4'], 'unexpected H6 command')
    versions = {args.run: source(meta)}
    through = args.through
    if through is None:
        with (path/'updates.jsonl').open('rb') as f:
            through = sum(line.endswith(b'\n') for line in f)
    require(1 <= through <= budget, 'prefix outside training budget')
    fresh = prefix(path, through, seed, budget)
    fresh['meta'] = meta
    runs = [fresh]
    if formal:
        h5 = folder(field.H5)
        original = read(h5/'run.json')
        versions[field.H5] = source(original, h5=True)
        require(original['argv'][1:] == ['study192', 'field', '--run', field.H5, '--seed', str(seed),
                '--steps', '12', '--pairs', '2', '--updates', str(budget), '--workers', '4',
                '--context', '--extend', '--metered', '--work'], 'unexpected H5 command')
        require(all(meta['hashes'].get(k) == v for k, v in original['hashes'].items()),
                'different shared source files')
        runs.append(prefix(h5, through, seed, budget))
        updates = [{k:v for k,v in run['updates'][0].items() if k not in field.UPDATE_TIMES}
                   for run in runs]
        require(compat.canonical(updates[0]) == compat.canonical(updates[1]),
                'different first update metrics or gradient evidence')
        for a, b in zip(fresh['updates'], runs[1]['updates'], strict=True):
            require(all(a[k] == b[k] for k in ('rates', 'demand_loss')), 'different predictor metrics')
    probes = fixture()
    counts = np.empty((0, 8), dtype=np.int64)
    net = Forecast().eval()
    states, samples, vectors = [], [], {}
    for u in range(through+1):
        if u:
            batch = []
            for pair in range(2):
                new, info = inspect_pair(runs, u, pair, counts, net)
                batch.append(new)
                samples.append(info)
            # Exactly one count vector per system, only after BOTH systems.
            counts = np.concatenate([counts, np.stack(batch)])
        report = dict(update=u, counts_sha=digest(counts.tobytes()), observations=len(counts))
        for run in runs:
            name = run['path'].name
            record, actor, forecast = state(run, u, seed, counts, vectors.get(name))
            report[name] = record
            vectors[name] = actor
            if name == args.run:
                net.load_state_dict(forecast)
        if formal:
            a, b = report[H6]['fields'], report[field.H5]['fields']
            diff = sorted(k for k in a if a[k] != b[k])
            require(not set(diff).intersection(('forecast', 'optimizer', 'torch_rng', 'seed', 'update')),
                    f'forecast or RNG mismatch at {u}')
            require(u > 1 or not diff, f'different shared initialization or first update at {u}')
            report.update(different_fields=diff, actor_distance=float((vectors[H6]-vectors[field.H5]).norm()))
        states.append(report)
    validation = development(args.dev, fresh, states, counts)
    fields = [r['integration'] for r in samples]
    summary = dict(run=args.run, seed=seed, through=through, comparison=field.H5 if formal else None,
        formal_prefix=formal, runs={r['path'].name: r['info'] for r in runs}, systems=len(samples),
        dev_records=len(validation), observations=len(counts), scenarios_max=max(q['scenarios'] for q in fields),
        max_mean_error=max(q['mean_error'] for q in fields),
        integration_replay_max=max(e['integration_error'] for e in fresh['episodes']),
        actual_zero_columns=sum(len(q['zero_columns']) for q in fields),
        first_differing_shared_checkpoint=next((r['update'] for r in states if r.get('different_fields')), None),
        fixture=probes, source=versions, script=digest(Path(__file__).read_bytes()),
        notes='Each history array, forecast, integrated capacity and arrival digest is paired. '
              'The archived market is reconstructed from exactly two past first-step count vectors '
              'per committed update. No queue, gradient, or physical simulation was rerun. '
              'The replay tolerances refer to recorded training checks. Keys and indices are '
              'independently reconstructed; actual individual actor random words were not archived. '
              'Interface and formal runs use different seeds and are never paired.',
        elapsed_s=time.perf_counter()-start)
    destination.mkdir()
    save(destination/'states.json', states)
    save(destination/'samples.json', samples)
    save(destination/'development.json', validation)
    save(destination/'summary.json', summary)
    print(destination, {k:v for k,v in summary.items() if k not in ('notes', 'source', 'fixture')})


if __name__ == '__main__':
    with torch.inference_mode():
        main()
