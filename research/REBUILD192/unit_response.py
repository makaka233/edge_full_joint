"""Fixed H3-512 response readouts on previously executed deployments only.

python -B -m research.REBUILD192.unit_response --out unit_response_a

No policy evaluation, parameter fitting or physical simulation. Only fork arms
share full warm state. Training pairs share external inputs, not prior decisions.
H1 denotes the specified analytic formula on F512, not any H1 checkpoint.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

for keyname in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[keyname] = '1'
import numpy as np
import torch
from scipy.stats import spearmanr

from simulation.catalog192 import key
from training.agent192 import work_readout


BASE = Path(__file__).resolve().parents[2]/'runs/results/REBUILD192'
TRAIN = BASE/'h3_duration'
FORK = BASE/'fork512_a'
SOURCES = {}
METHODS = ('F', 'H1', 'xF', 'H1_grid')
TARGETS = ('cpu', 'wire', 'cpu_wire', 'all_by_cpu_wire')


def source(path):
    b = path.read_bytes()
    SOURCES[path.relative_to(BASE.parents[2]).as_posix()] = hashlib.sha256(b).hexdigest()
    return b


def save(path, obj):
    with path.open('x', encoding='utf8') as fd:
        json.dump(obj, fd, allow_nan=False, default=lambda x: x.tolist(), indent=1)


def ledger(path):
    with np.load(io.BytesIO(source(path)), allow_pickle=False) as z:
        names = ('frames', 'history', 'rates', 'load', 'exposure', 'offered')
        return {k: z[k] for k in names if k in z}


def model():
    b = source(TRAIN/'w00512.pt')
    meta = json.loads(source(TRAIN/'run.json'))
    assert '--metered' in meta['argv'] and '--context' in meta['argv']
    digest = hashlib.sha256(b).hexdigest()
    assert digest == json.loads(source(FORK/'summary.json'))['weight']
    state = torch.load(io.BytesIO(b), map_location='cpu', weights_only=True)
    assert state['update'] == 512 and state['seed'] == 192941
    fit = state['response']
    table = fit['table'].numpy()
    knots = np.arange(32)/32.
    grid = np.arange(513)
    np.testing.assert_allclose(np.maximum(0., grid[:, None]/512.-knots)@fit['coef'].numpy().T,
                               table.T, rtol=1.e-12, atol=1.e-12)
    # Positive-part hinge Gram diagonal gives an upper bound for each
    # historical metered workload, not a lower bound on support density.
    u = (knots+np.sqrt(fit['gram'].numpy().diagonal(axis1=1, axis2=2))).min(1)
    assert np.all(u < 1)
    bound = u/(1.-u)
    grid_h1 = work_readout(table)

    def score(x, r):
        assert np.all(x >= 0) and np.isfinite(x).all()
        v = 512.*x/(1+x)
        f = np.interp(v, grid, table[r])
        raw = np.expm1(np.maximum(f, 0.))
        # Continuous extension of the analytic H1 expression at zero.
        h = x*np.log1p(np.divide(raw, x, out=np.zeros_like(raw), where=x > 0))
        return np.stack([f, h, x*f, np.interp(v, grid, grid_h1[r])], axis=-1)

    return score, bound, dict(checkpoint=digest, training_revision=meta['revision'],
                              metered_training_upper=bound)


def evaluate(a, n, score, bound, entry, history):
    """Arrays are observation by resource, or observation by frame by channel."""
    load, area, frames = a['load'], a['exposure'], a['frames']
    assert load.ndim == area.ndim == 2 and area.shape[1] == load.shape[1]+33
    assert np.isfinite(area).all() and np.all(area >= 0)
    np.testing.assert_allclose(area.sum(1), frames[:, :, 3].sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_array_equal(history.sum((2, 3)), frames[:, :, 0])
    d = dict(peak=frames[:, :, 4].max(1), start=entry, requests=history.sum((1, 2, 3)),
             total=area.sum(1))
    for r, sl in enumerate((slice(0, n), slice(n, load.shape[1]))):
        x = load[:, sl]
        y = area[:, sl]
        z = score(x, r)
        name = TARGETS[r]
        d[name] = y.sum(1)
        d[name+'_score'] = z.sum(1)
        d[name+'_resources'] = np.full(len(x), x.shape[1])
        d[name+'_peak'] = x.max(1)
        d[name+'_outside'] = (x > bound[r]).sum(1)
        d[name+'_area_outside'] = (y*(x > bound[r])).sum(1)
        d[name+'_area_zero'] = (y*(x == 0)).sum(1)
    return d


def forks(score, bound):
    result = {}
    for i in (37, 39, 40, 42):
        meta = json.loads(source(FORK/f'{i}.json'))
        _, t, stage, _ = meta['case']
        arms = meta['rows']
        assert len(arms) == 65 and len({r['hash'] for r in arms}) == 1
        old = ledger(BASE/f'h3_dev_36_512/{i}_h3_duration-512-base_0.npz')
        first = old['frames'][t*8-1, 4]
        n = None
        data = []
        for arm, row in enumerate(arms):
            path = FORK/f'{i}_{arm}.npz'
            b = source(path)
            with np.load(io.BytesIO(b), allow_pickle=False) as z:
                if n is None:
                    n = z['x'].shape[1]
                assert z['x'][stage].sum() == row['count'] and arm == row['arm']
                np.testing.assert_array_equal(z['rates'], old['rates'][t])
                np.testing.assert_array_equal(z['history'], old['history'][8*t:8*t+8])
                np.testing.assert_allclose(z['exposure'].sum(), row['area'])
                assert z['frames'][:, 4].max() == row['backlog'] and z['frames'][-1, 23] == 0
                data.append({k: z[k] for k in ('load', 'exposure', 'frames', 'history')})
        a = {k: np.stack([b[k] for b in data]) for k in data[0]}
        d = evaluate(a, n, score, bound, np.repeat(first, len(arms)), a['history'])
        d.update(arm=np.arange(len(arms)), replicas=np.array([r['count'] for r in arms]))
        result[i] = d
    return result


def episodes(score, bound):
    # The active run can append later updates. Only record the immutable
    # 513..768 subset of the append-only ledger, never its changing tail.
    rows = {}
    h = hashlib.sha256()
    with (TRAIN/'episodes.jsonl').open('rb') as fd:
        for line in fd:
            r = json.loads(line)
            u = r['update']
            if u > 768:
                break
            if u >= 513:
                h.update(line)
                idx = (u, r['index'], r['arm'])
                assert idx not in rows
                rows[idx] = r
    assert len(rows) == 256*4
    SOURCES['h3_duration/episodes.jsonl lines for updates 513..768'] = h.hexdigest()
    collected = []
    for u in range(513, 769):
        for pair in range(2):
            i = key('fit', 192941, ('estate', u, pair))
            r0 = rows[u, i, 0]
            n = r0['nodes']
            for arm in range(2):
                r = rows[u, i, arm]
                assert (r['seed'], r['split'], r['steps'], r['nodes'], r['hash']) == (
                    192941, 'fit', 12, n, r0['hash'])
                a = ledger(TRAIN/f'e{u:05d}_{i}_{arm}.npz')
                assert a['frames'][-1, 23] == 0 and not a['offered'][0, 0].any()
                np.testing.assert_allclose(a['exposure'].sum(), r['total'], rtol=2.e-8)
                if arm == 0:
                    previous = a
                else:
                    for name in ('history', 'rates'):
                        np.testing.assert_array_equal(previous[name], a[name])
                    np.testing.assert_array_equal(previous['offered'][:, 2], a['offered'][:, 2])
                a['frames'] = a['frames'].reshape(12, 8, 24)
                start = np.r_[0, a['frames'][:-1, -1, 4]]
                d = evaluate(a, n, score, bound, start, a['history'].reshape(12, 8, 32, 8))
                d.update(update=np.repeat(u, 12), arm=np.repeat(arm, 12), pair=np.repeat(pair, 12),
                         index=np.full(12, i, dtype='uint64'), t=np.arange(12))
                collected.append(d)
    return {k: np.concatenate([d[k] for d in collected]) for k in collected[0]}


def gap(a, b):
    """Bounded relative difference. Neither proxy is in units of seconds."""
    return np.divide(2*(b-a), b+a, out=np.zeros_like(b, dtype=float), where=(b+a) != 0.)


def cut(x):
    return np.quantile(x, [.1, .5, .9]) if len(x) else None


def compare(y, z, left, right):
    a, b = y[left], y[right]
    e, g = z[left], z[right]
    true, pred = gap(a, b), gap(e, g)
    sign = np.sign(true)
    # Rotate by the true sign. Negative bias means attenuation or inversion.
    bias = pred * sign[:, None] - np.abs(true[:, None])
    keep = a != b
    material = np.maximum(a, b) >= 1.1*np.minimum(a, b)
    good = (pred*sign[:, None]) > 0
    data = dict(pairs=len(a), truth_ties=(~keep).sum(), material=(keep & material).sum(),
                truth_gap_p1090=cut(np.abs(true[keep])), methods={})
    for k, name in enumerate(METHODS):
        ok = good[:, k]
        diff = bias[keep, k]
        w = np.abs(b-a)
        data['methods'][name] = dict(
            correct=ok.sum(), flat=np.sum((pred[:, k] == 0) & keep),
            accuracy=ok[keep].mean() if keep.any() else None,
            correct_material=ok[keep & material].sum(),
            accuracy_material=ok[keep & material].mean() if (keep & material).any() else None,
            fraction_cost_gap_correct=w[ok].sum()/w.sum() if w.sum() else None,
            absolute_bias_p1090=cut(np.abs(diff)), signed_bias_p1090=cut(diff),
            beats_F=np.sum(ok & ~good[:, 0]), loses_F=np.sum(good[:, 0] & ~ok))
    return data


def report(d, left, right):
    if not len(left):
        return dict(pairs=0)
    indices = np.unique(np.r_[left, right])
    out = dict(pairs=len(left), distinct_arms=len(indices), targets={}, support={})
    for target in TARGETS[:2]:
        arr = lambda suffix: d[target+suffix][indices]
        real = d[target][indices]
        out['support'][target] = dict(
            resources=arr('_resources').sum(), beyond=arr('_outside').sum(),
            steps_beyond=np.sum(arr('_outside') > 0), peak_p1090=cut(arr('_peak')),
            area_outside_share=arr('_area_outside').sum()/real.sum() if real.sum() else None,
            area_zero_input_share=arr('_area_zero').sum()/real.sum() if real.sum() else None)
    for name in TARGETS:
        if name in TARGETS[:2]:
            y, z = d[name], d[name+'_score']
        else:
            y = d['total'] if name == TARGETS[3] else d['cpu']+d['wire']
            z = d['cpu_score']+d['wire_score']
        result = compare(y, z, left, right)
        if 't' not in d and len(indices) > 2:
            result['spearman'] = {
                method: float(spearmanr(y[indices], z[indices, k]).statistic)
                if np.ptp(y[indices]) and np.ptp(z[indices, k]) else None
                for k, method in enumerate(METHODS)}
        out['targets'][name] = result
    return out


def strata(d, a, b, train):
    peak = np.maximum(d['peak'][a], d['peak'][b])
    start = np.maximum(d['start'][a], d['start'][b])
    severe = peak > 10000
    both = np.minimum(d['peak'][a], d['peak'][b]) > 10000
    groups = dict(all=np.ones(len(a), bool), strict=peak <= 20, middle=(peak > 20) & ~severe,
                  severe=severe, one_severe=severe & ~both, both_severe=both)
    if train:
        groups.update(strict_entry_and_step=(peak <= 20) & (start <= 20),
                      entered_severe=severe & (start <= 10000), inherited_severe=severe & (start > 10000),
                      recovery=(start > 10000) & ~severe)
    return {key: report(d, a[sel], b[sel]) for key, sel in groups.items()}


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--out', required=True)
    name = p.parse_args().out
    if not name.startswith('unit_response_') or Path(name).name != name:
        raise ValueError('use a new unit_response_* directory')
    dst = BASE/name
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    source(Path(__file__).resolve())
    source(BASE.parents[2]/'training/agent192.py')
    source(BASE.parents[2]/'simulation/catalog192.py')
    score, bound, info = model()
    fr = forks(score, bound)
    fork_stats = {}
    for i, d in fr.items():
        a, b = np.triu_indices(len(d['arm']), 1)
        fork_stats[i] = dict(all_65=strata(d, a, b, False),
                             independent_64=strata(d, a[a > 0], b[a > 0], False))
    tr = episodes(score, bound)
    a, b = (np.flatnonzero(tr['arm'] == j) for j in (0, 1))
    assert len(a) == len(b) == 6144
    for k in ('t', 'update', 'index', 'pair', 'requests'):
        np.testing.assert_array_equal(tr[k][a], tr[k][b])
    t = tr['t'][a]
    hot = t > 0
    split = tr['update'][a] <= 640
    sel = dict(cold=t == 0, hot=hot, hot_no_drain=hot & (t < 11), hot_drain=t == 11,
               hot_513_640=hot & split, hot_641_768=hot & ~split)
    train_stats = {k: strata(tr, a[v], b[v], True) for k, v in sel.items()}
    notes = dict(
        methods=METHODS,
        analytic='F is the frozen response to predicted load. H1 is x log1p(expm1(max(0,F))/x), '
                 'zero at x=0. xF multiplies F by x. H1_grid checks native H1 interpolation.',
        target='CPU and directed wire scores separately and added, also vs all area including radio '
               'and image waits. The last step and all forks include drain. Sum over physical resources.',
        scope='Fork arms share a state. Arm 0 is selected. Within-system pairs are dependent. '
              'Training arm pairs share external inputs and start together at t=0 only. Policies evolve '
              'after update 512, only the offline response table stays frozen. No causal policy test.',
        metrics='Truth ties excluded. Score ties count as misses. Material requires max >= 1.1 min. '
                'Bias is the predicted symmetric relative difference 2(b-a)/(b+a) oriented to the '
                'true sign minus the absolute true symmetric difference, negative for attenuation '
                'or reversal. Quantiles 10/50/90%. Scores have no fixed conversion to seconds.',
        strata='Strict means both eight-frame end-backlogs <=20. Severe means any >10000. '
               'Entered/inherited refer to starting backlog, not the first incident in an episode. '
               'Report support for unique arms participating, not replicated pairs.')
    dst.mkdir()
    np.savez_compressed(dst/'observations.npz', **tr,
                        **{f'fork{i}_{k}': v for i, d in fr.items() for k, v in d.items()})
    save(dst/'sources.json', SOURCES)
    save(dst/'summary.json', dict(model=info, notes=notes, train=train_stats, fork=fork_stats))
    print(dst, info)
    for mode in ('cold', 'hot', 'hot_no_drain', 'hot_drain'):
        print(mode, {k: v['pairs'] for k, v in train_stats[mode].items()})


if __name__ == '__main__':
    main()
