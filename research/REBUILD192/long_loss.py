"""Offline H3 28-day failure accounting. No model, queue or rollout is run.

python -B -m research.REBUILD192.long_loss --out long_loss_a
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from simulation.catalog192 import BUS, M, draw, key


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/results/REBUILD192'
UPDATES = (48, 512)
N, F = 336, 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text('utf8'))


def encode(data):
    return json.dumps(data, allow_nan=False, default=lambda x:
                      x.tolist() if isinstance(x, np.ndarray) else x.item())


def load(u, i, s):
    d = BASE/f'h3_dev_36_{u}'
    tag = f'h3_duration-{u}-base'
    row = read(d/f'{i}.json')[tag][0]
    path = d/f'{i}_{tag}_0.npz'
    assert (row['seed'], row['steps'], row['split'], row['arm'], row['index'], row['nodes']) == (
        key('dev', i, 'eval'), N, 'dev', 0, i, s.n)
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    f, e, x = a['frames'], a['exposure'], a['x']
    assert x.shape == (N, M, s.n) and f.shape == (N*F, 24)
    assert np.all(x.sum(2) > 0) and np.all((x == 0) | (x == 1))
    np.testing.assert_array_equal(f[:, 0], a['history'].sum((1, 2)))
    # The terminal frame's completed counter includes the drain. Column 4
    # records the pre-drain population while 23 records the final population.
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 23], f[:-1, 4])
    assert f[-1, 23] == 0 and f[-1, 4] == row['drain']
    assert a['hist'].sum() == f[:, 0].sum() == row['requests']
    np.testing.assert_allclose(e.sum(1), f[:, 3].reshape(N, F).sum(1), rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose(e[:, :-1].sum(0), a['resources'][:, 2], rtol=2e-8, atol=1e-6)
    np.testing.assert_allclose([e.sum(), f[:, 2].sum(), f[-1, 20]], row['total'], rtol=2e-8)
    a.update(row=row, tag=tag, file_sha=sha(path), end=np.cumsum(a['count']),
             actual=a['history'].reshape(N, F, 32, 8).sum((1, 2))/7200.,
             prediction=a['rates'].sum(1), copies=x.sum(2))
    assert a['end'][-1] == len(a['paths']) == len(a['logp'])
    return a


def bottleneck(s, a, k):
    """Largest resource by time integral in the step, not the onset frame."""
    e, f = a['exposure'], a['frames']
    h = int(e[k].argmax())
    kind = ('cpu' if h < s.n else 'wire' if h < s.n+s.edges else
            'radio' if h < e.shape[1]-1 else 'activation')
    info = dict(step=k, resource=h, kind=kind, start_active=f[k*F-1, 4] if k else 0,
                residence_s=e[k, h], peak=f[k*F:(k+1)*F, 4].max())
    if kind != 'cpu':
        return info
    old, new, capacity = a['offered'][k, :, h]
    x = a['x'][k]
    pred = a['prediction'][k]
    load = a['load'][k, h]
    info.update(initial=old/capacity, admitted=new/capacity, modeled=load)
    if not x[:, h].any():
        return info
    # In uniform S, forecast CPU work on host h is the sum of service
    # intensities times stage work divided by the stage replica count.
    # Host speed cancels when forming the shares. No exogenous tape generated.
    unit = x[:, h]*s.work[:, h]/a['copies'][k]
    component = unit*pred[BUS]
    j = int(component.argmax())
    b = BUS[j]
    fraction = component[j]/component.sum()
    start_cap = component.sum()/load
    assert .60 <= start_cap/s.rates[h] <= .98
    end = a['end'][k]
    begin = end-a['count'][k]
    seq = a['paths'][begin:end-1]
    np.testing.assert_array_equal(np.sort(seq), np.flatnonzero(x))
    assert a['paths'][end-1] == x.size
    position = np.flatnonzero(seq == j*s.n+h)[0]
    first_cover = max(np.flatnonzero(seq//s.n == i)[0] for i in range(M))
    stop = k+1
    while stop < N and a['offered'][stop, 0, h] > 0:
        stop += 1
    info.update(stage=j, business=b, share=fraction, prior_rate=a['actual'][k-1, b] if k else None,
                predicted_rate=pred[b], observed_rate=a['actual'][k, b],
                prior_copies=a['copies'][k-1, j] if k else None, copies=a['copies'][k, j],
                next_copies=a['copies'][k+1, j] if k+1 < N else None,
                stage_load=load*fraction, mean_supply_stage_load=component[j]*7200./capacity,
                realized_rate_stage_load=unit[j]*a['actual'][k, b]*7200./capacity,
                step_cpu_work_supply=a['offered'][k, 1, :s.n].sum()/a['offered'][k, 2, :s.n].sum(),
                order_one_based=position+1, covered_one_based=first_cover+1, placements=len(seq),
                stop_lp=a['logp'][end-1], cell_lp=a['logp'][begin+position],
                span_end_exclusive=stop, span_cpu_s=e[k:stop, h].sum(),
                span_system_share=e[k:stop, h].sum()/e.sum())
    return info


def describe(s, a):
    f, e, meta = a['frames'], a['exposure'], a['row']
    area = f[:, 3]
    bad = f[:, 4] > 10000
    onsets = np.flatnonzero(bad & ~np.r_[False, bad[:-1]])
    recovery = np.flatnonzero(bad & ~np.r_[bad[1:], False])+1
    episodes = []
    for left, right in zip(onsets, recovery):
        episodes.append(dict(frame=left, end_exclusive=right, peak=f[left:right, 4].max(),
                             area=area[left:right].sum(), event=bottleneck(s, a, left//F)))
    first = episodes[0]['event'] if episodes else None
    initial, admitted, capacity = a['offered'][:, :, :s.n].transpose(1, 0, 2)
    # A cold overload has positive input excess in step 0. Track that
    # resource only while each subsequent step still opens with residual work.
    cold = np.logical_and.accumulate(np.vstack([admitted[0] > capacity[0], initial[1:] > 0]))
    top = e[:, :s.n]
    drain = f[-1, 19]-f[-1, 18]
    p = f[:96]
    components = [top.sum(), e[:, s.n:-33].sum(), e[:, -33:-1].sum(), e[:, -1].sum()]
    np.testing.assert_allclose(sum(components), meta['total'], rtol=2e-8)
    return dict(index=s.index, tag=a['tag'], sha=a['file_sha'], hash=meta['hash'],
        requests=meta['requests'], total_s=meta['total'], delay=meta['delay'], components=components,
        peak=f[:, 4].max(), severe_frames=bad.sum(), first_frame=onsets[0] if episodes else None,
        prior_peak=f[:first['step']*F, 4].max(initial=0) if first else None,
        first=first, episodes=episodes, severe_frame_area=area[bad].sum(),
        first_span_s=first.get('span_cpu_s', 0.) if first else 0.,
        cold_span_s=top[cold].sum(), cold_s=e[0].sum(), cold_count=p[:F, 0].sum(),
        day1_s=p[:, 3].sum(), day1_count=p[:, 0].sum(), day1_peak=p[:, 4].max(),
        area_per_arrival_day1=p[:, 3].sum()/p[:, 0].sum(),
        drain_count=f[-1, 4], drain_s=drain, drain_area_upper=f[-1, 4]*drain,
        cpu_initial_larger_s=top[initial > admitted].sum(),
        cpu_vacated_s=top[a['x'].sum(1) == 0].sum(),
        wire_dominant_steps=((e[:, s.n:-33].sum(1) > top.sum(1))).sum())


def aggregate(records):
    def total(k):
        return sum(r[k] for r in records)
    area, count = total('total_s'), total('requests')
    sums = ('cold_s', 'cold_span_s', 'day1_s', 'first_span_s', 'severe_frame_area',
            'drain_area_upper', 'cpu_initial_larger_s', 'cpu_vacated_s')
    return dict(requests=count, delay=area/count, total_s=area,
                cpu_wire_radio_activation=np.sum([r['components'] for r in records], 0)/count,
                shares={k:total(k)/area for k in sums}, severe_frames=total('severe_frames'),
                severe_systems=sum(bool(r['episodes']) for r in records),
                cold_per_arrival=total('cold_s')/total('cold_count'),
                day1_per_arrival=total('day1_s')/total('day1_count'),
                later_per_arrival=(area-total('day1_s'))/(count-total('day1_count')),
                max_drain_s=max(r['drain_s'] for r in records),
                drain_upper_per_request=total('drain_area_upper')/count)


def controls(s, a):
    """Retrospective specificity check across *every* executed action."""
    x, copies = a['x'], a['copies']
    weights = (x*s.work[None, :])*(a['prediction'][:, BUS]/copies)[:, :, None]
    sums = weights.sum(axis=1, keepdims=True)
    shares = np.divide(weights, sums, out=np.zeros_like(weights), where=sums > 0)
    contribution = shares*a['load'][:, None, :s.n]
    single = contribution*(copies == 1)[:, :, None]
    frames = a['frames'][:, 4]
    peak = frames.reshape(N, F).max(1)
    bad = frames > 10000
    onset = (bad & ~np.r_[False, bad[:-1]]).reshape(N, F).any(1)
    output = []
    for k in range(N):
        j, h = np.unravel_index(single[k].argmax(), single[k].shape)
        output.append(dict(system=s.index, step=k, onset=onset[k], peak=peak[k],
            any_single=(copies[k] == 1).any(), max_host=a['load'][k, :s.n].max(),
            max_single=single[k, j, h], stage=j if single[k, j, h] else None,
            host=h if single[k, j, h] else None, host_admitted=(
                a['offered'][k, 1, h]/a['offered'][k, 2, h] if single[k, j, h] else None)))
    return output


def specificity(rows):
    flagged = [r for r in rows if r['max_single'] > 1]
    return dict(steps=len(rows), any_single=sum(int(r['any_single']) for r in rows),
        any_single_below20=sum(int(r['any_single'] and r['peak'] < 20) for r in rows),
        onset_steps=sum(int(r['onset']) for r in rows),
        host_over1=sum(int(r['max_host'] > 1) for r in rows),
        single_over1=len(flagged), single_over1_onset=sum(int(r['onset']) for r in flagged),
        single_over1_severe=sum(int(r['peak'] > 10000) for r in flagged))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='long_loss_a')
    parser.add_argument('--append-controls', action='store_true',
                        help='recheck an existing audit and add the retrospective screen once')
    args = parser.parse_args()
    if not args.out.startswith('long_loss_') or not args.out.isidentifier():
        parser.error('use a new long_loss_* directory')
    inputs = {}
    for u in UPDATES:
        d = BASE/f'h3_dev_36_{u}'
        run, ckpt = read(d/'run.json'), read(d/'sources.json')[f'h3_duration-{u}-base']
        assert sha(BASE/'h3_duration'/f'w{u:05d}.pt') == ckpt
        assert run['hashes']['catalog192.py'] == sha(ROOT/'simulation/catalog192.py')
        inputs[u] = dict(revision=run['revision'], checkpoint_sha=ckpt, dll=run['dll'], hashes=run['hashes'])
    assert inputs[48]['dll'] == inputs[512]['dll']
    for filename in ('catalog192.py', 'world192.py', 'learn192.py', 'agent192.py', 'validate192.py',
                     'noise192.py', 'forecast192.py', 'management192.py', 'engine.cpp', 'processor.hpp'):
        assert inputs[48]['hashes'][filename] == inputs[512]['hashes'][filename]
    cases = {u: [] for u in UPDATES}
    screen = {u: [] for u in UPDATES}
    comparisons, witness = [], {}
    for i in range(36, 44):
        s = draw('dev', i)  # static work and nominal rates only
        a, b = [load(u, i, s) for u in UPDATES]
        assert a['row']['hash'] == b['row']['hash']
        np.testing.assert_array_equal(a['history'], b['history'])
        np.testing.assert_array_equal(a['offered'][:, 2], b['offered'][:, 2])
        for u, sample in zip(UPDATES, (a, b)):
            info = describe(s, sample)
            cases[u].append(info)
            screen[u].extend(controls(s, sample))
            witness[f'{i}_{u}_frames'] = sample['frames'][:, [0, 1, 3, 4, 18, 19, 23]]
        event = cases[512][-1]['first']
        if event:
            k, j = event['step'], event['stage']
            comparisons.append(dict(index=i, step=k, earlier=bottleneck(s, a, k), later=event,
                                    same_stage_copies_at_48=a['copies'][k, j]))
    totals = {u: aggregate(cases[u]) for u in UPDATES}
    for u in UPDATES:
        summary = read(BASE/f'h3_dev_36_{u}'/'summary.json')['results'][f'h3_duration-{u}-base']
        assert totals[u]['requests'] == summary['requests'] and totals[u]['severe_systems'] == summary['severe']
        np.testing.assert_allclose(totals[u]['delay'], summary['delay'], rtol=1e-12)
    notes = [
        'Development data only. Matched external arrival history and integrated supply, internal states differ.',
        'Zero-based frames and steps, eight frames per step. Frame array columns: arrivals, completions, '
        'elapsed area, pre-drain backlog, nominal time, actual time, final backlog.',
        'Partial windows use area per arrival, not completed cohort latency. Day one was not separately drained.',
        'A severe episode joins consecutive pre-drain frame ends >10000. The event is the largest resource '
        'integral in the onset step. Several episodes may share a step.',
        'First-span shares track the same node until a boundary with no initial work. They include other jobs. '
        'Cold spans start only at step zero with admitted work > integrated supply. Shares overlap.',
        'load and stage_load use forecasts and initial capacity. realized_rate_stage_load substitutes '
        'observed service counts and integrated supply under uniform dispatch and unit job size. It is '
        'not a measured per-stage ledger. Terminal admissions include drain work.',
        'Post-arrival drain area is at most final pre-drain backlog times drain duration.']
    out = BASE/args.out
    report = dict(inputs=inputs, systems=cases, aggregate=totals, matched_steps=comparisons, notes=notes)
    if args.append_controls:
        previous = read(out/'summary.json')
        previous.pop('script_sha')
        assert previous == json.loads(encode(report))
        with np.load(out/'frames.npz', allow_pickle=False) as old:
            for k, v in witness.items():
                np.testing.assert_array_equal(old[k], v)
    else:
        out.mkdir()
        with (out/'frames.npz').open('xb') as f:
            np.savez_compressed(f, **witness)
        (out/'summary.json').write_text(encode(dict(script_sha=sha(Path(__file__)), **report)), 'utf8')
    tab = {u: specificity(rows) for u, rows in screen.items()}
    with (out/'controls.json').open('x', encoding='utf8') as f:
        f.write(encode(dict(script_sha=sha(Path(__file__)), summary_sha=sha(out/'summary.json'),
            counts=tab, deployments=screen, note='Post-hoc. Not an action constraint or a causal estimate.')))
    print(encode(totals))
    print(encode(tab))


if __name__ == '__main__':
    main()
