"""Read-only audit of REBUILD192 rollout archives, with no model or simulator imports.

python -B research/REBUILD192/signed_audit.py --fit h2_signed --dev h2_dev --name h2_inspection_a

The sealed NPZs contain integrated per-resource overhead, arriving work, and
forecast-based loads. They do not contain the per-step stage-node exposures,
per-frame capacities or conditional probabilities of unchosen cells.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / 'runs/results/REBUILD192'
STAGE_SERVICE = np.repeat(np.arange(8), [2, 3, 3, 3, 3, 3, 3, 2])
KINDS = ('cpu', 'wire', 'radio', 'startup')
BUCKETS = ('new_visible', 'new_not_visible', 'carry_cross', 'carry_larger', 'other')


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False,
                      default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item())


def inputs(fit, dev, tail):
    if fit:
        rows = [json.loads(s) for s in (ROOT/fit/'episodes.jsonl').read_text('utf8').splitlines()]
        steps = sorted({r['update'] for r in rows})
        if len(steps) < 2*tail:
            raise ValueError('overlapping first and last training blocks')
        for r in rows:
            u, i, a = r['update'], r['index'], r['arm']
            label = 'first' if u in steps[:tail] else ('last' if u in steps[-tail:] else 'middle')
            yield [fit, f'{fit}/{label}'], i, a, u, ROOT/fit/f'e{u:05d}_{i}_{a}.npz', r
    if dev:
        for path in sorted((ROOT/dev).glob('*.npz')):
            i, name = path.stem.split('_', 1)
            g, a = name.rsplit('_', 1)
            yield [f'{dev}/{g}'], int(i), int(a), None, path, None


def examine(t, record, group, case, step_file, alert_file):
    x, exposure = t['x'], t['exposure']
    steps, stages, n = x.shape
    hist, rates, frames = t['history'], t['rates'], t['frames']
    need = hist.reshape(steps, 8, 32, 8).sum(axis=1)
    estimated = rates*7200
    area = exposure[:, :n]
    load = t['load']
    wired_end = load.shape[1]
    initial, admitted, capacity = t['offered'].transpose(1, 0, 2)
    total_work = (initial+admitted)/capacity
    np.testing.assert_allclose(total_work[:, :wired_end], t['measured'], atol=1e-13, rtol=1e-13)
    assert exposure.shape == (steps, wired_end+33)
    assert int(hist.sum()) == int(frames[:, 0].sum()) == int(frames[:, 1].sum())
    assert frames[-1, 23] == 0 and (x.sum(2) > 0).all()
    assert np.all(x.sum((1, 2))+1 == t['count'])
    np.testing.assert_allclose(exposure.sum(1), frames[:, 3].reshape(steps, 8).sum(1),
                               rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose(exposure.sum(), frames[-1, 20], rtol=2e-8)
    if record is not None:
        np.testing.assert_allclose(exposure.sum(), record['total'], rtol=2e-8)
        assert hist.sum() == record['requests']
    pairs = t['pairs']
    np.testing.assert_allclose(pairs[:, :, 1].sum(), area.sum(), rtol=2e-8)
    stage = pairs[:, :, 1].sum(1)
    i, j = np.unravel_index(pairs[:, :, 1].argmax(), pairs.shape[:2])
    episodes = dict(**case, requests=hist.sum(), seconds=exposure.sum(),
                    delay=exposure.sum()/hist.sum(), backlog=frames[:, 4].max(),
                    cold_service_forecast=estimated[0].sum(0)/7200,
                    cold_cpu_per_arrival=area[0].sum()/need[0].sum(),
                    cold_peak=frames[:8, 4].max(),
                    stage_cpu_s=stage, stage_copies=x.sum((0, 2))/steps,
                    top_cpu_stage=i, top_cpu_host=j, top_pair_cpu_s=pairs[i, j, 1],
                    cross_s=pairs[:, :, 3].sum(), contested_s=pairs[:, :, 2].sum())
    pred = load[:, :n]
    old, new = initial[:, :n]/capacity[:, :n], admitted[:, :n]/capacity[:, :n]
    # Exhaustive accounting by node-period. "Visible" compares two different
    # quantities, modeled new flow at start capacity vs realized admissions
    # over integrated capacity. It is not a causal decomposition of error.
    hot, warn = new > 1, pred > 1
    # Label the same node until the first subsequent boundary at which no
    # residual CPU work remains. This does not track individual requests.
    cold_span = np.logical_and.accumulate(np.vstack([hot[0], old[1:] > 0]), axis=0)
    episodes.update(cold_hot=hot[0].any(), cold_span_cpu_s=area[cold_span].sum())
    flags = np.select([hot & warn, hot, total_work[:, :n] > 1, old > new], [0, 1, 2, 3], 4)
    replica = x.sum(2)
    for k in range(steps):
        truth = need[k].sum(0)
        guess = estimated[k].sum(0)
        cpu = area[k]
        parts = [cpu.sum(), exposure[k, n:wired_end].sum(),
                 exposure[k, wired_end:-1].sum(), exposure[k, -1]]
        node = cpu.argmax()
        cpu_capacity = capacity[k, :n]
        peak = frames[k*8:(k+1)*8, 4].max()
        period = 'cold' if k == 0 else 'later'
        row = dict(requests=truth.sum(), steps=1, over10k=int(peak > 10000),
                   copies=replica[k].sum(), predicted_requests=guess.sum(),
                   total_abs_error=abs(truth.sum()-guess.sum()),
                   service_abs_error=np.abs(truth-guess).sum(),
                   cell_abs_error=np.abs(need[k]-estimated[k]).sum(),
                   cpu_nodes=n, new_hot=hot[k].sum(), model_hot=warn[k].sum(),
                   both_hot=(hot[k] & warn[k]).sum(), hot_steps=hot[k].any().item(),
                   model_hot_steps=warn[k].any().item(),
                   new_work=admitted[k, :n].sum(), cpu_supply=cpu_capacity.sum(),
                   unplugged_cpu_s=cpu[x[k].sum(0) == 0].sum(),
                   aggregate=admitted[k, :n].sum()/cpu_capacity.sum(),
                   cpu_largest_s=cpu[node], old_larger_s=cpu[old[k] > new[k]].sum(),
                   **dict(zip(KINDS, parts)),
                   **{name: cpu[flags[k] == idx].sum() for idx, name in enumerate(BUCKETS)})
        for label in group:
            record_period(label, period, row)
        step_file.write(encode(dict(**case, step=k, **row, peak=peak, top_cpu=node,
                                    forecast=guess/7200, demand=truth/7200))+'\n')
        for h in np.flatnonzero(warn[k] | hot[k] | (total_work[k, :n] > 1) |
                               (np.arange(n) == node)):
            hosted = np.flatnonzero(x[k, :, h])
            # The service ratios bound the change of modeled CPU work if all
            # stage intensities alone were replaced by ex-post service counts.
            # They cannot predict CPU admissions for jobs crossing periods.
            svc = STAGE_SERVICE[hosted]
            corrected = None
            if len(svc) and np.all(guess[svc] > 0):
                ratio = truth[svc]/guess[svc]
                corrected = [pred[k, h]*ratio.min(), pred[k, h]*ratio.max()]
            alert_file.write(encode(dict(**case, step=k, host=h, cpu_s=cpu[h],
                bucket=BUCKETS[flags[k, h]], initial=old[k, h], admitted=new[k, h],
                modeled=pred[k, h], service_only_bounds=corrected, stages=hosted,
                copies=replica[k, hosted], expected=guess[svc]/7200,
                observed=truth[svc]/7200))+'\n')
    return episodes


periods = defaultdict(list)


def record_period(label, period, row):
    periods[label, 'all'].append(row)
    periods[label, period].append(row)


def summarize(rows):
    z = Counter()
    for row in rows:
        z.update(row)
    total = sum(z[k] for k in KINDS)
    np.testing.assert_allclose(sum(z[k] for k in BUCKETS), z['cpu'], rtol=2e-12)
    return dict(steps=z['steps'], requests=z['requests'], seconds=total,
                area_per_arrival=total/z['requests'],
                component_seconds_per_arrival={k: z[k]/z['requests'] for k in KINDS},
                cpu_area_share={k: z[k]/z['cpu'] for k in BUCKETS},
                removed_node_share=z['unplugged_cpu_s']/z['cpu'],
                old_larger_share=z['old_larger_s']/z['cpu'],
                peak_node_share=z['cpu_largest_s']/z['cpu'],
                predicted_ratio=z['predicted_requests']/z['requests'],
                wape={k: z[k+'_abs_error']/z['requests'] for k in ('total', 'service', 'cell')},
                average_copies=z['copies']/z['steps'], steps_over10k=z['over10k'],
                nodes=z['cpu_nodes'], new_hot=z['new_hot'], model_hot=z['model_hot'],
                both_hot=z['both_hot'], steps_new_hot=z['hot_steps'],
                steps_model_hot=z['model_hot_steps'],
                cpu_work_supply=z['new_work']/z['cpu_supply'],
                max_cpu_work_supply=max(r['aggregate'] for r in rows))


def stats(label, eps):
    cpu = np.sum([r['stage_cpu_s'] for r in eps], axis=0)
    strata = {}
    for flag in (False, True):
        sample = [e for e in eps if e['cold_hot'] == flag]
        if sample:
            seconds = sum(e['seconds'] for e in sample)
            strata['first_overload' if flag else 'no_first_overload'] = dict(
                episodes=len(sample), delay=seconds/sum(e['requests'] for e in sample),
                over10k=sum(int(e['backlog'] > 10000) for e in sample),
                share=seconds/sum(e['seconds'] for e in eps))
    return dict(episodes=len(eps), over10k=sum(int(e['backlog'] > 10000) for e in eps),
                first_step_strata=strata,
                distinct_cold_forecasts=len({tuple(e['cold_service_forecast']) for e in eps}),
                cold_span_cpu_share_of_total=sum(e['cold_span_cpu_s'] for e in eps) /
                                             sum(e['seconds'] for e in eps),
                median_delay=np.median([r['delay'] for r in eps]),
                stage_cpu_share=cpu/cpu.sum(),
                average_stage_copies=np.mean([r['stage_copies'] for r in eps], axis=0),
                cross_cpu_share=sum(r['cross_s'] for r in eps)/cpu.sum(),
                contested_cpu_share=sum(r['contested_s'] for r in eps)/cpu.sum(),
                **{p: summarize(periods[label, p]) for p in ('all', 'cold', 'later')
                   if (label, p) in periods})


def cold_pairs(episodes):
    by_key = defaultdict(dict)
    for e in episodes:
        by_key[e['system'], e['update']][e['arm']] = e
    counts = Counter()
    discordant = []
    for (system, update), pair in by_key.items():
        if set(pair) != {0, 1}:
            raise ValueError('incomplete training pair')
        a, b = pair[0], pair[1]
        np.testing.assert_array_equal(a['cold_service_forecast'], b['cold_service_forecast'])
        if a['cold_hot'] == b['cold_hot']:
            counts['both_hot' if a['cold_hot'] else 'neither_hot'] += 1
            continue
        high, low = (a, b) if a['cold_hot'] else (b, a)
        counts['one_hot'] += 1
        counts['hot_higher_cpu'] += int(high['cold_cpu_per_arrival'] > low['cold_cpu_per_arrival'])
        discordant.append(dict(system=system, update=update, hot_arm=high['arm'],
            cpu_per_arrival_hot_other=[high['cold_cpu_per_arrival'], low['cold_cpu_per_arrival']],
            peak_hot_other=[high['cold_peak'], low['cold_peak']]))
    return dict(counts=counts, discordant=discordant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit')
    parser.add_argument('--dev')
    parser.add_argument('--tail', default=8, type=int)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    if not (args.fit or args.dev) or args.tail <= 0:
        parser.error('supply a fit or dev run and a positive tail')
    if not re.fullmatch(r'h2_inspection_\w+', args.name) or not all(
            s.isidentifier() for s in (args.fit, args.dev) if s):
        parser.error('use run identifiers and a new h2_inspection_* output name')
    out = ROOT/args.name
    out.mkdir()
    groups, shared = defaultdict(list), {}
    with (out/'episodes.jsonl').open('x', encoding='utf8') as eps, \
            (out/'periods.jsonl').open('x', encoding='utf8') as steps, \
            (out/'cpu_alerts.jsonl').open('x', encoding='utf8') as alerts:
        for labels, i, arm, update, path, row in inputs(args.fit, args.dev, args.tail):
            case = dict(group=labels[-1], system=i, arm=arm, update=update, file=path.name)
            with np.load(path, allow_pickle=False) as t:
                identity = (update, i)
                if identity not in shared:
                    shared[identity] = (t['history'], t['offered'][:, 2])
                history, capacity = shared[identity]
                np.testing.assert_array_equal(history, t['history'])
                np.testing.assert_array_equal(capacity, t['offered'][:, 2])
                e = examine(t, row, labels, case, steps, alerts)
                eps.write(encode(e)+'\n')
                for g in labels:
                    groups[g].append(e)
    report = dict(arguments=vars(args), groups={g: stats(g, eps) for g, eps in groups.items()})
    if args.fit:
        report['cold_pairs'] = {g: cold_pairs(eps) for g, eps in groups.items()
                                if g == args.fit or g.startswith(args.fit+'/')}
    # Pair only by the same system and sample key. Preserve all failed runs.
    matched = {}
    for label, episodes in groups.items():
        if args.dev and label.startswith(args.dev+'/'):
            matched[label] = {(e['system'], e['arm']): e for e in episodes}
    comparisons = []
    for left, a in matched.items():
        for right, b in matched.items():
            if left >= right:
                continue
            if a.keys() != b.keys():
                raise ValueError('incomplete dev pairing')
            wins = [a[key]['delay']-b[key]['delay'] for key in a]
            comparisons.append(dict(left=left, right=right, left_wins=sum(int(x < 0) for x in wins),
                                    right_wins=sum(int(x > 0) for x in wins), pairs=len(wins),
                                    median_left_minus_right=np.median(wins)))
    report['dev_pairs'] = comparisons
    (out/'summary.json').write_text(encode(report)+'\n', encoding='utf8')
    for label, g in report['groups'].items():
        v = g['all']
        print(label, g['episodes'], round(v['area_per_arrival'], 5), g['over10k'],
              'hot/model/both', v['new_hot'], v['model_hot'], v['both_hot'])


if __name__ == '__main__':
    main()
