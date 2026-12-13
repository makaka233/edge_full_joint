"""Bounded city physics study using the production engine and fixed test matrices."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .city_budget import budget, feasibility
from .city_bound import static_bound
from .city_layouts import layouts
from .demand import CityDemand, H, FIXED_USER
from .environment import Runner, RUNTIME_IDENTITY
from .native.inputs import CITY_KEY, ENVIRONMENT, SERVICES
from .reward import holding_cost, switch_cost, system_reward

TAIL = ENVIRONMENT['scoring_tail_seconds']
START_HOUR = 0
STEPS = 12
MORNING, EVENING = (8-START_HOUR)//2, (18-START_HOUR)//2
MAX_TIMEOUT = 0.001


def write(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def require(test, msg):
    if not test:
        raise RuntimeError(msg)


def describe(rows):
    ok = rows[~rows['timeout']]
    n, m = len(rows), len(ok)
    delay = ok['e2e'].sum()
    parts = {field + '_ms': float(ok[field].mean()*1000) if m else None
             for field in ('radio', 'first', 'inter', 'cpu')}
    return dict(n=n, timeout=n-m, completed=m, done_s=float(delay), inter_s=float(ok['inter'].sum()),
                penalized_ms=float((delay + 11.5*(n-m))*1000/n) if n else None,
                completed_ms=float(delay*1000/m) if m else None,
                p99_ms=float(np.quantile(ok['e2e'], .99)*1000) if m else None,
                inter_pct=float(100*ok['inter'].sum()/delay) if delay else None,
                colocated_pct=float(100*ok['colocated'].sum()/ok['boundaries'].sum())
                if ok['boundaries'].sum() else None, **parts)


def verify_tables(runner):
    cpu, work, inputs, outputs = runner.physical_tables()
    for actual, ref in zip((cpu, work, inputs), (ENVIRONMENT['cpu'], SERVICES['work'], SERVICES['input'])):
        np.testing.assert_array_equal(actual, ref)
    for j, chain in enumerate(SERVICES['services']):
        np.testing.assert_array_equal(outputs[chain[:-1]], inputs[chain[1:]])
        require(outputs[chain[-1]] == SERVICES['terminal_output_bytes'][j]*8e-6, 'terminal output')
    return np.r_[cpu, ENVIRONMENT['directed_bandwidth_mbps'], np.repeat(ENVIRONMENT['ap_mbps'], 32)]


def digest(rows):
    return sha256(memoryview(rows).cast('B')).hexdigest()


def play(folder, arm, plan, tables, tail, matrices, prefix=None, save_at=()):
    """A fork inherits only terminal rows already observed at its checkpoint."""
    started = time.perf_counter()
    whole = arm.startswith('whole_')
    parts, windows, timeline = [], [], []
    saved = {}
    with closing(Runner()) as r:
        capacity = verify_tables(r)
        if prefix is None:
            r.enable_metrics()
            r.set_layout(matrices[plan[0]])
            r.set_whole_chain(whole)
        else:
            path, parts, windows, timeline = prefix
            parts, windows, timeline = parts.copy(), windows.copy(), timeline.copy()
            r.restore_physical(path)
            require(r.time == len(windows)*H, 'wrong fork clock')
        for p in range(len(windows), len(plan)):
            matrix = matrices[plan[p]]
            old = matrices[plan[max(0, p-1)]]
            changed = not np.array_equal(matrix, old)
            before = r.resource_totals()
            table = tables[p]
            r.arrivals_array(table)
            # An in-flight whole chain must finish on the host it started on.
            # Apply the same handover rule to both arms. New arrivals keep
            # competing on the old layout until the first idle sample.
            ticks = 0
            if changed:
                while r.active():
                    ticks += 1
                    require(ticks < 1200, 'no safe handover within the first minute')
                    r.advance(p*H + ticks*.05)
                r.set_layout(matrix)
            for minute in range(p*120, (p+1)*120):
                r.advance((minute+1)*60.)
                timeline.append(r.active())
            check = r.verify()
            require(check['code'] == 0, f'conservation {check}')
            utilization = (r.resource_totals() - before)/(capacity*H)
            require(utilization.max() < 1.000001 and utilization.min() > -1e-9, 'resource limits')
            parts.append(r.drain_metrics())
            windows.append(dict(gs=p+1, layout=plan[p], active=r.active(), **check,
                                command=int(plan[p] != plan[max(0,p-1)]), changed=int(changed),
                                handover_wait_s=ticks*.05,
                                toggled=int((old != matrix).sum()), replicas=int(matrix.sum()),
                                holding=holding_cost(matrix), switch=switch_cost(old, matrix),
                                cpu_peak=float(utilization[:32].max()), link_peak=float(utilization[32:136].max()),
                                ap_peak=float(utilization[136:].max()), utilization=utilization.tolist()))
            if p+1 in save_at:
                path = r.save_physical(folder / f'{arm}_gs{p+1}.bin')
                saved[p+1] = (path, parts.copy(), windows.copy(), timeline.copy())
        r.arrivals_array(tail)
        end = len(plan)*H
        r.advance(end + TAIL)
        require(r.verify()['code'] == 0, 'tail conservation')
        last = r.drain_metrics()
        parts.append(last[last['arrival'] < end])
        rows = np.concatenate(parts)
        del parts
        total = sum(map(len, tables))
        require(len(rows) == total and rows['id'].min() == 0 and rows['id'].max() == total-1
                and np.all(np.bincount(rows['id']) == 1), 'missing or duplicate outcomes')
        ordered = np.empty_like(rows)
        ordered[rows['id']] = rows
        del rows
        error = abs(ordered['radio']+ordered['first']+ordered['inter']+ordered['cpu']-ordered['e2e'])
        require(error.max() < 1.e-8, 'clock decomposition failed')
        if whole:
            require(not ordered['inter'].any(), 'unexpected whole-chain network transfer')
        offset = 0
        for p, table in enumerate(tables):
            batch = ordered[offset:offset+len(table)]
            offset += len(table)
            require(np.array_equal(batch['arrival'], table['t']) and
                    np.array_equal(batch['service'], table['service']), 'request identity mismatch')
            score = r.macro(p)
            stats = describe(batch)
            require(score['pending'] == 0 and stats['n'] == score['arrived'] and
                    stats['timeout'] == score['timed_out'] and
                    abs(score['mean_penalized_s']*1000 - stats['penalized_ms']) < 1e-6, 'arrival ledger')
            w = windows[p]
            # Copy before finalizing: a fork can still change a prefix request.
            windows[p] = dict(w, **stats, reward=system_reward(score['mean_penalized_s'], w['holding'], w['switch']),
                              by_service=[describe(batch[batch['service']==s]) for s in range(10)])
        metrics = describe(ordered)
        summary = dict(**metrics, reward=sum(w['reward'] for w in windows),
                       holding=sum(w['holding'] for w in windows), switch=sum(w['switch'] for w in windows),
                       peak_cpu=max(w['cpu_peak'] for w in windows), peak_link=max(w['link_peak'] for w in windows),
                       max_clock_error_s=float(error.max()), pending_scored=0, tail_active=r.active(),
                       physical_gs=len(plan) - (len(prefix[2]) if prefix else 0),
                       elapsed_s=time.perf_counter()-started)
        write(folder / f'{arm}.json', dict(summary=summary, windows=windows, active=timeline))
        print(arm, *(f'{k}={summary[k]:.4f}' for k in ('completed_ms','p99_ms','timeout','inter_pct','elapsed_s')), flush=True)
        return summary, windows, timeline, saved


def replay(folder, demand, matrices, calibration=False):
    start, steps = START_HOUR*3600, STEPS
    tables, cursor, inputs, intervals = [], 0, [], []
    for p in range(steps+1):
        left, right = p*H, ((p+1)*H if p < steps else p*H + TAIL)
        table = demand.table(start+left, start+right, cursor)
        table['t'] -= start
        table.flags.writeable = False
        inputs.append(dict(start_s=left+start, end_s=right+start, count=len(table), sha256=digest(table),
                           fixed=int((table['user'] >= FIXED_USER).sum())))
        if p == steps:
            tail = table
            break
        cursor += len(table)
        tables.append(table)
        for i in range(120):
            a, b = table['t'].searchsorted([left+i*60, left+(i+1)*60])
            intervals.append((np.bincount(table['service'][a:b], minlength=10)/60).tolist())
    write(folder / 'input.json', inputs)
    counts = sum(np.bincount(t['service'], minlength=10) for t in tables)
    write(folder / 'static_bound.json', dict(counts=counts.tolist(), timeout_rate=MAX_TIMEOUT,
                                            **static_bound(counts, MAX_TIMEOUT)))
    # Conditioning on the empirical arrival rates gives a common demand budget for all layouts.
    rates = [np.bincount(t['access']*10+t['service'], minlength=320).reshape(32,10)/H for t in tables]
    load = {label: [budget(x, rt, label.startswith('whole_')) for rt in rates] for label,x in matrices.items()}
    require(all(b['layout_legal'] for arm in load.values() for b in arm), 'invalid packing')
    write(folder / 'budgets.json', load)
    results, minutes = {}, {}
    def run(arm, plan, **kw):
        results[arm], _, minutes[arm], saved = play(folder, arm, plan, tables, tail, matrices, **kw)
        return saved
    home = None
    static = ('split_mixed',) if calibration else ('whole_mixed','split_home','split_office','split_mixed')
    for name in static:
        checkpoints = run(name, [name]*steps, save_at=[MORNING] if name=='split_home' else [])
        if checkpoints:
            home = checkpoints[MORNING]
    shifts = ['office' if MORNING <= p < EVENING else 'home' for p in range(steps)]
    run('whole_calendar', ['whole_'+s for s in shifts])
    run('calendar', ['split_'+s for s in shifts], prefix=home)
    require(sum(v['physical_gs'] for v in results.values()) == (36 if calibration else 68), 'physical budget')
    require(all(digest(t) == entry['sha256'] for t,entry in zip(tables+[tail],inputs)), 'modified trace')
    write(folder / 'summary.json', results)
    write(folder / 'minute_rates.json', intervals)
    from .city_plot import write_plots
    timelines = [dict(arm=label, minute=i, active=series[i], rps=sum(v), service_rps=v)
                 for label, series in minutes.items() for i,v in enumerate(intervals)]
    write_plots(folder, timelines, results, start_hour=START_HOUR)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--calibration', action='store_true',
                        help='Run mixed split and both scheduled deployments for 36 GS')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(CITY_KEY is not None, 'select city-check through main.py')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    demand = CityDemand(args.seed)
    matrices = layouts()
    head = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    write(out / 'identity.json', dict(commit=head, seed=args.seed, city_key=CITY_KEY, start_hour=START_HOUR,
          plan=demand.plan.identity, calibration=args.calibration, profile=ENVIRONMENT, services=SERVICES,
          fixtures={k: x.astype(int).tolist() for k,x in matrices.items()}, feasibility=feasibility(),
          runtime=RUNTIME_IDENTITY, dispatch='native P3, no updates'))
    replay(out, demand, matrices, args.calibration)


if __name__ == '__main__':
    main()
