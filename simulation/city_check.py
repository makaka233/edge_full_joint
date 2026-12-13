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
from .city_layouts import layouts, downstream_swap
from .demand import CityDemand, H, FIXED_USER
from .environment import Runner, RUNTIME_IDENTITY
from .native.inputs import CITY, CITY_KEY, CITY_PROFILE, ENVIRONMENT, REGIONAL_PROFILES, SERVICES
from .native.paths import RESULTS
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
                boundaries=int(ok['boundaries'].sum()), colocated=int(ok['colocated'].sum()),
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


class DispatchTrace:
    """Record the unchanged P3 scorer's inputs, without supplying decisions."""
    def __init__(self, matrix, total):
        self.matrix, self.total = matrix, total
        self.drained = 0
        self.batches = {6: [], 24: []}
        self.next_host = {k: np.full(total, -1, dtype=np.int8) for k in self.batches}

    def drain(self, runner):
        records = runner.drain_stage_records()
        self.drained += len(records)
        scored = records['owner'] < self.total
        for k, batches in self.batches.items():
            ids = np.flatnonzero(scored & (records['stage'] == k))
            if len(ids):
                hosts = self.matrix[k]
                require((records['mask'][ids] == hosts).all(), 'unexpected first-stage mask')
                obs = records['obs'][ids,:512].reshape(-1,32,16)[:,hosts,:]
                batches.append((records['owner'][ids], records['action'][ids],
                                obs[:,:,[0,2,4,5,8,14]]))
            follow = scored & (records['stage'] == k+1)
            self.next_host[k][records['owner'][follow]] = records['action'][follow]

    def save(self, runner, folder):
        require(self.drained == runner.stage_counters()['observed'], 'incomplete stage records')
        arrays = {}
        for k, batches in self.batches.items():
            ids, actions, features = (np.concatenate(values) for values in zip(*batches))
            arrays.update({f'ids_{k}':ids, f'actions_{k}':actions, f'features_{k}':features,
                           f'next_{k}':self.next_host[k][ids]})
        np.savez_compressed(folder/'choices.npz', **arrays)


def play(folder, arm, plan, tables, tail, matrices, prefix=None, save_at=(), trace=None,
         *, immediate=False):
    """A fork inherits only terminal rows already observed at its checkpoint."""
    started = time.perf_counter()
    whole = arm.startswith('whole_')
    require(not (whole and immediate), 'whole-chain switches must wait for idle')
    parts, windows, timeline = [], [], []
    saved = {}
    with closing(Runner()) as r:
        capacity = verify_tables(r)
        if prefix is None:
            r.enable_metrics()
            r.set_layout(matrices[plan[0]])
            r.set_whole_chain(whole)
            if trace is not None:
                r.set_stage_collection(True)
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
            if CITY_PROFILE in REGIONAL_PROFILES:
                busy, shared = r.wired_busy_s(), r.wired_sharing_s()
            table = tables[p]
            r.arrivals_array(table)
            # An in-flight whole chain must finish on the host it started on.
            # Only the registered split-only test switches with live requests.
            ticks = 0
            if immediate:
                before_switch = r.active()
            if changed:
                while not immediate and r.active():
                    ticks += 1
                    require(ticks < 1200, 'no safe handover within the first minute')
                    r.advance(p*H + ticks*.05)
                r.set_layout(matrix)
                if immediate:
                    require(r.active()==before_switch, 'lost in-flight requests at switch')
            for minute in range(p*120, (p+1)*120):
                r.advance((minute+1)*60.)
                if trace is not None:
                    trace.drain(r)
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
            if CITY_PROFILE in REGIONAL_PROFILES:
                busy = r.wired_busy_s() - busy
                shared = r.wired_sharing_s() - shared
                require((shared >= -1e-8).all() and (shared <= busy+1e-8).all()
                        and (busy <= H+1e-8).all(), 'wired occupancy')
                windows[-1].update(busy_s=busy.tolist(), shared_s=shared.tolist())
            if immediate:
                windows[-1].update(start_active=before_switch, request_sha256=digest(table),
                                   matrix_sha256=digest(matrix))
            if p+1 in save_at:
                path = r.save_physical(folder / f'{arm}_gs{p+1}.bin')
                saved[p+1] = (path, parts.copy(), windows.copy(), timeline.copy())
        r.arrivals_array(tail)
        end = len(plan)*H
        r.advance(end + TAIL)
        if trace is not None:
            trace.drain(r)
            trace.save(r, folder)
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
            if immediate:
                require(not np.any(batch['timeout'] & (abs(batch['e2e']-1.5)>1.e-7)),
                        'deadline not at 1.5 seconds')
                w.update(pending_scored=score['pending'], outcome_sha256=digest(batch))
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
        if immediate:
            require(abs(r.time-end-TAIL)<1e-7, 'incorrect final clock')
            summary.update(final_time=r.time, actual_changes=sum(w['changed'] for w in windows),
                           switched_while_active=sum(w['start_active']>0 and w['changed'] for w in windows))
        write(folder / f'{arm}.json', dict(summary=summary, windows=windows, active=timeline))
        print(arm, *(f'{k}={summary[k]:.4f}' for k in ('completed_ms','p99_ms','timeout','inter_pct','elapsed_s')), flush=True)
        return summary, windows, timeline, saved


def replay(folder, demand, matrices, calibration=False, paired=False, start_day=0, coupling=False):
    start, steps = (24*start_day+START_HOUR)*3600, STEPS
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
    if coupling:
        prior = RESULTS/'ENV_REGIONAL_20261213'/f'd{demand.seed}_r{CITY_KEY}'
        ref = json.loads((prior/'identity.json').read_bytes())
        require(inputs == json.loads((prior/'input.json').read_bytes()) and
                ref['profile'] == ENVIRONMENT and ref['services'] == SERVICES and
                ref['plan'] == demand.plan.identity and ref['start_day'] == start_day and
                ref['runtime']['native']['artifacts'] == RUNTIME_IDENTITY['native']['artifacts'] and
                np.array_equal(matrices['split_home'], ref['fixtures']['split_home']),
                'coupling control mismatch')
        name = 'split_swap'
        trace = DispatchTrace(matrices[name], cursor)
        play(folder, name, [name]*steps, tables, tail, matrices, trace=trace)
        return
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
    static = ('split_home', 'split_office', 'split_mixed')
    if calibration:
        static = ('split_mixed',)
    elif not paired:
        static = ('whole_mixed', *static)
    for name in static:
        checkpoints = run(name, [name]*steps, save_at=[MORNING] if name=='split_home' else [])
        if checkpoints:
            home = checkpoints[MORNING]
    shifts = ['office' if MORNING <= p < EVENING else 'home' for p in range(steps)]
    run('whole_calendar', ['whole_'+s for s in shifts])
    run('calendar', ['split_'+s for s in shifts], prefix=home)
    expected = 36 if calibration else (56 if paired else 68)
    require(sum(v['physical_gs'] for v in results.values()) == expected, 'physical budget')
    require(all(digest(t) == entry['sha256'] for t,entry in zip(tables+[tail],inputs)), 'modified trace')
    write(folder / 'summary.json', results)
    write(folder / 'minute_rates.json', intervals)
    from .city_plot import write_plots
    timelines = [dict(arm=label, minute=i, active=series[i], rps=sum(v), service_rps=v)
                 for label, series in minutes.items() for i,v in enumerate(intervals)]
    write_plots(folder, timelines, results, start_hour=START_HOUR,
                profile=CITY_PROFILE, day=start_day)
    return results


def check_mix_window(out, demand, matrices):
    """Replay 04–20 with 04–06 as warmup. Reuse only isolated arrival cohorts."""
    folder = RESULTS / 'ENV_BALANCE_20261213' / f'd{demand.seed}_r{CITY_KEY}'
    def read(name):
        return json.loads((folder / (name + '.json')).read_bytes())
    prior = read('identity')
    require(prior['profile'] == ENVIRONMENT and prior['services'] == SERVICES
            and prior['fixtures'] == {k:x.astype(int).tolist() for k,x in matrices.items()}
            and prior['dispatch'] == 'native P3, no updates'
            and prior['runtime']['native']['artifacts'] == RUNTIME_IDENTITY['native']['artifacts'],
            'incompatible reference physics or whole-chain score; use the archived ENV_MIX_20261213 version')
    previous = CityDemand(demand.seed)
    previous.mix[1] = [.48, .015, .02, .015, .47]
    inputs, tables, guards = [], [], {}
    old_offset = offset = 0
    for p, entry in enumerate(read('input')):
        start, end = entry['start_s'], entry['end_s']
        old = previous.table(start, end, old_offset)
        new = demand.table(start, end, offset)
        require(digest(old) == entry['sha256'], 'reference input changed')
        old_offset += len(old)
        offset += len(new)
        inputs.append(dict(start_s=start, end_s=end, count=len(new), sha256=digest(new)))
        # Request IDs are sequential ledger indices. Only their offset changes
        # once the number of daytime arrivals differs.
        old['id'] = np.arange(len(old))
        new['id'] = np.arange(len(new))
        if p < 3 or p >= 10:
            require(digest(old) == digest(new), 'outer cohort changed')
        if p in (2, 9):
            left = 4*3600 if p == 2 else 18.25*3600
            a, b = old[old['t'] >= left], new[new['t'] >= left]
            a['id'] = np.arange(len(a))
            b['id'] = np.arange(len(b))
            # Boolean indexing may leave the aligned dtype's padding undefined.
            require(np.array_equal(a, b), 'guard traffic differs')
            i = int(np.argmax(np.diff(b['t'])))
            lo, hi = map(float, b['t'][i:i+2])
            require(hi-lo > TAIL, 'no common idle interval')
            guards[str(p+1)] = [lo, hi]
        tables.append(new)
    require(len(tables) == 13, 'reference day length')
    write(out/'input.json', inputs)
    # Replay the actual crossing traffic, including the 20:00 settlement tail.
    tail = tables[10][tables[10]['t'] < 10*H + TAIL].copy()
    batch = tables[2:10]
    cursor = 0
    for t in batch + [tail]:
        t['t'] -= 2*H
        t['id'] += cursor
        cursor += len(t)
        t.flags.writeable = False
    result = dict(prior=prior['commit'], idle_gaps_s=guards, physical_gs=16,
                  replay_hours=[4,20], replaced_hours=[6,20], arms={})
    plans = dict(split_home=['split_home']*8,
                 whole_calendar=['whole_home']*2 + ['whole_office']*5 + ['whole_home'])
    for name, plan in plans.items():
        _, windows, _, _ = play(out, name, plan, batch, tail, matrices)
        original = read(name)['windows']
        rows = original[:3] + windows[1:] + original[10:]
        require([w['n'] for w in rows] == [z['count'] for z in inputs[:-1]], 'cohort count')
        require([w['layout'] for w in rows] == [w['layout'] for w in original], 'schedule mismatch')
        totals = {k:sum(w[k] for w in rows) for k in ('n','completed','timeout','done_s','inter_s')}
        totals['completed_ms'] = 1000*totals['done_s']/totals['completed']
        result['arms'][name] = totals
    a, b = (result['arms'][name]['completed_ms'] for name in plans)
    result['home_vs_dynamic_whole_pct'] = 100*(b-a)/b
    write(out/'day_comparison.json', result)


def regional_ready(output):
    """Exercise the live configuration and observations without submitting any arrivals."""
    from .topology import LINK_BW, PATHS, placement_features, timing_observation

    fields = ('cpu', 'ram_node', 'ssd_node', 'edges', 'directed_bandwidth_mbps',
              'ap_mbps', 'deadline_seconds', 'scoring_tail_seconds', 'day_seconds')
    cases = []
    with closing(Runner()) as engine:
        verify_tables(engine)
        paths, rates = engine.effective_paths()
        np.testing.assert_array_equal(rates, LINK_BW)
        np.testing.assert_allclose(paths, PATHS, rtol=1e-13, atol=0.)
        for seed, day in ((16041, 0), (16042, 5)):
            demand = CityDemand(seed)
            matrices = layouts(day)
            home = matrices['split_home']
            matrices['split_swap'] = downstream_swap(home)
            for name, matrix in matrices.items():
                engine.set_whole_chain(False)
                engine.set_layout(matrix)
                engine.set_whole_chain(name.startswith('whole_'))
            engine.set_whole_chain(False)
            engine.set_layout(home)
            for _ in range(int(day * 86400 / H)):
                demand.advance()
            node = demand.node_demand(demand.macro_time, demand.macro_time + H)
            require(node.shape == (32, 10) and np.isfinite(node).all() and
                    (node >= 0).all() and node.sum() > 0, 'invalid regional demand')
            placement = placement_features(home, demand)
            timing = timing_observation(engine, home, matrices['split_office'], demand, None, None, 1, 1)
            cases.append(dict(seed=seed, start_day=day, plan=demand.plan.identity,
                              placement_shape=list(placement.shape), timing_shape=list(timing.shape),
                              hosts_by_stage={k: [np.flatnonzero(row).tolist() for row in m]
                                              for k, m in matrices.items()}))
        events = engine.statistics()['events']
        require(engine.verify()['code'] == 0 and engine.time == 0 and events == 0, 'initial state')
    config = dict(city_profile=CITY_PROFILE, city_resource=CITY_KEY, decision_seconds=H,
                  node_types=CITY['node_types'], regions=CITY['regions'], service_names=CITY['service_names'],
                  profile={k: ENVIRONMENT[k] for k in fields}, services=SERVICES,
                  demand_config=demand.plan.config, cases=cases)
    encoded = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    report = dict(status='READY', city_profile=CITY_PROFILE, city_resource=CITY_KEY,
                  decision_seconds=H, events=events, physical_gs=0, config_sha256=sha256(encoded).hexdigest())
    if output is not None:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        output.parent.mkdir(parents=True, exist_ok=True)
        write(output, dict(**report, commit=head, config=config,
                           registry_sha256=RUNTIME_IDENTITY['configuration_registry_sha256'],
                           native_artifacts=RUNTIME_IDENTITY['native']['artifacts']))
    print(json.dumps(report))


def continuous_replay(out, seed):
    """Registered split-only physical evaluation. One clock and one tail per arm."""
    from comparison.city_review import (PHYSICS_DAYS, PHYSICS_KEYS, PHYSICS_SEEDS,
                                        multiday_physics_plans)
    require(CITY_PROFILE=='regional_multiday' and int(CITY_KEY) in PHYSICS_KEYS
            and seed in PHYSICS_SEEDS, 'unregistered regional grid')
    demand=CityDemand(seed,training_steps=336)
    plans,matrices=multiday_physics_plans(demand)
    n=12*PHYSICS_DAYS
    start=86400
    tables,inputs=[],[]
    cursor=0
    for p in range(n+1):
        left=start+p*H
        right=left+(H if p<n else TAIL)
        t=demand.table(left,right,cursor)
        t['t']-=start
        t.flags.writeable=False
        inputs.append(dict(start_s=left,end_s=right,count=len(t),sha256=digest(t)))
        cursor+=len(t)
        tables.append(t)
    tail=tables.pop()
    write(out/'identity.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          seed=seed, hardware=int(CITY_KEY), profile=CITY_PROFILE, demand=demand.plan.identity,
          dispatch='P3', switch='immediate', runtime=RUNTIME_IDENTITY, start_s=start, inputs=inputs,
          plans=plans, hosts={i:[np.flatnonzero(row).tolist() for row in m] for i,m in matrices.items()}))
    for arm,plan in plans.items():
        require(len(plan)==n,'incomplete plan')
        print('START',seed,CITY_KEY,arm,flush=True)
        summary,_,_,_=play(out,arm,plan,tables,tail,matrices,immediate=True)
        print('DONE',arm,round(summary['elapsed_s'],2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--start-day', type=int, default=0, help='City day, Monday=0. Start from empty queues.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ready', action='store_true', help='Validate regional inputs without running events')
    mode.add_argument('--calibration', action='store_true',
                      help='Run mixed split and both scheduled deployments for 36 GS')
    mode.add_argument('--paired', action='store_true',
                      help='Run all three static split controls and both dynamic deployments for 56 GS')
    mode.add_argument('--coupling', action='store_true', help='Regional downstream exchange only, 12 GS')
    mode.add_argument('--continuous', action='store_true', help='Registered 7 x 96 GS multiday physics')
    mode.add_argument('--mix-window', action='store_true',
                      help='Check prior split-home vs dynamic whole with 16 GS and unchanged outer cohorts')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    require(CITY_KEY is not None, 'select city-check through main.py')
    if args.ready:
        if (CITY_PROFILE not in REGIONAL_PROFILES or CITY_KEY not in ('16043', '16044')
                or args.seed is not None or args.start_day):
            parser.error('city-ready checks both reference days on regional hardware 16043 or 16044')
        return regional_ready(args.output)
    if args.seed is None or args.output is None:
        parser.error('city-check requires --seed and --output')
    if not 0 <= args.start_day <= 350:
        parser.error('--start-day must be between 0 and 350')
    if args.mix_window and (args.start_day or CITY_PROFILE):
        parser.error('--mix-window is restricted to the original mix and day')
    if args.coupling and (CITY_PROFILE != 'regional' or int(CITY_KEY) not in (16043,16044)
                          or (args.seed,args.start_day) not in ((16041,0),(16042,5))):
        parser.error('Coupling requires a recorded regional demand and hardware pair')
    if args.continuous:
        if args.start_day or CITY_PROFILE!='regional_multiday':
            parser.error('Use regional_multiday with the registered start day')
        args.output.mkdir(parents=True, exist_ok=False)
        return continuous_replay(args.output,args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    demand = CityDemand(args.seed)
    matrices = layouts(args.start_day)
    if args.coupling:
        matrices = dict(split_home=matrices['split_home'], split_swap=downstream_swap(matrices['split_home']))
    head = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    write(out / 'identity.json', dict(commit=head, seed=args.seed, city_key=CITY_KEY,
          start_day=args.start_day, city_profile=CITY_PROFILE, demand_config=demand.plan.config,
          whole_continuation='local one-stage lookahead',
          start_hour=4 if args.mix_window else START_HOUR, mix_window=args.mix_window,
          plan=demand.plan.identity, calibration=args.calibration, paired=args.paired,
          profile=ENVIRONMENT, services=SERVICES,
          fixtures={k: x.astype(int).tolist() for k,x in matrices.items()}, feasibility=feasibility(),
          runtime=RUNTIME_IDENTITY, dispatch='native P3, no updates'))
    if args.mix_window:
        check_mix_window(out, demand, matrices)
    else:
        replay(out, demand, matrices, args.calibration, args.paired, args.start_day, args.coupling)


if __name__ == '__main__':
    main()
