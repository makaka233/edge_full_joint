"""Reconcile the fixed city protocol from existing ledgers only. Never loads a DLL."""
import argparse
import csv
import hashlib
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def check(ok, context):
    if not ok:
        raise ValueError(f'City ledger mismatch: {context}')


def same(x, y, context):
    check(isclose(x, y, rel_tol=1e-10, abs_tol=1e-8), context)


def compare(summary, arm, base):
    a, b = summary[arm], summary[base]
    gain = a['reward'] - b['reward']
    timeout_pp = 100*(a['timeout']-b['timeout'])/a['n']
    p99_pct = 100*(a['p99_ms']/b['p99_ms']-1)
    return dict(arm=arm, base=base, reward_gain=gain, net_ms_gs=100*gain/12,
                delay_gain_ms=b['penalized_ms']-a['penalized_ms'],
                completed_gain_ms=b['completed_ms']-a['completed_ms'],
                p99_change_pct=p99_pct, timeout_change_pp=timeout_pp,
                reliable=p99_pct <= 5 and timeout_pp <= .01 and a['pending_scored']==0,
                net_ms_gs_switch_multiplier={str(k):100*(gain+(1-k)*(a['switch']-b['switch']))/12
                                              for k in (0, 1, 5, 10)})


def check_bounds(identity, counts, bound):
    """Rebuild weaker bounds from the physical tables, without the packing DP."""
    profile, svc = identity['profile'], identity['services']
    fast_nodes = (0, 8, 24)
    cpu = profile['cpu']
    fast = max(cpu)
    slow = max(v for i, v in enumerate(cpu) if i not in fast_nodes)
    half = max(profile['ssd_node'][i] + .000011 for i in fast_nodes) / 2
    n, removed = sum(counts), ceil(sum(counts) / 1000)
    check(bound['counts'] == counts and bound['n'] == n and bound['timeout_rate'] == .001
          and bound['timeout_allowance'] == removed, 'bound cohort')
    baseline, whole, large = [], [], []
    free = 0
    for count, chain in zip(counts, svc['services']):
        radio = svc['input'][chain[0]] / profile['ap_mbps']
        work = sum(svc['work'][k] for k in chain)
        ram = sum(svc['ram_stage'][k] for k in chain)
        ssd = sum(svc['ssd_stage'][k] for k in chain)
        host = max(v for i, v in enumerate(cpu)
                   if ram <= profile['ram_node'][i] + .000002
                   and ssd <= profile['ssd_node'][i] + .000011)
        baseline.append(radio + work / slow)
        whole.append(radio + work / host)
        for k in chain:
            value = count * svc['work'][k]
            if svc['ssd_stage'][k] > half:
                large.append(value)
            else:
                free += value
    # Grant every small stage unlimited fast service. Each fast server can
    # host at most one stage larger than half the maximum fast SSD.
    saved = (free + sum(sorted(large, reverse=True)[:len(fast_nodes)])) * (1/slow - 1/fast)
    def lower(times, saving):
        total = sum(t * num for t, num in zip(times, counts))
        return 1000 * (total - saving - removed * max(baseline)) / (n - removed)
    loose = dict(split_ms=lower(baseline, saved), whole_ms=lower(whole, 0))
    for key, ms in loose.items():
        check(ms <= bound[key] + 1.e-7, key)
    return loose


def shift_result(identity, summary, ledgers, traces, bound):
    counts = [sum(w['by_service'][j]['n'] for w in ledgers['calendar']) for j in range(10)]
    loose = check_bounds(identity, counts, bound)
    def winner(names):
        return min(names, key=lambda name: summary[name]['completed_ms'])
    def latency(arm, base, mode):
        a, b = summary[arm], summary[base]
        gain = b['completed_ms'] - a['completed_ms']
        key = mode + '_ms'
        return dict(arm=arm, base=base, completed_gain_ms=gain,
                    gain_pct=100 * gain / b['completed_ms'],
                    p99_gain_ms=b['p99_ms'] - a['p99_ms'],
                    timeouts_avoided=b['timeout'] - a['timeout'],
                    passed=gain >= 10 and a['p99_ms'] <= b['p99_ms'] and a['timeout'] <= b['timeout'],
                    bound_ms=bound[key], independent_bound_ms=loose[key],
                    below_both_bounds=a['timeout'] * 1000 <= a['n']
                    and a['completed_ms'] < min(bound[key], loose[key]))
    split = winner(name for name in summary if name.startswith('split_'))
    static = winner(name for name in summary if name != 'calendar')
    return dict(commit=identity['commit'], demand=identity['seed'], resource=int(identity['city_key']),
                distinct_scored=sum(counts), fixed=sum(t['fixed'] for t in traces[:-1]),
                physical_gs=sum(r['physical_gs'] for r in summary.values()),
                split=latency(split, 'whole_mixed', 'whole'),
                timing=latency('calendar', static, 'split'))


def balance_result(identity, summary, ledgers, traces, bound):
    """Compare two deployment granularities under the same switching schedule."""
    counts = [sum(w['by_service'][j]['n'] for w in ledgers['calendar']) for j in range(10)]
    check_bounds(identity, counts, bound)
    a = summary['calendar']
    static = min((n for n in summary if n.startswith('split_')),
                 key=lambda n: summary[n]['completed_ms'])
    def contrast(name, high):
        b = summary[name]
        gain = b['completed_ms'] - a['completed_ms']
        pct = 100 * gain / b['completed_ms']
        return dict(base=name, base_ms=b['completed_ms'], base_p99_ms=b['p99_ms'],
                    base_timeouts=b['timeout'], gain_ms=gain, gain_pct=pct,
                    p99_change_ms=a['p99_ms']-b['p99_ms'], in_range=10 <= pct <= high)
    delays = {name: [w['handover_wait_s'] for w in ledgers[name] if w['changed']]
              for name in ('calendar', 'whole_calendar')}
    whole_ms = summary['whole_calendar']['completed_ms']
    gap_ms = whole_ms - summary[static]['completed_ms']
    return dict(commit=identity['commit'], demand=identity['seed'], resource=int(identity['city_key']),
                distinct_scored=sum(counts), fixed=sum(t['fixed'] for t in traces[:-1]),
                physical_gs=sum(v['physical_gs'] for v in summary.values()),
                dynamic_ms=a['completed_ms'], p99_ms=a['p99_ms'], timeouts=a['timeout'],
                handover_wait_s=delays, static_split=contrast(static, 30),
                dynamic_whole=contrast('whole_calendar', 20),
                static_vs_dynamic_whole_ms=gap_ms,
                static_vs_dynamic_whole_pct=100 * gap_ms / whole_ms,
                static_lower_bound_ms=bound['split_ms'],
                below_static_bound=a['timeout']*1000 <= a['n'] and a['completed_ms'] < bound['split_ms'])


def group(folder, periods, shift=False, balance=False):
    summary = read(folder/'summary.json')
    identity = read(folder/'identity.json')
    traces = read(folder/'input.json')
    matrices = identity['fixtures']
    names = [kind+'_'+part for kind in ('whole','split') for part in ('home','office','mixed')]
    if shift or balance:
        names = ['whole_mixed', 'split_home', 'split_office', 'split_mixed']
    if balance and identity.get('paired'):
        names.remove('whole_mixed')
    steps, morning, evening = (10, 2, 7) if shift else (12, 4, 9)
    extra = ['calendar'] if shift else ['calendar', 'whole_calendar' if balance else 'once']
    if balance:
        check(not identity['calibration'] and identity['start_hour'] == 0, 'formal 24h trace')
        for name, matrix in matrices.items():
            if name.startswith('whole_'):
                for chain in identity['services']['services']:
                    check(all(matrix[i] == matrix[chain[0]] for i in chain), 'whole-chain co-location')
        check(all(t['start_s'] == i*7200 and t['end_s'] == (i+1)*7200
                  for i, t in enumerate(traces[:-1])), 'GS times')
        same(traces[-1]['end_s']-traces[-1]['start_s'], 1.50001, 'tail')
    check(set(summary)==set(names+extra) and len(traces)==steps+1, folder)
    arrivals = []
    ledgers, minutes = {}, {}
    for name, row in summary.items():
        raw = read(folder/(name+'.json'))
        windows = ledgers[name] = raw['windows']
        minutes[name] = raw['active']
        check(raw['summary']==row and len(windows)==steps and len(minutes[name])==120*steps, name)
        check(row['n']==sum(t['count'] for t in traces[:-1]) and not row['pending_scored'], name)
        check(row['max_clock_error_s'] < 1.e-8, name)
        expected = [name]*steps if name in names else ['split_home']*morning + ['split_office']*(steps-morning)
        if name=='calendar':
            expected[evening:] = ['split_home']*(steps-evening)
        if name=='whole_calendar':
            expected = ['whole_office' if morning <= i < evening else 'whole_home' for i in range(steps)]
        check([w['layout'] for w in windows]==expected, name)
        for i, w in enumerate(windows):
            layout = matrices[w['layout']]
            previous = matrices[expected[max(0,i-1)]]
            flips = sum(x!=y for a,b in zip(previous,layout) for x,y in zip(a,b))
            check(w['toggled']==flips and w['command']==w['changed']==int(flips>0), name)
            check(w['code']==0 and w['gs']==i+1 and w['n']==traces[i]['count'], name)
            check(w['n']==w['completed']+w['timeout']==sum(s['n'] for s in w['by_service']), name)
            same(w['done_s'], sum(s['done_s'] for s in w['by_service']), name)
            if balance:
                wait = w['handover_wait_s']
                check(0 <= wait < 60 and (w['changed'] or wait == 0), 'handover')
                same(wait/.05, round(wait/.05), 'handover sampling')
                if name.startswith('whole_'):
                    check(w['inter_s'] == 0, 'whole-chain transfer')
            if shift or balance:
                counts = [s['n'] for s in w['by_service']]
                if len(arrivals) == i:
                    arrivals.append(counts)
                check(counts == arrivals[i] and len(counts) == 10, 'paired services')
                check(-1.e-9 <= min(w['utilization']) <= max(w['utilization']) < 1.000001, name)
                same(w['completed_ms'], 1000*w['done_s']/w['completed'], name)
            same(w['penalized_ms'], 1000*(w['done_s']+11.5*w['timeout'])/w['n'], name)
            same(w['reward'], -.01*w['penalized_ms']-w['holding']-w['switch'], name)
            periods.append(dict(group=folder.name, arm=name,
                                **{k:v for k,v in w.items() if not isinstance(v,list)}))
        for k in ('n','completed','timeout','reward','inter_s','done_s','holding','switch'):
            same(row[k], sum(w[k] for w in windows), k)
        same(row['penalized_ms'], 1000*(row['done_s']+11.5*row['timeout'])/row['n'], name)
        same(row['inter_pct'], 100*row['inter_s']/row['done_s'], name)
        if shift or balance:
            same(row['completed_ms'], 1000*row['done_s']/row['completed'], name)
            same(row['completed_ms'], sum(row[k+'_ms'] for k in ('radio','first','inter','cpu')), name)
            check(row['physical_gs'] == (steps-morning if name=='calendar' else steps), name)
    forks = [(morning,'calendar','split_home')]
    if not shift and not balance:
        forks.append((evening,'once','calendar'))
    for p,a,b in forks:
        check(minutes[a][:120*p]==minutes[b][:120*p], 'initial queues')
        check(ledgers[a][:p-1]==ledgers[b][:p-1], 'settled prefix')
    if balance:
        return balance_result(identity, summary, ledgers, traces, read(folder/'static_bound.json'))
    if shift:
        return shift_result(identity, summary, ledgers, traces, read(folder/'static_bound.json'))
    def cumulative(arm, n):
        return sum(w['reward'] for w in ledgers[arm][:n])
    def winner(candidates):
        return max(candidates, key=lambda n: summary[n]['reward'])
    best = winner(names)
    oracle = sum(max(ledgers[n][i]['reward'] for n in names) for i in range(12))
    # Full common start ensures changes in any pre-fork cohort are included exactly once.
    def fork(arm, base, start):
        gains = [cumulative(arm,end)-cumulative(base,end) for end in range(start+1,13)]
        first = next((i+1 for i,g in enumerate(gains) if g>0), None)
        return dict(at_gs=start, active=ledgers[base][start-1]['active'],
                    prefix_delta=cumulative(arm,start)-cumulative(base,start),
                    first_positive_gs=first, reversed=bool(first and min(gains[first-1:])<=0),
                    cumulative_reward_gain=gains)
    return dict(commit=identity['commit'], demand=identity['seed'], resource=int(identity['city_key']),
                distinct_scored=summary[best]['n'], fixed=sum(t['fixed'] for t in traces[:-1]),
                physical_gs=sum(r['physical_gs'] for r in summary.values()),
                split=compare(summary,winner(names[3:]),winner(names[:3])),
                timing=compare(summary,'calendar',best),
                once_keep=compare(summary,'once','split_home'),
                once_early=compare(summary,'once','split_office'),
                switch_08=fork('once','split_home',4), return_18=fork('calendar','once',9),
                retrospective_per_period_best_no_switch_ms_gs=100*(oracle-summary[best]['reward'])/12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups, periods, hashes = [], [], {}
    shift = (args.input / 'd7311_r0').is_dir()
    balance = (args.input / 'd8211_r0').is_dir()
    check(not (shift and balance), 'multiple protocols in one input folder')
    if balance:
        pairs = [(s,k) for s in (8211,8212) for k in (0,8317)]
        budget = 68
        if read(args.input/'d8211_r0/identity.json').get('paired'):
            pairs = [(s,k) for s,k in pairs if (args.input/f'd{s}_r{k}').is_dir()]
            budget = 56
    elif shift:
        pairs, budget = [(7311,0),(7312,8127)], 48
    else:
        pairs, budget = [(s,k) for s in (5101,5102) for k in (0,6201)], 83
    for seed, key in pairs:
        folder = args.input / f'd{seed}_r{key}'
        result = group(folder, periods, shift, balance)
        check((result['demand'],result['resource'],result['physical_gs'])==(seed,key,budget), folder)
        if not shift and (seed,0) in pairs:
            check(read(folder/'input.json')==read(args.input/f'd{seed}_r0/input.json'), 'hardware pairing')
        groups.append(result)
        for path in sorted(folder.glob('*.json')):
            hashes[path.relative_to(args.input).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    check(len({r['commit'] for r in groups})==1, 'mixed versions')
    decisions = {}
    if balance:
        decisions['mean_of_group_means_ms'] = mean(g['dynamic_ms'] for g in groups)
        decisions['formal_gs'] = sum(g['physical_gs'] for g in groups)
        decisions['distinct_arrivals'] = sum({g['demand']: g['distinct_scored'] for g in groups}.values())
        decisions['mean_static_vs_dynamic_whole_pct'] = mean(g['static_vs_dynamic_whole_pct'] for g in groups)
    for test in (('static_split','dynamic_whole') if balance else ('split','timing')):
        rows = [g[test] for g in groups]
        if balance:
            decisions[test] = dict(in_range=sum(r['in_range'] for r in rows),
                                   mean_gain_pct=mean(r['gain_pct'] for r in rows),
                                   lower_p99=sum(r['p99_change_ms'] < 0 for r in rows))
            continue
        if shift:
            decisions[test] = dict(passed=all(r['passed'] for r in rows),
                                   below_both_bounds=all(r['below_both_bounds'] for r in rows))
            continue
        hits = sum(r['net_ms_gs']>=10 for r in rows)
        decisions[test] = dict(hits=hits, mean_net_ms_gs=sum(r['net_ms_gs'] for r in rows)/4,
                               passed=hits>=3 and all(r['reliable'] and r['net_ms_gs']>=0 for r in rows))
    result = dict(decisions=decisions, groups=groups, source_sha256=hashes)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'periods.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(periods[0]))
        writer.writeheader()
        writer.writerows(periods)
    (args.output/'paired.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(decisions,indent=2))


if __name__ == '__main__':
    main()
