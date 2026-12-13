"""Reconcile the fixed city protocol from existing ledgers only. Never loads a DLL."""
import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path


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


def group(folder, periods):
    summary = read(folder/'summary.json')
    identity = read(folder/'identity.json')
    traces = read(folder/'input.json')
    matrices = identity['fixtures']
    names = [kind+'_'+part for kind in ('whole','split') for part in ('home','office','mixed')]
    check(set(summary)==set(names+['calendar','once']) and len(traces)==13, folder)
    ledgers, minutes = {}, {}
    for name, row in summary.items():
        raw = read(folder/(name+'.json'))
        windows = ledgers[name] = raw['windows']
        minutes[name] = raw['active']
        check(raw['summary']==row and len(windows)==12 and len(minutes[name])==1440, name)
        check(row['n']==sum(t['count'] for t in traces[:-1]) and not row['pending_scored'], name)
        check(row['max_clock_error_s'] < 1.e-8, name)
        expected = [name]*12 if name in names else ['split_home']*4 + ['split_office']*8
        if name=='calendar':
            expected[9:] = ['split_home']*3
        check([w['layout'] for w in windows]==expected, name)
        for i, w in enumerate(windows):
            layout = matrices[w['layout']]
            previous = matrices[expected[max(0,i-1)]]
            flips = sum(x!=y for a,b in zip(previous,layout) for x,y in zip(a,b))
            check(w['toggled']==flips and w['command']==w['changed']==int(flips>0), name)
            check(w['code']==0 and w['gs']==i+1 and w['n']==traces[i]['count'], name)
            check(w['n']==w['completed']+w['timeout']==sum(s['n'] for s in w['by_service']), name)
            same(w['done_s'], sum(s['done_s'] for s in w['by_service']), name)
            same(w['penalized_ms'], 1000*(w['done_s']+11.5*w['timeout'])/w['n'], name)
            same(w['reward'], -.01*w['penalized_ms']-w['holding']-w['switch'], name)
            periods.append(dict(group=folder.name, arm=name,
                                **{k:v for k,v in w.items() if not isinstance(v,list)}))
        for k in ('n','completed','timeout','reward','inter_s','done_s','holding','switch'):
            same(row[k], sum(w[k] for w in windows), k)
        same(row['penalized_ms'], 1000*(row['done_s']+11.5*row['timeout'])/row['n'], name)
        same(row['inter_pct'], 100*row['inter_s']/row['done_s'], name)
    for p,a,b in ((4,'calendar','split_home'),(9,'once','calendar')):
        check(minutes[a][:120*p]==minutes[b][:120*p], 'initial queues')
        check(ledgers[a][:p-1]==ledgers[b][:p-1], 'settled prefix')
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
    for seed in (5101,5102):
        for key in (0,6201):
            folder = args.input / f'd{seed}_r{key}'
            result = group(folder, periods)
            check((result['demand'],result['resource'],result['physical_gs'])==(seed,key,83), folder)
            check(read(folder/'input.json')==read(args.input/f'd{seed}_r0/input.json'), 'hardware pairing')
            groups.append(result)
            for path in sorted(folder.glob('*.json')):
                hashes[path.relative_to(args.input).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    check(len({r['commit'] for r in groups})==1, 'mixed versions')
    decisions = {}
    for test in ('split','timing'):
        rows = [g[test] for g in groups]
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
