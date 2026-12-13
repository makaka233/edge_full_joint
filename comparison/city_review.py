"""Reconcile the fixed city protocol from existing ledgers only. Never loads a DLL."""
import argparse
import csv
import hashlib
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean, median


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
    fast_nodes = (0, 8, 16, 24) if identity.get('city_profile') == 'regional' else (0, 8, 24)
    if identity.get('city_profile') == 'regional':
        check(bound['c_nodes'] == list(fast_nodes), 'regional fast stations')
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
        origin = identity.get('start_day', 0) * 86400
        check(all(t['start_s'] == origin+i*7200 and t['end_s'] == origin+(i+1)*7200
                  for i, t in enumerate(traces[:-1])), 'GS times')
        check(traces[-1]['start_s'] == origin + 86400, 'settlement starts after final GS')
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


def location_costs(identity, site_types, path_time):
    """Isolated three-stage route. Hold B endpoints fixed and vary only the middle host."""
    svc, profile = identity['services'], identity['profile']
    fast = [i for i, kind in enumerate(site_types) if kind == 'C']
    matrix, cpu = identity['fixtures']['split_mixed'], profile['cpu']
    rows = []
    for service in (1,2,6):
        first, middle, last = svc['services'][service]
        for b, kind in enumerate(site_types):
            if kind != 'B' or not all(matrix[k][b] for k in (first,middle,last)):
                continue
            def cost(c):
                wire = (svc['input'][middle] * path_time[b][c] +
                        svc['input'][last] * path_time[c][b])
                compute = svc['work'][middle] / cpu[c]
                return 1000 * (compute + wire)
            times = {c: cost(c) for c in fast}
            rows.append(dict(service=service, endpoint=b, via_c_ms=times,
                             best=min(times, key=times.get),
                             spread_ms=max(times.values())-min(times.values())))
    check(bool(rows), 'isolated routes')
    return rows


def fair_metrics(folder, result):
    data = read(folder/'calendar.json')
    summary = data['summary']
    windows = data['windows']
    for field in ('boundaries','colocated'):
        check(summary[field] == sum(w[field] for w in windows), field)
    same(summary['inter_ms'], 1000*summary['inter_s']/summary['completed'], 'mean interstage')
    same(summary['colocated_pct'], 100*summary['colocated']/summary['boundaries'], 'colocation')
    services = []
    for j in range(10):
        totals = {field:sum(w['by_service'][j][field] for w in windows)
                  for field in ('n','completed','timeout','inter_s','done_s','colocated','boundaries')}
        services.append(dict(service=j, **totals,
                             inter_ms=1000*totals['inter_s']/totals['completed'],
                             inter_pct=100*totals['inter_s']/totals['done_s'],
                             colocated_pct=100*totals['colocated']/totals['boundaries']))
    day = windows[4:9]
    def share(ids):
        return 100*sum(w['by_service'][s]['n'] for w in day for s in ids)/sum(w['n'] for w in day)
    result.update(daytime_home_pct=share((2,5,8)), daytime_office_pct=share((1,6,9)),
                  service_breakdown=services, reference_share_met=10 <= summary['inter_pct'] <= 30)
    for field in ('radio_ms','first_ms','inter_ms','cpu_ms','inter_pct','colocated_pct','peak_link'):
        result[field] = summary[field]


def fair_pairs(folder, groups):
    """Enforce matched traces, fixed hardware and an inert whole-chain payload control."""
    from simulation.native.configuration import _cpp_array, digest
    from simulation.native.paths import CONFIG, NATIVE
    from simulation.native.inputs import apply_city_profile
    city = read(CONFIG/'city.yaml')
    header = NATIVE/'scenario.hpp'
    path_time = _cpp_array(header.read_text(encoding='utf-8'), 'PATH_TIME')
    sites, positions, common = city['node_types'], {}, None
    references = {}
    for g in groups:
        key = g['payload']
        d = folder/g['folder']
        ident = read(d/'identity.json')
        check(ident['whole_continuation']=='local one-stage lookahead' and
              ident['city_profile']==key and ident['start_day']==g['day'] and ident['paired'],
              'declared protocol')
        for path in ('configs/city.yaml','configs/city_demand.yaml','simulation/native/scenario.hpp'):
            check(ident['runtime']['source_sha256'][path] == digest(CONFIG.parent/path), path)
        demand = read(CONFIG/'city_demand.yaml')
        source = read(CONFIG/'city.yaml')
        apply_city_profile(source, demand, key)
        check(ident['demand_config']==demand and ident['services']['input']==source['services']['input'],
              'frozen inputs')
        fixed = [ident[k] for k in ('runtime','profile','fixtures','dispatch','demand_config')]
        fixed.append({k:v for k,v in ident['services'].items() if k != 'input'})
        if common is None:
            common = fixed
        check(common==fixed, 'hardware or non-payload change')
        if key not in positions:
            positions[key] = location_costs(ident,sites,path_time)
        whole = read(d/'whole_calendar.json')
        whole['summary'].pop('elapsed_s')
        scenario = (g['demand'], g['day'])
        pair = ident['plan'], read(d/'input.json'), whole
        check(references.setdefault(scenario, pair) == pair, 'payload pair or whole-chain drift')
        fair_metrics(d, g)
    a, b = positions['compact'], positions['dense']
    check([(v['service'],v['endpoint']) for v in a]==[(v['service'],v['endpoint']) for v in b],
          'mismatched endpoints')
    return dict(paired_inputs_and_whole_equal=True, matched_endpoints=len(a),
                best_site_changes=sum(x['best']!=y['best'] for x,y in zip(a,b)),
                median_spread_ms={k:median(row['spread_ms'] for row in v) for k,v in positions.items()},
                isolated_positions=positions)


def sharing_estimates(summary, windows, deadline_ms):
    """Excess elapsed time over full-rate service on the routes actually taken."""
    n = summary['completed']
    check(n > 0 and len(windows) == 12 and all(len(w['utilization']) == 168 for w in windows),
          'full day resource ledger')
    # Served work covers [0,24h), including work on timeouts. Completed elapsed
    # time includes the settlement tail. Each serial request has one deadline.
    tail = deadline_ms * windows[-1]['active'] / n
    expired = deadline_ms * summary['timeout'] / n

    def excess(first, stop, elapsed):
        normalized = sum(sum(w['utilization'][first:stop]) for w in windows) * 7200000 / n
        residual = elapsed - normalized
        check(residual + expired >= -1e-3, 'service exceeds elapsed time')
        return dict(elapsed_ms=elapsed, normalized_work_ms=normalized,
                    low_ms=max(0., residual - tail), high_ms=max(0., residual + expired))

    return dict(cpu=excess(0, 32, summary['cpu_ms']),
                wired=excess(32, 136, summary['first_ms'] + summary['inter_ms']),
                tail_allowance_ms=tail, timeout_allowance_ms=expired)


def fair_diagnostics(folder, groups):
    """Post hoc only. Never splice cohorts or assume an unobserved handover."""
    rows = []
    for g in groups:
        path = folder/g['folder']
        arms = read(path/'summary.json')
        windows = {name: read(path/(name+'.json'))['windows'] for name in arms}
        deadline = read(path/'identity.json')['profile']['deadline_seconds'] * 1000
        fixed = [name for name in arms if name.startswith('split_')]
        def winners(metric):
            return [min(fixed, key=lambda name: windows[name][i][metric]) for i in range(12)]
        plan = winners('completed_ms')
        match = next((name for name in fixed + ['calendar']
                      if [w['layout'] for w in windows[name]] == plan), None)
        base = g['static_split']['base_ms']
        rows.append(dict(folder=g['folder'], best_static_by_window=plan,
                         penalized_by_window=winners('penalized_ms'), observed_plan=match,
                         observed_ms=arms[match]['completed_ms'] if match else None,
                         observed_gain_pct=100*(1-arms[match]['completed_ms']/base) if match else None,
                         sharing={k: sharing_estimates(s, windows[k], deadline) for k,s in arms.items()}))
    gains = [row['observed_gain_pct'] for row in rows]
    return dict(physical_commit=groups[0]['commit'], additional_gs=0, post_hoc=True,
                mean_observed_gain_pct=mean(gains) if None not in gains else None, groups=rows)


REGIONAL_DAYS = {16041: 0, 16042: 5}
REGIONAL_KEYS = (16043, 16044)


def regional_pairs(folder, groups):
    """Hold demand fixed across resources, and resources fixed across days."""
    from simulation.native.paths import NATIVE
    header = (NATIVE/'scenario.hpp').read_text(encoding='utf-8')
    common, arrivals, resources = None, {}, {}
    for row in groups:
        path = folder/row['folder']
        ident = read(path/'identity.json')
        seed, key = row['demand'], row['resource']
        check(ident['city_profile'] == 'regional' and ident['paired'] and
              ident['whole_continuation'] == 'local one-stage lookahead' and
              ident['start_day'] == REGIONAL_DAYS[seed], 'regional protocol')
        fixed = [ident[k] for k in ('runtime','services','dispatch','demand_config')]
        fixed.append({k:v for k,v in ident['fixtures'].items() if not k.endswith('_office')})
        if common is None:
            common = fixed
        check(common == fixed, 'regional controls')
        trace = ident['plan'], read(path/'input.json'), read(path/'minute_rates.json'), ident['fixtures']
        check(arrivals.setdefault(seed, trace) == trace, 'regional demand pairing')
        check(resources.setdefault(key, ident['profile']) == ident['profile'], 'regional hardware pairing')
        fair_metrics(path, row)
        row['arms'] = {name: {k:s[k] for k in ('completed_ms','p99_ms','timeout','n','inter_pct',
                                               'inter_ms','first_ms','cpu_ms','peak_cpu','peak_link')}
                       for name,s in read(path/'summary.json').items()}
        row['network'] = network_evidence(path, ident, header)
    check(len({json.dumps(p,sort_keys=True) for p in resources.values()}) == len(resources),
          'duplicate regional hardware')
    return dict(demand_seeds=sorted(arrivals), resource_keys=sorted(resources),
                paired_inputs=True, paired_hardware=True)


def restore_counts(path, ident, *, include_marks=False):
    """Recover exactly the recorded AP/service marks without starting the engine."""
    import numpy as np
    from simulation.demand import CityDemand
    demand = CityDemand(ident['seed'])
    check(demand.plan.identity == ident['plan'], 'population mismatch')
    traces = read(path/'input.json')
    counts, cursor, marks = [], 0, []
    for t in traces:
        rows = demand.table(t['start_s'], t['end_s'], cursor)
        rows['t'] -= traces[0]['start_s']
        check(len(rows) == t['count'] and hashlib.sha256(rows).hexdigest() == t['sha256'],
              'recorded request fingerprint')
        cursor += len(rows)
        counts.append(np.bincount(rows['access']*10 + rows['service'], minlength=320).reshape(32,10))
        if include_marks and t['end_s']-t['start_s'] == 7200:
            marks.append(np.column_stack((rows['access'], rows['service'])))
    if include_marks:
        return np.array(counts[:-1]), np.concatenate(marks)
    return np.array(counts[:-1])  # settlement arrivals are not scored


def placement_families(ident):
    """Two ordinary-node controls, crossed with the six observed fast bundles."""
    import itertools
    import numpy as np
    from simulation.reward import legal
    svc, profile = ident['services'], ident['profile']
    chains = svc['services']
    fast = [0, 8, 24]
    ordinary = [i for i in range(32) if i not in fast]
    fixtures = {k: np.array(x, bool) for k,x in ident['fixtures'].items()}
    home, office = fixtures['split_home'], fixtures['split_office']
    base = home.copy()
    base[:,fast] = False
    check(all(np.array_equal(x[:,ordinary], base[:,ordinary]) for x in fixtures.values()),
          'ordinary layout changed')
    # (service, origin, destination), a capacity witness, not a deployment policy.
    moves = [(0,16,9),(1,9,5),(2,1,28),(3,19,1),(3,31,11),(4,25,17),
             (4,28,5),(5,13,25),(6,29,12),(7,27,11),(8,20,29),(9,11,4)]
    covered = base.copy()
    for service, a, b in moves:
        stages = chains[service]
        check(a in ordinary and b in ordinary and covered[stages,a].all()
              and not covered[stages,b].any(), 'invalid transfer')
        covered[stages,a], covered[stages,b] = False, True
    check(np.array_equal(base.sum(1), covered.sum(1)), 'replica count changed')

    def coverage(x):
        whole = np.array([x[chain].all(0) for chain in chains])
        check(whole[:,ordinary].any(0).all() and legal(x), 'ordinary sites')
        return whole.reshape(10,4,8).any(2).sum(0).tolist()

    bundles = sorted({tuple(np.flatnonzero(x[:,i]).tolist())
                      for x in (home, office) for i in fast})
    check(len(bundles) == 6, 'bundle count')
    choices = list(itertools.product(range(6), repeat=3))
    families = {}
    for name, ordinary_layout in [('original', base), ('covered', covered)]:
        mats = np.repeat(ordinary_layout[None,:,:], len(choices), axis=0)
        for m, choice in zip(mats, choices):
            for node, k in zip(fast, choice):
                m[list(bundles[k]),node] = True
            check(legal(m), 'infeasible candidate')
        families[name] = mats
    probes = {}
    for name in ('split_home','split_office','split_mixed'):
        hits = np.flatnonzero((families['original'] == fixtures[name]).all((1,2)))
        check(len(hits) == 1, 'missing control')
        probes[name] = int(hits[0])
    union = (home | office)[:,fast]
    def storage(key):
        cost = np.asarray(svc[key+'_stage'])
        return dict(capacity=[profile[key+'_node'][i] for i in fast],
                    per_site=(union.T @ cost).tolist(), unique=float(cost @ union.any(1)))
    evidence = dict(fast=fast, ordinary_stages=int(base.sum()), moves=moves,
                    original_coverage=coverage(base), covered_coverage=coverage(covered),
                    bundles=bundles, legal_per_family=len(choices),
                    union_ram_gib=storage('ram'), union_ssd_gib=storage('ssd'))
    return evidence, choices, families, probes


def isolated_costs(ident, mats, path_time):
    """Minimum serial path time by legal layout, AP and service, no load or policy."""
    import numpy as np
    s, p = ident['services'], ident['profile']
    cpu = np.asarray(p['cpu'])
    costs = []
    for chain in s['services']:
        remaining = 0.
        for k in reversed(chain):
            work = np.where(mats[:,k,:], s['work'][k] / cpu + remaining, np.inf)
            remaining = (path_time * s['input'][k] + work[:,None,:]).min(2)
        costs.append(1000 * (remaining + s['input'][chain[0]] / p['ap_mbps']))
    return np.stack(costs, axis=2)


def window_comparison(counts, choices, costs):
    """All windows use the same physical costs. Only request weights change."""
    import numpy as np
    total = counts.sum((1,2))
    mass = counts.reshape(len(total), -1) @ costs.reshape(len(costs), -1).T
    fixed = mass.sum(0).argmin()
    best = mass.argmin(1)
    sets = {}
    for i, choice in enumerate(choices):
        sets.setdefault(tuple(sorted(choice)), []).append(i)
    by_mix = np.stack([mass[:,idx].min(1) for idx in sets.values()], axis=1)
    permuted = by_mix.sum(0).min()
    top_two = np.sort(by_mix, axis=1)[:,:2]
    static = mass[:,fixed].sum()/total.sum()
    varying = mass.min(1).sum()/total.sum()
    check(varying <= permuted/total.sum()+1e-9 <= static+2e-9, 'nested layout families')
    return dict(fixed=choices[fixed], fixed_ms=float(static), varying_ms=float(varying),
                all_changes_ms=float(static-varying), relocation_only_ms=float(static-permuted/total.sum()),
                window_best=[choices[i] for i in best],
                next_composition_gap_ms=((top_two[:,1]-top_two[:,0])/total).tolist(),
                per_window_saving_ms=((mass[:,fixed]-mass.min(1))/total).tolist())


def isolate_demand(counts, choices, costs):
    import numpy as np
    volumes = counts.sum(1)
    check((volumes > 0).all(), 'missing conditional AP distribution')
    location_fixed = volumes[:,None,:] * (counts.sum(0) / volumes.sum(0))
    mix_fixed = counts / volumes[:,None,:] * (volumes.sum(0) / volumes.sum()) * volumes.sum(1)[:,None,None]
    for alternative in (location_fixed, mix_fixed):
        check(np.allclose(alternative.sum((1,2)), volumes.sum(1)), 'window volume')
    return {k: window_comparison(n, choices, costs) for k,n in (
        ('observed', counts), ('fixed_location', location_fixed), ('fixed_mix', mix_fixed))}


def network_evidence(path, ident, header):
    """Measured directed cuts and conservative bounds for the recorded traffic."""
    import numpy as np
    from simulation.native.configuration import _cpp_array
    p, s = ident['profile'], ident['services']
    links = [pair for u,v,_ in p['edges'] for pair in ((u,v),(v,u))]
    bw = np.array(p['directed_bandwidth_mbps'])
    cuts = [[i for i,(a,b) in enumerate(links) if a//8 == r and b//8 != r] for r in range(4)]
    cross = sum(cuts, [])
    local = sorted(set(range(len(links))) - set(cross))
    check(len(cross) == 8 and len(local) == 96, 'region cuts')
    # A request cannot use a directed link for two consecutive transmissions
    # if no destination reached via the link is an origin using the same link.
    routes, length = (_cpp_array(header,k) for k in ('ROUTE','ROUTE_L'))
    src, dst = [[set() for _ in links] for _ in range(2)]
    for a in range(32):
        for b in range(32):
            hops = routes[a][b][:length[a][b]]
            check(len(set(hops)) == len(hops) <= 6, 'repeated route hop')
            for i in hops:
                src[i].add(a)
                dst[i].add(b)
    check(all(x.isdisjoint(y) for x,y in zip(src,dst)), 'consecutive link use')
    check(max(map(len,s['services'])) == 3 and p['deadline_seconds'] <= 60, 'link bound domain')
    sizes = np.array(s['input'])
    per_service = [max(sizes[chain[::2]].sum(), sizes[chain[1]]) for chain in s['services']]
    # Include the entire previous minute for traffic in flight at each boundary.
    offered = np.array(read(path/'minute_rates.json')) @ per_service
    demand = offered.reshape(12,120).sum(1) + np.r_[0., offered[119:-1:120]]
    arms = {}
    for name,summary in read(path/'summary.json').items():
        windows = read(path/(name+'.json'))['windows']
        u = np.array([w['utilization'][32:136] for w in windows])
        def peak(indices):
            t, j = np.unravel_index(u[:,indices].argmax(), (12,len(indices)))
            i = indices[j]
            return dict(link=links[i], gs=int(t+1), pct=float(100*u[t,i]), mbps=float(u[t,i]*bw[i]))
        outbound = np.stack([(u[:,idx] @ bw[idx]) / bw[idx].sum() for idx in cuts], axis=1)
        sharing = sharing_estimates(summary, windows, 1000*p['deadline_seconds'])
        # Estimated integral of excess simultaneous flows bounds wall time with
        # any shared link. Include the kernel completion tolerance per hop.
        excess_s = sharing['wired']['high_ms']*summary['completed']/1000 + summary['n']*18e-8
        arms[name] = dict(cross=peak(cross), local=peak(local), egress_peak_pct=float(100*outbound.max()),
                          any_shared_time_upper_pct=100*excess_s/86400)
        if ident.get('city_profile') == 'regional':
            busy = np.asarray([w['busy_s'] for w in windows])
            shared = np.asarray([w['shared_s'] for w in windows])
            check(busy.shape == shared.shape == (12,104) and (shared >= -1e-8).all()
                  and (shared <= busy + 1e-8).all(), 'measured wired intervals')
            check(np.allclose(busy, u*7200, rtol=0, atol=.01), 'wired service and busy time')
            arms[name].update(busy_link_s=float(busy.sum()), shared_link_s=float(shared.sum()),
                              cross_busy_link_s=float(busy[:,cross].sum()),
                              cross_shared_link_s=float(shared[:,cross].sum()),
                              cross_shared_busy_pct=float(100*shared[:,cross].sum()/busy[:,cross].sum()))
    return dict(cross_links=[links[i] for i in cross], egress_mbps=[int(bw[x].sum()) for x in cuts],
                arbitrary_layout_link_upper_pct=float(100*demand.max()/120/bw.min()), arms=arms)


def cross_day_mix(path, other, volumes):
    """Weight opposite-day per-service means by target service shares alone."""
    import numpy as np
    measured, estimate = [], []
    for name in ('split_home','split_office','split_mixed'):
        train = read(other/(name+'.json'))['windows']
        times = [1000*sum(w['by_service'][s]['done_s'] for w in train) /
                 sum(w['by_service'][s]['completed'] for w in train) for s in range(10)]
        estimate.append((volumes @ times)/volumes.sum(1))
        measured.append([w['completed_ms'] for w in read(path/(name+'.json'))['windows']])
    correct = np.argmin(measured, axis=0) == np.argmin(estimate, axis=0)
    gap = np.subtract(measured[0], measured[1])
    return dict(winners_matched=int(correct.sum()),
                home_office_gap_mae_ms=float(np.abs(gap - (estimate[0]-estimate[1])).mean()))


def structure_review(folder, result):
    import subprocess
    import numpy as np
    from simulation.native.configuration import _cpp_array
    from simulation.native.inputs import ENVIRONMENT
    from simulation.native.paths import NATIVE, PROJECT
    # JSON records integer node IDs as strings in the isolated position map.
    check(json.loads(json.dumps(result)) == read(folder/'review/paired.json'), 'frozen ledger mismatch')
    header = (NATIVE/'scenario.hpp').read_text(encoding='utf-8')
    path_time = np.asarray(_cpp_array(header, 'PATH_TIME'))
    rows = result['groups']
    first = read(folder/rows[0]['folder']/'identity.json')
    check(first['profile'] == ENVIRONMENT, 'hardware mismatch')
    evidence, choices, families, probes = placement_families(first)
    data, counts, costs = {}, {}, {}
    for g in rows:
        name, key, seed = g['folder'], g['payload'], g['demand']
        path = folder/name
        identity = read(path/'identity.json')
        if seed not in counts:
            counts[seed] = restore_counts(path, identity)
        if key not in costs:
            costs[key] = {k: isolated_costs(identity, mats, path_time) for k,mats in families.items()}
        other, = [r['folder'] for r in rows if r['payload']==key and r['demand']!=seed]
        n = counts[seed]
        rate = np.array(read(path/'minute_rates.json')).reshape(12,120,10).sum(1)*60
        check(np.allclose(n.sum(1), rate, rtol=0, atol=1e-6), 'arrival rates')
        reference = {arm: float((costs[key]['original'][i]*n.sum(0)).sum()/n.sum())
                     for arm,i in probes.items()}
        data[name] = dict(cross_day=cross_day_mix(path, folder/other, n.sum(1)),
                          isolated_original_probes_ms=reference,
                          network=network_evidence(path, identity, header),
                          isolated={k: isolate_demand(n, choices, c) for k,c in costs[key].items()})
    all_counts = np.concatenate(list(counts.values()))
    both = {k: {name: window_comparison(all_counts, choices, c) for name,c in v.items()}
            for k,v in costs.items()}
    return dict(review_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=PROJECT,
                                                       text=True).strip(),
                physical_commit=first['commit'], additional_gs=0, arrival_fingerprints=13*len(counts),
                distinct_arrivals=int(all_counts.sum()), placements=evidence, groups=data,
                isolated_two_days=both)


def calendar_dispatch(ident, counts, paths):
    """Isolated first-stage choices on the original two calendar layouts, all arrivals."""
    import numpy as np
    profile, services = ident['profile'], ident['services']
    cpu = np.asarray(profile['cpu'])
    mats = [np.asarray(ident['fixtures']['split_' + k], bool) for k in ('home', 'office')]
    check(counts.shape == (12, len(cpu), len(services['services'])), 'calendar dimensions')
    day = counts[4:9].sum(0)  # nominal 08-18 windows, no wait for quiescence
    weights = [counts.sum(0) - day, day]
    total = int(counts.sum())
    changed_mask = unavailable = changed_best = misses = 0
    loss = 0.
    for j, chain in enumerate(services['services']):
        first = chain[0]
        if not np.array_equal(mats[0][first], mats[1][first]):
            changed_mask += int(counts[:,:,j].sum())
        full, immediate = [], []
        for mat in mats:
            suffix = 0.
            for k in reversed(chain):
                local = paths * services['input'][k] + np.where(mat[k], services['work'][k] / cpu, np.inf)
                cost = local + suffix
                suffix = cost.min(1)
            full.append(cost)
            immediate.append(local)
        for i, n in enumerate(weights):
            # Give ties to the old/local rule whenever any of its minimizers works.
            w = n[:,j]
            optimum = full[i].min(1)
            def excess(other):
                best = other <= other.min(1, keepdims=True) + 1e-12
                return np.where(best, full[i], np.inf).min(1) - optimum
            old = excess(full[1-i])
            myopic = excess(immediate[i])
            unavailable += int(w[np.isinf(old)].sum())
            changed_best += int(w[np.isfinite(old) & (old > 1e-12)].sum())
            misses += int(w[myopic > 1e-12].sum())
            loss += float(w @ myopic)
    return dict(arrivals=total, first_candidates_differ=changed_mask,
                other_best_unavailable=unavailable, other_best_legal_but_slower=changed_best,
                immediate_only_slower=misses, immediate_only_loss_ms=1000*loss/total)


def _regional_matrices(candidates):
    """Keep ordinary tiers fixed and enumerate every fast bundle at each gateway."""
    import itertools
    import numpy as np
    fast = [0,8,16,24]
    bundles = sorted({tuple(np.flatnonzero(m[:,i]).tolist()) for m in candidates for i in fast})
    choices = list(itertools.product(range(len(bundles)), repeat=4))
    fixed = candidates[0].copy()
    fixed[:,fast] = False
    for candidate in candidates:
        other = candidate.copy()
        other[:,fast] = False
        check(np.array_equal(fixed, other), 'ordinary layouts')
    mats = np.repeat(fixed[None,:,:], len(choices), axis=0)
    for m, ids_at_sites in zip(mats, choices):
        for node, j in zip(fast, ids_at_sites):
            m[list(bundles[j]),node] = True
    return fast, bundles, choices, mats


def _regional_costs(ident, mats):
    import numpy as np
    from simulation.city_budget import path_time
    p, svc = ident['profile'], ident['services']
    check(mats.any(2).all(), 'stage coverage')
    for kind, tol in [('ram',1e-6),('ssd',1e-5)]:
        used = mats.transpose(0,2,1) @ np.asarray(svc[kind+'_stage'])
        check((used <= np.asarray(p[kind+'_node'])+tol).all(), 'candidate capacity')
    return isolated_costs(ident, mats, path_time(p))


def multiday_layout_costs():
    """Use the same 6^4 legal layouts on the selected regional hardware, independent of demand."""
    from simulation.city_layouts import regional_layouts
    from simulation.native.inputs import CITY_PROFILE, REGIONAL_PROFILES, ENVIRONMENT, SERVICES
    check(CITY_PROFILE in REGIONAL_PROFILES, 'select a regional profile')
    candidates = [m for day in (0, 5) for name, m in regional_layouts(day).items()
                  if name.startswith('split_')]
    _, bundles, choices, mats = _regional_matrices(candidates)
    check(len(choices) == 6**4, 'regional layout family')
    costs = _regional_costs(dict(profile=ENVIRONMENT, services=SERVICES), mats)
    return list(map(list, bundles)), list(map(list, choices)), costs


def multiday_layout_metrics(rates, costs):
    """Empty-system opportunities on 28 days. Layout IDs index the original choices, from zero."""
    import numpy as np
    rates, costs = np.asarray(rates, float), np.asarray(costs, float)
    check(rates.shape == (2688, 32, 10) and np.isfinite(rates).all() and (rates >= 0).all(),
          '28 days of quarter-hour demand')
    check(costs.ndim == 3 and len(costs) and costs.shape[1:] == (32, 10)
          and np.isfinite(costs).all() and (costs >= 0).all(), 'layout cost table')
    # Weight snapshots by volume within each two-hour window, then give all windows equal weight.
    mass = rates.reshape(336, 8, 320).sum(1)
    total = mass.sum(1, keepdims=True)
    check((total > 0).all(), 'empty two-hour window')
    windows = (mass / total) @ costs.reshape(len(costs), 320).T
    fixed = int(windows.mean(0).argmin())
    weekly = windows.reshape(4, 84, -1).mean(0)
    days = windows.reshape(28, 12, -1).mean(1)
    blocks = days.reshape(14, 2, -1).mean(1)
    saving = blocks[:,fixed] - blocks.min(1)
    # Transfer yesterday's best layout only. Today's demand never enters its selection.
    previous = days[:-1].argmin(1)
    carried = days[np.arange(1, 28), previous]
    coverage = ((blocks - blocks.min(1, keepdims=True)) <= 1. + 1e-10).sum(0)
    return dict(static_id=fixed, static_ms=float(windows[:,fixed].mean()),
                weekly_ms=float(weekly.min(1).mean()), window_ms=float(windows.min(1).mean()),
                block48_best_ids=blocks.argmin(1).tolist(), block48_saving_ms=saving.tolist(),
                static_within_1ms_blocks=int((saving <= 1. + 1e-10).sum()),
                max_coverage_1ms_blocks=int(coverage.max()),
                next_day_saving_ms=float((days[1:,fixed] - carried).mean()))


def multiday_mix(rates):
    """Total variation of joint region-service shares on the original 15 min grid."""
    import numpy as np
    v = rates.reshape(2688, 4, 8, 10).sum(2).reshape(2688, 40)
    v /= v.sum(1, keepdims=True)
    def tv(n):
        return .5 * np.abs(v[n:] - v[:-n]).sum(1)
    day = np.arange(27 * 96) // 96
    change = (day % 7 >= 5) != ((day + 1) % 7 >= 5)
    values = dict(lag12h=tv(48), lag24h_same_type=tv(96)[~change],
                  lag24h_type_change=tv(96)[change], lag7d=tv(672))
    return {name: dict(pairs=len(x), mean_tv=float(x.mean()), p90_tv=float(np.quantile(x, .90)))
            for name, x in values.items()}


PHYSICS_SEEDS = (16041, 16042, 27041, 27042)
PHYSICS_KEYS = (16043, 16044)
PHYSICS_DAYS = 8
CONSTANT = ('mixed', 'fixed', 'initial')
PHYSICS_ARMS = (*CONSTANT, 'calendar', 'follow', 'timing', 'block48')
# Sensitivity prices from REGIONAL_DST_REWARD_20261213, not training settings.
PRICES = {'raw': (.08, .04), '8h': (.10, .4 / (10 * (23/272))),
          '48h': (.10, 2.4 / (10 * (23/272))), '72h': (.10, 3.6 / (10 * (23/272)))}


def paid_path(cost, move, offers=None):
    """Offline optimal path for additive isolated block costs. No queue outcomes."""
    import numpy as np
    n = cost.shape[1]
    previous = np.arange(n)
    value = cost[0].copy()
    if offers is not None:
        value[previous != offers[0]] = np.inf
    parents = []
    for i, row in enumerate(cost[1:], 1):
        targets = previous if offers is None else np.array([offers[i]])
        choices = value[:, None] + move[:, targets]
        parent = previous.copy()
        best = choices.argmin(0)
        improve = choices[best, np.arange(len(targets))] < value[targets]
        parent[targets[improve]] = best[improve]
        parents.append(parent)
        value = row + value[parent] + move[parent, previous]
    path = [int(value.argmin())]
    for parent in reversed(parents):
        path.append(int(parent[path[-1]]))
    path.reverse()
    same(value.min(), sum(cost[i,x] for i,x in enumerate(path)) +
         sum(move[x,y] for x,y in zip(path,path[1:])), 'path reconstruction')
    return path


def multiday_physics_plans(demand):
    """Precompute all fixed controls, using intensities only, before any arrivals."""
    import numpy as np
    from simulation.city_layouts import regional_layouts
    from simulation.native.inputs import ENVIRONMENT, SERVICES
    from simulation.reward import footprint
    candidates = [m for day in (0,5) for k,m in regional_layouts(day).items()
                  if k.startswith('split_')]
    fast, bundles, choices, mats = _regional_matrices(candidates)
    check(len(mats)==1296, 'unregistered matrix family')
    costs = _regional_costs(dict(profile=ENVIRONMENT,services=SERVICES),mats)
    ids = {m.tobytes():i for i,m in enumerate(mats)}
    # The first day provides observations only. Days 1..8 are scored from an empty start.
    rates = np.stack([demand.rates(t) for t in range(0,(PHYSICS_DAYS+1)*86400,900)])
    mass = rates.reshape(-1,8,320).sum(1)
    windows = (mass/mass.sum(1,keepdims=True)) @ costs.reshape(len(mats),320).T
    daily = windows.reshape(-1,12,len(mats))
    offers = daily[:-1].sum(1).argmin(1)
    alpha,beta = PRICES['48h']
    paid = daily[1:] + 100*alpha*np.array([footprint(m) for m in mats])
    # Factored per-site price of moving x -> y, including directional removals.
    move = np.zeros((len(mats),len(mats)))
    for j, node in enumerate(fast):
        local = np.zeros((len(bundles),28,32),dtype=bool)
        for i,bundle in enumerate(bundles):
            local[i,list(bundle),node] = True
        price = np.array([[footprint(y & ~x)+.25*footprint(x & ~y)
                           for y in local] for x in local])
        index = np.asarray(choices)[:,j]
        move += 100*beta*price[index[:,None],index]
    calendar = []
    for day in range(1, PHYSICS_DAYS+1):
        base = regional_layouts(day)
        calendar.extend(ids[base['split_office' if 4<=i<9 else 'split_home'].tobytes()]
                        for i in range(12))
    days = paid.sum(1)
    n = 12*PHYSICS_DAYS
    plans = dict(mixed=[ids[regional_layouts(0)['split_mixed'].tobytes()]]*n,
                 fixed=[int(days.sum(0).argmin())]*n, initial=[int(offers[0])]*n,
                 calendar=calendar, follow=np.repeat(offers,12).tolist(),
                 timing=np.repeat(paid_path(days,move,offers),12).tolist(),
                 block48=np.repeat(paid_path(days.reshape(-1,2,len(mats)).sum(1),move),24).tolist())
    return plans, {i:mats[i] for i in sorted(set().union(*plans.values()))}


def multiday_review(output):
    """Paired demand and layout audit. Never construct a native engine or call a policy."""
    import subprocess
    import numpy as np
    from simulation.demand import CityDemand
    from simulation.native.inputs import CITY_KEY, CITY_PROFILE, CITY_DEMAND
    from simulation.native.paths import PROJECT
    check(CITY_PROFILE == 'regional_multiday', 'select regional_multiday')
    check(CITY_DEMAND['knot_seconds'] == 900, 'quarter-hour demand')
    bundles, choices, costs = multiday_layout_costs()
    result = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=PROJECT, text=True).strip(),
                  hardware=CITY_KEY, physical_gs=0, scope='28 days, isolated paths, no queues or prices',
                  projects=CITY_DEMAND['multiday'], fast_nodes=[0,8,16,24], bundles=bundles,
                  legal_layouts=len(choices), choices_order='lexicographic product of bundle IDs, repeat=4',
                  groups={})
    daily = []
    for seed in (16041, 16042, 27041, 27042):
        row = {}
        for profile in ('regional', 'regional_multiday'):
            d = CityDemand(seed, training_steps=336, regional_control=profile == 'regional')
            rates = np.stack([d.rates(t) for t in range(0, 28*86400, d.dt)])
            totals = rates.sum((1,2))
            if profile == 'regional':
                original = totals
            else:
                np.testing.assert_allclose(totals, original, rtol=0., atol=1e-10)
                row['max_total_rps_error'] = float(np.max(np.abs(totals - original)))
                row['projects'] = [[run for run in stream['runs'] if run[1] > 0] for stream in d._projects]
            row[profile] = dict(plan=d.plan.identity, intensity_sha256=hashlib.sha256(rates).hexdigest(),
                                mix=multiday_mix(rates), layouts=multiday_layout_metrics(rates, costs))
            region = rates.reshape(28, 96, 4, 8, 10).sum(3)
            for day, snapshots in enumerate(region):
                for start, end in ((0,8), (8,18), (18,24)):
                    avg = snapshots[start*4:end*4].mean(0)
                    for index, values in enumerate(avg):
                        daily.append([seed, profile, day, start, end, index, *values])
        result['groups'][seed] = row
    output.mkdir(parents=True, exist_ok=False)
    with (output/'daily.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','profile','day','start_hour','end_hour','region',
                         *[f'rps_{i}' for i in range(10)]])
        writer.writerows(daily)
    (output/'days.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(hardware=CITY_KEY, physical_gs=0, seeds=list(result['groups']))))


def regional_structure(folder, result, dispatch=None):
    """Fixed ordinary tiers, all permutations and repetitions of the preset fast bundles."""
    import numpy as np
    from simulation.city_budget import path_time
    from simulation.native.inputs import CITY_PROFILE
    check(CITY_PROFILE == 'regional', 'select --city-profile regional')
    check(json.loads(json.dumps(result)) == read(folder/'review/paired.json'), 'regional ledger mismatch')
    groups = result['groups']
    ids = {g['folder']: read(folder/g['folder']/'identity.json') for g in groups}
    candidates = [np.array(x, bool) for ident in ids.values()
                  for k,x in ident['fixtures'].items() if k.startswith('split_')]
    fast, bundles, choices, mats = _regional_matrices(candidates)
    traces, costs, rows = {}, {}, {}
    for name, ident in ids.items():
        p, svc = ident['profile'], ident['services']
        seed, key = ident['seed'], ident['city_key']
        if seed not in traces:
            traces[seed] = restore_counts(folder/name, ident)
        if key not in costs:
            costs[key] = _regional_costs(ident, mats)
        n = traces[seed]
        if dispatch is not None:
            dispatch[name] = calendar_dispatch(ident, n, path_time(p))
        regional = n.reshape((12,4,8,10)).sum(2)
        row = isolate_demand(n, choices, costs[key])
        row['video_requests_by_region'] = regional[:,:,2].tolist()
        row['region_ssd_gib'] = np.asarray(p['ssd_node']).reshape(4,8).sum(1).tolist()
        row['all_services_ssd_gib'] = sum(svc['ssd_stage'])
        rows[name] = row
    return dict(physical_commit=groups[0]['commit'], additional_gs=0, fast=fast, bundles=bundles,
                legal_per_hardware=len(choices), groups=rows)


def compare_first_dispatch(records, stage, original, changed, ident, counts):
    """Use the same recorded queues twice. Only the downstream placement changes."""
    import numpy as np
    from simulation.city_budget import path_time
    p, s = ident['profile'], ident['services']
    cpu, paths = np.asarray(p['cpu']), path_time(p)
    h = np.flatnonzero(changed[stage])
    check(np.array_equal(original[stage], changed[stage]), 'first-stage eligibility')
    f = records[f'features_{stage}']
    action = records[f'actions_{stage}']
    ids, downstream = records[f'ids_{stage}'], records[f'next_{stage}']
    check(len(action) == counts.sum() == len(np.unique(ids)) and len(action) > 0, 'first-stage count')
    check(np.all(f[:,:,0] == (cpu[h]/20).astype('f4')) and
          np.all(f[:,:,4] == np.float32(s['work'][stage]/2)), 'first-stage compute')
    # Match the native float feature round trip before combining in float64.
    scale = lambda i,n: (f[:,:,i] * np.float32(n)).astype('f8')
    immediate = (scale(1,20)+scale(4,2))/scale(0,20) + scale(3,1)*(1 + .06*scale(2,20))
    def future(matrix):
        v = np.flatnonzero(matrix[stage+1])
        return (paths[np.ix_(h,v)] * s['input'][stage+1]
                + s['work'][stage+1]/cpu[v]).min(axis=1).astype('f4').astype('f8')
    old, new = future(original), future(changed)
    check((f[:,:,5] == new).all(), 'recorded continuation')
    actual = h[np.argmin(immediate + .45*new, axis=1)]
    previous = h[np.argmin(immediate + .45*old, axis=1)]
    check(np.array_equal(actual, action), 'native P3 reconstruction')
    changed_action = action != previous
    active = downstream >= 0
    check(changed[stage+1,downstream[active]].all(), 'next-stage eligibility')
    # An independent empty-system calculation with full suffix costs. The
    # shared first decision may use the AP and service, but not the layout.
    chain, = [c for c in s['services'] if c[0] == stage]
    def costs(matrix, communication):
        rest = 0.
        for k in reversed(chain):
            compute = np.where(matrix[k], s['work'][k]/cpu + rest, np.inf)
            q = paths*s['input'][k]*(1 if k == stage else communication) + compute
            rest = q.min(1)
        return q[:,h]
    def opportunity(communication):
        a, b = costs(original, communication), costs(changed, communication)
        fixed = ((a+b)/2).min(1)
        informed = (a.min(1)+b.min(1))/2
        gap = 1000*(fixed-informed)
        return dict(equal_prior_loss_ms=float(np.average(gap,weights=counts)),
                    no_common_minimum_pct=float(np.average(gap > 1e-8,weights=counts)*100))
    return dict(n=len(action), changed=int(changed_action.sum()), change_pct=float(100*changed_action.mean()),
                immediate_only_diff_pct=float(100*(action!=h[immediate.argmin(1)]).mean()),
                downstream_decisions=int(active.sum()),
                downstream_local_region_pct=float(100*(action[active]//8==downstream[active]//8).mean()),
                downstream_same_host_pct=float(100*(action[active]==downstream[active]).mean()),
                isolated=opportunity(1), free_interstage=opportunity(0))


def coupling_review(folder):
    import numpy as np
    from simulation.native.paths import RESULTS
    from simulation.native.inputs import CITY_PROFILE
    from simulation.city_layouts import downstream_swap
    check(CITY_PROFILE == 'regional', 'select regional demand')
    baseline = RESULTS/'ENV_REGIONAL_20261213'
    frozen = read(baseline/'review/paired.json')['source_sha256']
    evidence, traces, groups, by_ap = {}, {}, [], {}
    def load_record(path, control=False):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if control:
            check(frozen[path.relative_to(baseline).as_posix()] == digest, 'original evidence')
        else:
            evidence[path.relative_to(folder).as_posix()] = digest
        return read(path)
    for seed, day in REGIONAL_DAYS.items():
        for key in REGIONAL_KEYS:
            name = f'd{seed}_r{key}'
            before, after = baseline/name, folder/name
            base = load_record(before/'identity.json', True)
            ident = load_record(after/'identity.json')
            check(all(base[k] == ident[k] for k in ('seed','city_key','start_day','plan','profile','services',
                  'demand_config','dispatch','city_profile')), 'paired inputs and hardware')
            check(ident['runtime']['native']['artifacts'] == base['runtime']['native']['artifacts']
                  and ident['start_day']==day, 'same physical engine')
            check(load_record(before/'input.json',True)==load_record(after/'input.json'), 'request fingerprints')
            home = np.array(base['fixtures']['split_home'], bool)
            swap = np.array(ident['fixtures']['split_swap'], bool)
            check(np.array_equal(home, ident['fixtures']['split_home']) and
                  np.array_equal(downstream_swap(home), swap), 'only exchange downstream replicas')
            if seed not in traces:
                traces[seed] = restore_counts(before, base, include_marks=True)
            n, marks = traces[seed]
            ledgers = [load_record(before/'split_home.json',True), load_record(after/'split_swap.json')]
            for ledger, arm in zip(ledgers, ('split_home','split_swap')):
                a, windows = ledger['summary'], ledger['windows']
                check(a['physical_gs'] == len(windows) == 12 and a['pending_scored'] == 0
                      and a['n'] == a['completed']+a['timeout'] == n.sum(), 'scored day')
                for i,w in enumerate(windows):
                    check(w['layout']==arm and not w['changed'] and not w['code'] and
                          w['n'] == n[i].sum() and w['n']==w['timeout']+w['completed'], 'cohort')
                same(a['completed_ms'], 1000*sum(w['done_s'] for w in windows)/a['completed'], 'day mean')
                same(a['completed_ms'], sum(a[k+'_ms'] for k in ('radio','first','inter','cpu')), 'parts')
            path = after/'choices.npz'
            evidence[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as records:
                rows = {kind: compare_first_dispatch(records, stage, home, swap, ident, n[:,:,service].sum(0))
                        for kind,stage,service in (('video',6,2), ('ar',24,8))}
                for kind,k,service in (('video',6,2), ('ar',24,8)):
                    ids = records[f'ids_{k}']
                    check(np.array_equal(np.sort(ids), np.flatnonzero(marks[:,1] == service)),
                          'request coverage by service')
                    hist = np.zeros((32,32), dtype=np.int64)
                    np.add.at(hist, (marks[ids,0], records[f'actions_{k}']), 1)
                    by_ap[seed,key,kind] = hist
            outcomes = [{k:l['summary'][k] for k in ('n','completed_ms','p99_ms','timeout','inter_ms',
                         'inter_pct','cpu_ms','first_ms','colocated_pct')} for l in ledgers]
            groups.append(dict(folder=name, base_commit=base['commit'], commit=ident['commit'],
                               original=outcomes[0], swapped=outcomes[1], dispatch=rows))
    check(len({g['commit'] for g in groups})==1, 'mixed probe versions')
    # Exploratory check of simple repetition on one fixed deployment. Use
    # only the other day's modal host for this service, AP, and hardware.
    for group in groups:
        ident = read(folder/group['folder']/'identity.json')
        seed, key = ident['seed'], int(ident['city_key'])
        other, = [s for s in REGIONAL_DAYS if s != seed]
        for kind,row in group['dispatch'].items():
            target, reference = by_ap[seed,key,kind], by_ap[other,key,kind]
            check((reference.sum(1)>0).all(), 'missing AP reference')
            matches = target[np.arange(32),reference.argmax(1)].sum()
            row['other_day_modal_matches'] = int(matches)
            row['other_day_modal_pct'] = float(100*matches/row['n'])
    rows = [r for g in groups for r in g['dispatch'].values()]
    total = sum(r['n'] for r in rows)
    return dict(physical_gs=12*len(groups), reused_control_gs=12*len(groups),
                traced=total, changed=sum(r['changed'] for r in rows), groups=groups,
                source_sha256=evidence)


def _check_plan(plans, n):
    check(set(plans) == set(PHYSICS_ARMS) and all(len(p)==n for p in plans.values()), 'arm grid')
    for name in CONSTANT:
        check(len(set(plans[name]))==1, 'static changed')
    for name, step in [('follow',12), ('timing',12), ('block48',24)]:
        seq = plans[name]
        check(all(seq[i]==seq[i-i%step] for i in range(n)), 'block boundary')
    seq = plans['timing']
    check(seq[0]==plans['initial'][0]==plans['follow'][0], 'common starting offer')
    check(all(seq[i] in (seq[i-1], plans['follow'][i]) for i in range(12,n,12)),
          'timing used a different proposal')


def _audit_run(raw, plan, inputs, matrices, footprint):
    """Reconstruct charges from binary matrices; check all arrival cohorts."""
    import numpy as np
    rows, stats, live = raw['windows'], raw['summary'], raw['active']
    n = len(plan)
    check(stats['physical_gs']==len(rows)==n and len(live)==n*120, 'clock')
    same(stats['final_time'], n*7200+1.50001, 'one tail')
    previous = matrices[plan[0]]
    for i, (w, mid, inp) in enumerate(zip(rows, plan, inputs)):
        x = matrices[mid]
        check(w['gs']==i+1 and w['layout']==mid and w['replicas']==x.sum() and
              w['matrix_sha256']==hashlib.sha256(x.tobytes()).hexdigest(), 'installed deployment')
        check(w['start_active']==(live[i*120-1] if i else 0) and w['active']==live[(i+1)*120-1],
              'queue continuity')
        check(w['handover_wait_s']==w['pending_scored']==w['code']==0 and
              w['changed']==w['command']==int((previous!=x).any()) and
              w['toggled']==(previous!=x).sum(), 'transition')
        check(w['request_sha256']==inp['sha256'] and len(w['outcome_sha256'])==64 and
              w['n']==inp['count']==w['timeout']+w['completed'], 'request matching')
        check(len(w['by_service'])==10 and len(w['utilization'])==168 and
              -1e-9<=min(w['utilization'])<=max(w['utilization'])<1.000001, 'resources')
        check(max(abs(w['conservation_error']),abs(w['capacity_error']))<1e-7, 'resource error')
        check(len(w['shared_s'])==len(w['busy_s'])==104 and
              all(-1e-8<=s<=b+1e-8 and b<=7200+1e-8
                  for s,b in zip(w['shared_s'],w['busy_s'])), 'wired occupancy')
        for field in ('n','completed','timeout','done_s','inter_s'):
            same(w[field], sum(s[field] for s in w['by_service']), 'service '+field)
        f = footprint(x)
        g = footprint(x & ~previous) + .25*footprint(previous & ~x)
        same(w['holding'], .08*f, 'holding')
        same(w['switch'], .04*g, 'switch')
        sec = (w['done_s'] + 11.5*w['timeout'])/w['n']
        same(w['penalized_ms'], 1000*sec, 'penalty')
        same(w['completed_ms'], 1000*w['done_s']/w['completed'], 'completion')
        for price,(a,b) in PRICES.items():
            w['reward_'+price] = -10*sec-a*f-b*g
        same(w['reward'], w['reward_raw'], 'original reward')
        w.update(added=int((x & ~previous).sum()), removed=int((previous & ~x).sum()),
                 holding_48h=PRICES['48h'][0]*f, switch_48h=PRICES['48h'][1]*g)
        previous = x
    for field in ('n','completed','timeout','done_s','inter_s','holding','switch','reward'):
        same(stats[field],sum(w[field] for w in rows), 'summary '+field)
    same(stats['completed_ms'], 1000*stats['done_s']/stats['completed'], 'request weighting')
    same(stats['completed_ms'],sum(stats[k+'_ms'] for k in ('radio','first','inter','cpu')),
         'delay decomposition')
    same(stats['penalized_ms'], 1000*(stats['done_s']+11.5*stats['timeout'])/stats['n'], 'weighted penalty')
    check(stats['switched_while_active']==sum(w['changed'] for w in rows if w['start_active']) and
          stats['actual_changes']==sum(w['changed'] for w in rows) and
          stats['pending_scored']==0 and stats['max_clock_error_s']<1e-8, 'settlement')
    for field in ['reward_'+p for p in PRICES]+['holding_48h','switch_48h','added','removed']:
        stats[field] = sum(w[field] for w in rows)


def _physics_group(folder, snapshot, ident, hashes):
    import gzip
    import numpy as np
    cfg = snapshot['config']
    spec = json.dumps(cfg, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    check(hashlib.sha256(spec).hexdigest()==snapshot['config_sha256'] and
          ident['runtime']['configuration_registry_sha256']==snapshot['registry_sha256'] and
          ident['runtime']['native']['artifacts']==snapshot['native_artifacts'] and
          int(cfg['city_resource'])==ident['hardware'] and
          ident['profile']==cfg['city_profile']=='regional_multiday', 'physical configuration')
    check(ident['start_s']==86400 and ident['switch']=='immediate' and ident['dispatch']=='P3',
          'dispatch and day')
    n, traces = 12*PHYSICS_DAYS, ident['inputs']
    check(len(traces)==n+1 and all(t['start_s']==86400+i*7200 and len(t['sha256'])==64
                                   for i,t in enumerate(traces)), 'clock and request hashes')
    for i,t in enumerate(traces):
        same(t['end_s']-t['start_s'],7200 if i<n else 1.50001,'window duration')
    _check_plan(ident['plans'],n)
    matrices = {}
    def footprint(x):
        total = 0.
        for r in ('ram','ssd'):
            fraction = (x.T @ np.array(cfg['services'][r+'_stage'])) / cfg['profile'][r+'_node']
            check(fraction.max()<=1.000001, 'exceeded '+r)
            total += fraction.sum()
        return float(total/16)
    for mid, hosts in ident['hosts'].items():
        x = np.zeros((28,32), dtype=bool)
        check(len(hosts)==28 and all(nodes and min(nodes)>=0 and max(nodes)<32 for nodes in hosts),
              'stage coverage')
        for j,nodes in enumerate(hosts):
            x[j,nodes] = True
        matrices[int(mid)] = x
    runs, prefixes, matched, counts = {}, {}, 0, {}
    for name in PHYSICS_ARMS:
        path = folder/(name+'.json')
        published = path.with_suffix('.json.gz')
        if published.exists():
            data = gzip.decompress(published.read_bytes())
            if path.exists():
                check(data==path.read_bytes(), 'archived ledger differs from local '+str(path))
        else:
            data = path.read_bytes()
        hashes[folder.name+'/'+path.name] = hashlib.sha256(data).hexdigest()
        run = runs[name] = json.loads(data)
        plan = ident['plans'][name]
        _audit_run(run,plan,traces,matrices,footprint)
        # Arrivals immediately before a switch may finish under the next matrix.
        for i,w in enumerate(run['windows']):
            services = [s['n'] for s in w['by_service']]
            check(counts.setdefault(i,services)==services, 'unpaired service counts')
            key = (i, tuple(plan[:i+2]))
            matched += int(key in prefixes)
            check(prefixes.setdefault(key,w['outcome_sha256'])==w['outcome_sha256'], 'matching prefixes')
    return dict(label=f"{ident['seed']}/{ident['hardware']}", runs=runs, repeated_windows=matched,
                baseline=max(CONSTANT,key=lambda a:runs[a]['summary']['reward_48h']))


def _contrast(groups, price, name, reference=None):
    """Per-cell net advantage, normalized across 96 equal-duration windows."""
    rows = []
    key = 'reward_'+price
    for g in groups:
        runs = g['runs']
        base = reference or max(CONSTANT, key=lambda a:runs[a]['summary'][key])
        r, b = runs[name], runs[base]
        gain = [100*(x[key]-y[key]) for x,y in zip(r['windows'], b['windows'])]
        daily = [mean(gain[i:i+12]) for i in range(0,len(gain),12)]
        both = sum(x>1e-8 and y>1e-8 for x,y in zip(daily[::2],daily[1::2]))
        rows.append(dict(pair=g['label'], reference=base, net_ms=mean(gain), daily_ms=daily,
                         both_days_positive=both))
    def arm_stat(g, arm, k):
        return g['runs'][arm]['summary'][k]
    def delta(k):
        return [arm_stat(g,name,k)-arm_stat(g,r['reference'],k) for g,r in zip(groups,rows)]
    net = [x['net_ms'] for x in rows]
    by_seed = {str(s):mean(x['net_ms'] for x in rows if x['pair'].startswith(str(s)+'/'))
               for s in PHYSICS_SEEDS}
    wins = sum(x>1e-8 for x in net)
    persistent = sum(x['both_days_positive']>0 for x in rows)
    return dict(net_ms=mean(net), wins=wins, losses=sum(x< -1e-8 for x in net),
                seed_net_ms=by_seed, persistent_groups=persistent,
                p99_delta_ms=mean(delta('p99_ms')), timeout_delta=sum(delta('timeout')),
                changes_delta=sum(delta('actual_changes')), pairs=rows)


def review_multiday_physics(folder, output):
    pairs = [(s,k) for s in PHYSICS_SEEDS for k in PHYSICS_KEYS]
    check({p.parent.name for p in folder.glob('d*_r*/identity.json')}==
          {f'd{s}_r{k}' for s,k in pairs}, 'incomplete or extra continuous groups')
    demands, groups, hashes, commits = {}, [], {}, set()
    snapshots = {k:read(folder/f'multiday_{k}.json') for k in PHYSICS_KEYS}
    for seed,key in pairs:
        path = folder/f'd{seed}_r{key}'
        ident = read(path/'identity.json')
        check((ident['seed'],ident['hardware'])==(seed,key), 'wrong seed or hardware')
        exogenous = (ident['demand'],ident['inputs'])
        check(demands.setdefault(seed,exogenous)==exogenous, 'unpaired cross-hardware requests')
        commits.add(ident['commit'])
        groups.append(_physics_group(path,snapshots[key],ident,hashes))
    check(len(commits)==1 and len({x[0] for x in demands.values()})==len(demands), 'run identity')
    rows, records, services = [], [], []
    for g in groups:
        for name, run in g['runs'].items():
            tag = dict(pair=g['label'],arm=name,baseline=g['baseline'])
            rows.append(dict(**tag,**run['summary']))
            for w in run['windows']:
                records.append({**tag,**{k:v for k,v in w.items() if not isinstance(v,list)}})
            for day in range(PHYSICS_DAYS):
                windows = run['windows'][day*12:(day+1)*12]
                for i in range(10):
                    totals = {k:sum(w['by_service'][i][k] for w in windows)
                              for k in ('n','timeout','completed','done_s','inter_s','boundaries','colocated')}
                    services.append(dict(**tag,day=day+1,service=i,**totals))
    prices = {p:{a:_contrast(groups,p,a) for a in PHYSICS_ARMS[len(CONSTANT):]} for p in PRICES}
    gate = prices['48h']['block48']
    measures = dict(positive=gate['net_ms']>1e-8, six_wins=gate['wins']>=6,
                    all_demands_positive=min(gate['seed_net_ms'].values())>1e-8,
                    both_days=gate['persistent_groups']>=6,
                    p99=gate['p99_delta_ms']<=1e-8, timeouts=gate['timeout_delta']<=0)
    report = dict(physics_commit=commits.pop(), prices=PRICES, checks=measures,
                  passed=all(measures.values()), physical_gs=len(records),
                  arrivals=sum(r['n'] for r in rows),
                  unique_inputs=sum(sum(t['count'] for t in traces[:-1]) for _,traces in demands.values()),
                  repeated_windows=sum(g['repeated_windows'] for g in groups),
                  at_switch_live=sum(r['switched_while_active'] for r in rows),
                  comparisons=prices, timing_vs_follow={p:_contrast(groups,p,'timing','follow') for p in PRICES},
                  sha256=hashes)
    output.mkdir(parents=True,exist_ok=False)
    for filename, data in [('periods',records),('runs',rows),('daily_services',services)]:
        with (output/(filename+'.csv')).open('x',newline='',encoding='utf-8') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (output/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    plot_multiday_physics(output,groups)
    print(json.dumps({k:v for k,v in report.items() if k not in ('comparisons','timing_vs_follow','sha256')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--structure', action='store_true', help='Offline structural review of frozen ledgers')
    mode.add_argument('--coupling', action='store_true', help='Audit controlled downstream placement')
    mode.add_argument('--multiday', action='store_true', help='Compare 28 days of paired intensity snapshots')
    mode.add_argument('--continuous', action='store_true', help='Audit eight-day physical simulations')
    args = parser.parse_args()
    if args.multiday:
        if args.input is not None:
            parser.error('city-days generates paired inputs and does not read a prior ledger')
        return multiday_review(args.output)
    if args.input is None:
        parser.error('city-review requires --input')
    if args.continuous:
        return review_multiday_physics(args.input, args.output)
    if args.coupling:
        report = coupling_review(args.input)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'coupling.json').write_text(
            json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if isinstance(v,int)}))
        return
    groups, periods, hashes = [], [], {}
    shift = (args.input / 'd7311_r0').is_dir()
    balance = (args.input / 'd8211_r0').is_dir()
    fair = any(args.input.glob('d*_r15033_*'))
    regional = any(read(p).get('city_profile') == 'regional'
                   for p in args.input.glob('d*_r*/identity.json'))
    if args.structure and not (fair or regional):
        parser.error('--structure needs the paired FAIR or REGIONAL ledgers')
    check(sum((shift,balance,fair,regional)) <= 1, 'multiple protocols in one input folder')
    if regional:
        balance = True
        pairs = [(s,k) for s in REGIONAL_DAYS for k in REGIONAL_KEYS]
        check({p.parent.name for p in args.input.glob('d*_r*/identity.json')} ==
              {f'd{s}_r{k}' for s,k in pairs}, 'incomplete or extra regional groups')
        budget = 56
    elif fair:
        balance = True
        cases = [(s,day,payload) for s,day in ((15031,0),(15032,5)) for payload in ('compact','dense')]
        pairs = [(s,15033) for s,day,payload in cases]
        budget = 56
    elif balance:
        pairs = [(s,k) for s in (8211,8212) for k in (0,8317)]
        budget = 68
        if read(args.input/'d8211_r0/identity.json').get('paired'):
            pairs = [(s,k) for s,k in pairs if (args.input/f'd{s}_r{k}').is_dir()]
            budget = 56
    elif shift:
        pairs, budget = [(7311,0),(7312,8127)], 48
    else:
        pairs, budget = [(s,k) for s in (5101,5102) for k in (0,6201)], 83
    for i, (seed, key) in enumerate(pairs):
        payload = cases[i][2] if fair else None
        folder = args.input / (f'd{seed}_r{key}' + (f'_{payload}' if fair else ''))
        result = group(folder, periods, shift, balance)
        if fair:
            result.update(payload=payload, day=cases[i][1], folder=folder.name)
        if regional:
            result.update(day=REGIONAL_DAYS[seed], folder=folder.name)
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
    if fair or regional:
        result['pair_checks'] = (regional_pairs if regional else fair_pairs)(args.input,groups)
        decisions['interstage_share_hits'] = sum(g['reference_share_met'] for g in groups)
        decisions['dynamic_faster_than_static'] = sum(g['static_split']['gain_ms']>0 for g in groups)
        if args.structure:
            dispatch = {}
            audit = (regional_structure(args.input, result, dispatch) if regional
                     else structure_review(args.input, result))
            args.output.mkdir(parents=True, exist_ok=False)
            if regional:
                evidence = dict(physical_commit=groups[0]['commit'], additional_gs=0,
                                scope='isolated nominal calendar windows, all services', groups=dispatch)
                (args.output/'calendar_dispatch.json').write_text(
                    json.dumps(evidence, indent=2, allow_nan=False)+'\n', encoding='utf-8')
            (args.output/'structure.json').write_text(
                json.dumps(audit, indent=2, allow_nan=False)+'\n', encoding='utf-8')
            print(json.dumps({k:v for k,v in audit.items() if not isinstance(v,dict)}, indent=2))
            return
        diagnostics = fair_diagnostics(args.input, groups)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'periods.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(periods[0]))
        writer.writeheader()
        writer.writerows(periods)
    (args.output/'paired.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if fair or regional:
        (args.output/'diagnostics.json').write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(decisions,indent=2))


def plot_multiday_physics(output, groups):
    """Every settled GS, without clipping or smoothing. One static reference per pair."""
    import numpy as np
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Noto Sans SC',
                              'PingFang SC', 'SimHei') if f in fonts), 'DejaVu Sans')
    static = {'mixed': '混合常驻', 'fixed': '空载选常驻', 'initial': '首案常驻'}
    lines = {
        'baseline': ('主价最佳常驻', '#3e4d61', '--'),
        'calendar': ('定时日内', '#3e4d61', '--'),
        'follow': ('沿用昨日最优', '#c05217', '-'),
        'timing': ('同提案事后择时', '#006ca8', '-'),
        'block48': ('事后两日分块', '#008568', '-.'),
    }
    plots = [
        ('raw_reward.png', 'reward', '原始 Reward', '逐窗回报，越高越好'),
        ('raw_e2e.png', 'penalized_ms', '全请求惩罚 E2E', '逐窗均值，单位 ms，越低越好'),
        ('net_vs_static.png', 'reward_48h', '相对最佳常驻的累计净收益', '累计 Reward 差，正值优于常驻'),
    ]
    ink, muted = '#172d43', '#53677a'
    with rc_context({'font.family': family, 'axes.unicode_minus': False, 'path.simplify': False}):
        for filename, metric, title, unit in plots:
            cumulative = metric == 'reward_48h'
            fig = Figure(figsize=(14, 1.9 + 2.65*ceil(len(groups)/2)), dpi=150)
            FigureCanvasAgg(fig)
            axes = fig.subplots(ceil(len(groups)/2), 2, squeeze=False, sharex=True)
            fig.subplots_adjust(left=.068, right=.973, bottom=.067, top=.865, hspace=.51, wspace=.16)
            fig.text(.068, .95, title, color=ink, size=19, weight='bold')
            caption = ('各组以 48 小时回本价下累计回报最高的常驻方案为对照' if cumulative else
                       '展示主价最佳常驻和三种跨日方案，常驻按 48 小时回本价选定')
            fig.text(.068, .911, f'{unit}   ·   {caption}', color=muted, size=11)
            for ax, group in zip(axes.flat, groups):
                runs, base = group['runs'], group['baseline']
                gs = np.array([w['gs'] for w in runs[base]['windows']])
                ref = np.array([w[metric] for w in runs[base]['windows']])
                if cumulative:
                    ax.axhline(0, color=ink, linewidth=.9)
                for arm in ('calendar' if cumulative else 'baseline', 'follow', 'timing', 'block48'):
                    label, color, style = lines[arm]
                    windows = runs[base if arm == 'baseline' else arm]['windows']
                    values = np.array([w[metric] for w in windows])
                    check(np.array_equal(gs, [w['gs'] for w in windows]), 'plot window alignment')
                    check(np.isfinite(values).all(), 'non-finite plotted value')
                    x, y = (np.r_[0, gs], np.r_[0, np.cumsum(values-ref)]) if cumulative else (gs, values)
                    ax.plot(x, y, color=color, ls=style, lw=1.25, label=label)
                seed, key = group['label'].split('/')
                ax.set_title(f'需求 {seed}   ·   硬件 {key}', loc='left', fontsize=11, color=ink, weight='bold')
                ax.set_title(static[base], loc='right', fontsize=10, color=muted)
                ax.set_xticks([0 if cumulative else 1, *range(12, int(gs[-1])+1, 12)])
                ax.margins(x=.01, y=.08)
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.set_axisbelow(True)
                ax.grid(color='#dce5ec', lw=.7)
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0, pad=5, labelbottom=True, colors=muted, labelsize=9)
            if len(groups) % 2:
                axes.flat[-1].set_visible(False)
            fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='upper right',
                       bbox_to_anchor=(.98, .983), ncol=4, frameon=False, labelcolor=ink,
                       handlelength=2.6, columnspacing=1.35, fontsize=10)
            fig.text(.52, .017, '连续物理窗口（GS）   ·   每窗 2 小时，每 12 窗为一天', ha='center',
                     color=muted, size=11)
            fig.savefig(Path(output)/filename)
            fig.clear()


if __name__ == '__main__':
    main()
