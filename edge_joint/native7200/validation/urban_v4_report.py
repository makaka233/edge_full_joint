"""Reconcile the V4 public ledgers. All paired changes are left minus right."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from .city_verify import PARTS, _charges, _match
from .environment_b import dump, table
from .environment_b_pair import require
from .urban_profile import city_profile
from .urban_v3_report import LATENCIES, CHARGES, _delta, _rows


SEEDS = (15, 16)
CASES = {20271501: (41, 3, 840000), 20271502: (46, 6, 840001)}
POLICIES = ('I', 'H', 'L')
MODES = ('mean', 'high', 'low')
CONTRASTS = ('L-I', 'L-H', 'H-I')


def _weighted(rows, metric, weight):
    total = sum(int(r[weight]) for r in rows)
    if total:
        return sum(float(r[metric])*int(r[weight]) for r in rows if int(r[weight]))/total


def _reconcile(rows, cert, arm):
    """Aggregate by arrival cohort. Timeouts are charged once at 11.5 seconds."""
    for r in rows:
        n, done, lost = (int(r[k]) for k in ('arrived', 'completed', 'timeouts'))
        require(n == done + lost and min(done, lost) >= 0, 'Missing terminal '+arm)
        penalized = (done*float(r['completed_ms'] or 0) + 11500*lost)/n if n else None
        _match(r, dict(penalized_ms=penalized), arm)
    _match(cert, dict(arrived=sum(int(r['arrived']) for r in rows),
                      completed=sum(int(r['completed']) for r in rows),
                      timeouts=sum(int(r['timeouts']) for r in rows),
                      holding=sum(float(r['holding']) for r in rows),
                      switch=sum(float(r['switch']) for r in rows),
                      completed_ms=_weighted(rows, 'completed_ms', 'completed'),
                      penalized_ms=_weighted(rows, 'penalized_ms', 'arrived')), arm)


def _path(folder, r, bits, cert, services, records, city):
    arm = r['arm']
    hw = city['hardware']
    x = np.unpackbits(np.frombuffer(bytes.fromhex(bits[0]), 'u1')).reshape(28, 32).astype(bool)
    plan = np.repeat(x[None], 4, axis=0)
    holding, _, _ = _charges(plan, hw)
    require(bits == [bits[0]]*4 and sha256(x).hexdigest() == r['matrix_sha256']
            and sha256(plan).hexdigest() == cert['layout_sha256'] and int(r['replicas']) == x.sum(),
            'Wrong deployment '+arm)
    _match(r, {k: v for k, v in cert.items() if k not in
               ('layout_sha256', 'per_period_ms', 'traced', 'cpu')}, arm)
    raw = list(map(json.loads, (folder/(arm+'.jsonl')).read_bytes().splitlines()))
    require(len(raw) == cert['gs'] == 4 and cert['traced'] and cert['changes'] == 0
            and cert['pending_target'] == 0, 'Incomplete trajectory '+arm)
    for j, (p, clock) in enumerate(zip(raw, cert['per_period_ms'], strict=True)):
        ms = sum(clock[k] for k in PARTS)
        _match(p, dict(arm=arm, gs=j+1, arrived=records[j]['count'], replicas=int(x.sum()),
                       holding=float(holding[j]), switch=0, changed_bits=0, penalized_ms=ms,
                       reward_raw=-.01*ms-holding[j]), arm)
        require(clock['gs'] == j+1 and 0 <= p['work_error'] <= 1e-6
                and 0 <= p['capacity_error'] <= 1e-8, 'Invalid clock or conservation '+arm)
    _match(cert, dict(end_active=raw[-1]['active'], reward=sum(p['reward_raw'] for p in raw),
                      total_cost=float(holding.sum()),
                      dispatches=sum(p['stage_dispatches'] for p in raw)), arm)
    _reconcile(raw, cert, arm)
    by_id = {int(z['service_id']):z for z in services if z['arm'] == arm}
    require(set(by_id) == set(range(10)), 'Incomplete service ledger '+arm)
    for i, z in by_id.items():
        _match(z, dict(demand=r['demand'], service=city['urban']['services'][i][0],
                       replicas=int(x[hw['services'][i]].sum())), arm)
    _reconcile(by_id.values(), cert, arm)
    return r, x, by_id, raw


def _read(root):
    city = city_profile()
    rows = _rows(root/'summary.csv')
    require(len(rows) == 36, 'Expected all 36 frozen paths')
    data, fingerprints, policies = {}, set(), {}
    for d, (day, slot, draw) in CASES.items():
        folder = root/str(d)
        plans, verified, inp = [json.loads((folder/f'{key}.json').read_bytes())
                                for key in ('plans', 'verified', 'input')]
        records = inp['records']
        services = _rows(folder/'services.csv')
        group = [r for r in rows if int(r['demand']) == d]
        require(inp['key'] == d and inp['day_offset'] == day+slot/12 and len(records) == 5
                and [r['tail'] for r in records] == [False]*4+[True]
                and records[-1]['count'] == verified['tail_requests']
                and verified['status'] == 'PASS' and verified['request_sha256'] == inp['abi_sha256']
                and len(group) == len(plans) == 18 and len(services) == 180
                and set(plans) == set(verified['arms']) == {r['arm'] for r in group},
                'Missing or unverified tape')
        fingerprints.add(inp['abi_sha256'])
        for r in group:
            s, p, m, name = int(r['seed']), r['policy'], r['mode'], r['arm']
            key = s, d, p, m
            identity = (r['model'], r['mean_sha256'])
            require(s in SEEDS and p in POLICIES and m in MODES and key not in data
                    and name == f's{s}_{p}_{m}' and r['draw'] == ('' if m == 'mean' else str(draw))
                    and r['request_sha256'] == inp['abi_sha256'] and int(r['arrived']) == verified['target_requests']
                    and policies.setdefault((s,p), identity) == identity, 'Unpaired arm '+name)
            data[key] = _path(folder,r,plans[name],verified['arms'][name],services,records,city)
    require(len(fingerprints) == 2, 'Repeated request tape')
    for (s,d,p,m), (r,x,_,_) in data.items():
        mean = data[s,d,p,'mean'][1]
        require(int(r['mean_gap_bits'] or 0) == (x != mean).sum()
                and np.array_equal(mean, data[s,min(CASES),p,'mean'][1]), 'Mean drift')
    return data


def _pair(left, right, comparison):
    a, x, sa, _ = left
    b, y, sb, _ = right
    require(all(a[k] == b[k] for k in ('seed','demand','draw','request_sha256','arrived')), 'Unpaired rows')
    common = dict(seed=int(a['seed']), demand=int(a['demand']), comparison=comparison,
                  mode=a['mode'] if a['mode']==b['mode'] else 'low-high',
                  policy=a['policy'] if a['policy']==b['policy'] else '',
                  left=a['arm'], right=b['arm'], draw=a['draw'])
    count = int(a['arrived'])
    services = []
    for i, u in sa.items():
        v = sb[i]
        require(u['arrived']==v['arrived'] and u['service']==v['service'], 'Service pairing')
        delta = _delta(u,v,LATENCIES+CHARGES)
        services.append(dict(**common, service_id=i, service=u['service'], arrived=u['arrived'],
                             **delta, timeouts=int(u['timeouts'])-int(v['timeouts']),
                             replicas=int(u['replicas'])-int(v['replicas']),
                             weighted_ms=(delta['penalized_ms'] or 0)*int(u['arrived'])/count))
    delta = _delta(a,b,LATENCIES+CHARGES+('reward','total_cost'))
    for field in ('replicas','mean_gap_bits','timeouts','end_active','tail_active'):
        delta[field] = int(a[field] or 0)-int(b[field] or 0)
    _match(delta, dict(penalized_ms=sum(z['weighted_ms'] for z in services),
                       timeouts=sum(z['timeouts'] for z in services)), comparison)
    add, remove = (x & ~y).sum(1), (y & ~x).sum(1)
    pair = dict(**common, arrived=count, changed_bits=int((x!=y).sum()),
                same_stage_moves=int(np.minimum(add,remove).sum()), count_changes=int(abs(add-remove).sum()),
                jaccard_distance=float((x!=y).sum()/(x|y).sum()), **delta,
                passes=delta['reward']>0 and delta['penalized_ms']<0 and delta['timeouts']<=0)
    return pair, services


def _comparisons(data):
    for s,d in product(SEEDS, CASES):
        for m,c in product(MODES, CONTRASTS):
            p,q = c.split('-')
            yield _pair(data[s,d,p,m], data[s,d,q,m], c)
        for p in POLICIES:
            yield _pair(data[s,d,p,'low'], data[s,d,p,'high'], 'low-high')


def _summarize(data):
    for m,p in product(MODES, POLICIES):
        paths = [data[s,d,p,m][0] for s,d in product(SEEDS, CASES)]
        counts = {k:sum(int(r[k]) for r in paths) for k in ('arrived','completed','timeouts')}
        means = {'mean_path_'+k:sum(float(r[k] or 0) for r in paths)/len(paths)
                 for k in ('reward','holding','switch','total_cost','replicas','mean_gap_bits')}
        p99 = [float(r['p99_completed_ms']) for r in paths if int(r['completed'])]
        yield dict(mode=m, policy=p, **counts, weighted_completed_ms=_weighted(paths,'completed_ms','completed'),
                   weighted_penalized_ms=_weighted(paths,'penalized_ms','arrived'), **means,
                   p99_min_ms=min(p99,default=None), p99_max_ms=max(p99,default=None),
                   worst_boundary_active=max(int(r['end_active']) for r in paths),
                   worst_tail_active=max(int(r['tail_active']) for r in paths))


def _plot(data, mode, path):
    fig = Figure(figsize=(14,8), layout='constrained')
    axes = fig.subplots(3,4,sharex=True)
    title = {'mean':'Deterministic inference', 'low':'Low-noise sample', 'high':'High-noise sample'}
    fig.suptitle('V4   /   '+title[mode]+'   /   Frozen placements\n', color='#17304b', weight='bold', size=16)
    for j,(s,d) in enumerate(product(SEEDS, CASES)):
        axes[0,j].set_title(f'Seed {s}   /   {d}', size=11)
        for i,(metric,label) in enumerate([('reward_raw','Raw reward'),('completed_ms','Completed E2E (ms)'),
                                           ('penalized_ms','Penalized E2E (ms)')]):
            ax = axes[i,j]
            for p,style,color,size in [('I','o-','#586879',9),('H','s--','#c14c1c',6),('L','^-','#007c77',4)]:
                raw = data[s,d,p,mode][3]
                ax.plot([2,4,6,8], [v[metric] for v in raw], style, color=color, ms=size,
                        markerfacecolor='white' if p!='L' else color, lw=1.5)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['bottom','left']].set_color('#bdc9d6')
            ax.grid(axis='y', color='#dde5ef')
            ax.set_xticks([2,4,6,8])
            ax.margins(x=.1,y=.15)
            if j==0:
                ax.set_ylabel(label)
            if i==2:
                ax.set_xlabel('Window end (h)')
    fig.legend(axes[0,0].lines, ['I   Initial','H   High-noise training','L   Low-noise training'],
               loc='upper center',bbox_to_anchor=(.5,.97),ncol=3,frameon=False)
    with path.open('xb') as f:
        fig.savefig(f,format='png',dpi=150)


def run(root, out):
    data = _read(root)
    pairs, services = zip(*_comparisons(data))
    out.mkdir(parents=True, exist_ok=False)
    table(out/'summary.csv', list(_summarize(data)))
    table(out/'paired.csv', pairs)
    table(out/'service_deltas.csv', [z for group in services for z in group])
    for mode in MODES:
        _plot(data, mode, out/f'raw_{mode}.png')
    counts = {m:{c:sum(r['passes'] for r in pairs if r['mode']==m and r['comparison']==c)
                 for c in CONTRASTS} for m in MODES}
    counts['low-high'] = {p:sum(r['passes'] for r in pairs if r['policy']==p) for p in POLICIES}
    result = dict(passes=counts, paths=len(data), gs=sum(len(path[-1]) for path in data.values()),
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())})
    dump(out/'report.json', result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    print(run(args.root,args.out))
