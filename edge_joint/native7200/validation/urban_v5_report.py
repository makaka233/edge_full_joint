"""V5 deterministic holdouts. Read only public ledgers and frozen plans."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from matplotlib.figure import Figure

from .environment_b import dump, table
from .environment_b_pair import require
from .urban_profile import city_profile
from .urban_v3_report import _rows
from .urban_v4_report import _pair, _path, _weighted


SEEDS = (15, 16)
CASES = {20271901: (48, 3), 20271902: (53, 6)}
SNAPSHOTS = ('I0', 'A1', 'A4', 'A8', 'B1', 'B4', 'B8')
CONTRASTS = ('B8-I0', 'A8-I0', 'B8-A8', 'B8-B1', 'B8-B4', 'A8-A1', 'A8-A4',
             'B1-I0', 'B4-I0', 'A1-I0', 'A4-I0', 'B1-A1', 'B4-A4', 'B4-B1', 'A4-A1')


def _identity(row, demand, seen):
    s, p, v = int(row['seed']), row['policy'], row['version']
    label = p+v
    identity = (row['model'], row['mean_sha256'], row['matrix_sha256'])
    require(s in SEEDS and label in SNAPSHOTS and len(p)==1 and row['mode']=='mean'
            and not row['draw'] and not int(row.get('mean_gap_bits') or 0)
            and row['arm']==f's{s}_{p}_v{v}' and int(row['demand'])==demand
            and all(identity) and seen.setdefault((s,label),identity)==identity,
            'Unexpected or changing frozen policy '+row['arm'])
    row.setdefault('mean_gap_bits','0')
    return s, demand, label


def _read(root):
    city = city_profile()
    rows = _rows(root/'summary.csv')
    require(len(rows)==28, 'Expected 28 four-window paths')
    data, identities, requests = {}, {}, set()
    for d,(day,slot) in CASES.items():
        folder = root/str(d)
        plans, check, inp = [json.loads((folder/f'{key}.json').read_bytes())
                             for key in ('plans','verified','input')]
        records, services = inp['records'], _rows(folder/'services.csv')
        group = [r for r in rows if int(r['demand'])==d]
        require(check['status']=='PASS' and check['request_sha256']==inp['abi_sha256']
                and inp['key']==d and inp['day_offset']==day+slot/12
                and [v['tail'] for v in records]==[False]*4+[True]
                and records[-1]['count']==check['tail_requests']
                and len(group)==len(plans)==14 and len(services)==140
                and set(plans)==set(check['arms'])=={r['arm'] for r in group},
                'Missing or unverified V5 tape')
        requests.add(inp['abi_sha256'])
        for row in group:
            key = _identity(row,d,identities)
            name = row['arm']
            require(key not in data and row['request_sha256']==inp['abi_sha256']
                    and int(row['arrived'])==check['target_requests'], 'Mismatched arm '+name)
            data[key] = _path(folder,row,plans[name],check['arms'][name],services,records,city)
    require(len(requests)==2 and set(data)==set(product(SEEDS,CASES,SNAPSHOTS)),
            'Incomplete checkpoint comparison')
    return data


def _comparisons(data):
    for s,d,c in product(SEEDS,CASES,CONTRASTS):
        a,b = c.split('-')
        yield _pair(data[s,d,a],data[s,d,b],c)


def _decision(data, counts):
    """B8 must beat both controls on each tape and improve on B1 per seed."""
    primary = {c:counts[c]==len(SEEDS)*len(CASES) for c in ('B8-I0','B8-A8')}
    progress = {}
    for s in SEEDS:
        values = {}
        for label in ('B1','B8'):
            rows = [data[s,d,label][0] for d in CASES]
            values[label] = dict(mean_path_reward=sum(float(r['reward']) for r in rows)/len(rows),
                                 weighted_penalized_ms=_weighted(rows,'penalized_ms','arrived'),
                                 timeouts=sum(int(r['timeouts']) for r in rows))
        delta = {k:values['B8'][k]-values['B1'][k] for k in values['B1']}
        passed = (delta['mean_path_reward']>0 and delta['weighted_penalized_ms']<0
                  and delta['timeouts']<=0)
        progress[str(s)] = dict(**values,delta=delta,passes=passed)
    sustained = all(row['passes'] for row in progress.values())
    return dict(primary=primary, B8_minus_B1=progress, sustained=sustained,
                accepted=all(primary.values()) and sustained)


def _summarize(data):
    for label in SNAPSHOTS:
        rows = [data[s,d,label][0] for s,d in product(SEEDS,CASES)]
        counts = {k:sum(int(r[k]) for r in rows) for k in ('arrived','completed','timeouts')}
        means = {'mean_path_'+k:sum(float(r[k]) for r in rows)/len(rows)
                 for k in ('reward','holding','switch','total_cost','replicas')}
        p99 = [float(r['p99_completed_ms']) for r in rows if int(r['completed'])]
        yield dict(checkpoint=label, policy=label[0], version=int(label[1:]), **counts,
                   weighted_completed_ms=_weighted(rows,'completed_ms','completed'),
                   weighted_penalized_ms=_weighted(rows,'penalized_ms','arrived'), **means,
                   p99_min_ms=min(p99,default=None), p99_max_ms=max(p99,default=None),
                   worst_end_active=max(int(r['end_active']) for r in rows),
                   worst_tail_active=max(int(r['tail_active']) for r in rows))


def _plot(data, path, *, checkpoints):
    timing = [('completed_ms','Completed E2E (ms)'),('penalized_ms','Penalized E2E (ms)')]
    metrics = ([('reward','8 h reward'),*timing,('timeouts','Timeouts')] if checkpoints
               else [('reward_raw','Raw reward'),*timing])
    title = ('Frozen tests by training checkpoint' if checkpoints else 'Continuous holdout windows')
    fig = Figure(figsize=(14,2.35*len(metrics)+1),layout='constrained')
    axes = fig.subplots(len(metrics),4,sharex=True)
    fig.suptitle('V5   /   '+title+'\n', color='#17304b',weight='bold',size=16)
    styles = {'I':('o-','#586879',8),'A':('s--','#bf5a19',6),'B':('^-','#007c77',4)}
    series = ('A','B') if checkpoints else ('I','A','B')
    ticks = [0,1,4,8] if checkpoints else [2,4,6,8]
    for j,(s,d) in enumerate(product(SEEDS,CASES)):
        axes[0,j].set_title(f'Seed {s}   /   {d}', size=11)
        for i,(metric,label) in enumerate(metrics):
            ax = axes[i,j]
            for p in series:
                style,color,size = styles[p]
                if checkpoints:
                    rows = [data[s,d,p+str(v) if v else 'I0'][0] for v in ticks]
                else:
                    rows = data[s,d,'I0' if p=='I' else p+'8'][3]
                values = [float(r[metric]) if r[metric] not in ('',None) else None for r in rows]
                ax.plot(ticks,values,style,color=color,ms=size,
                        markerfacecolor='white' if p!='B' else color,lw=1.5)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['bottom','left']].set_color('#bdc9d6')
            ax.grid(axis='y',color='#dde5ef')
            ax.set_xticks(ticks)
            ax.margins(x=.1,y=.15)
            if j==0:
                ax.set_ylabel(label)
            if i==len(metrics)-1:
                ax.set_xlabel('D updates' if checkpoints else 'Window end (h)')
    labels = (['A   V4 continuation','B   Structured exploration'] if checkpoints
              else ['I0   Initial','A8   V4 continuation','B8   Structured exploration'])
    fig.legend(axes[0,0].lines,labels,loc='upper center',bbox_to_anchor=(.5,.97),
               ncol=len(series),frameon=False)
    with path.open('xb') as f:
        fig.savefig(f,format='png',dpi=150)


def run(root, out):
    data = _read(root)
    pairs, services = zip(*_comparisons(data))
    out.mkdir(parents=True,exist_ok=False)
    table(out/'summary.csv',list(_summarize(data)))
    table(out/'paired.csv',pairs)
    table(out/'service_deltas.csv',[v for group in services for v in group])
    _plot(data,out/'raw_mean.png',checkpoints=False)
    _plot(data,out/'checkpoints.png',checkpoints=True)
    counts = {c:sum(p['passes'] for p in pairs if p['comparison']==c) for c in CONTRASTS}
    result = dict(passes=counts,decision=_decision(data,counts),
                  paths=len(data),gs=sum(len(row[-1]) for row in data.values()),
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())})
    dump(out/'report.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    print(run(args.root,args.out))
