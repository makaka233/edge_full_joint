"""Offline V3 holdouts. All differences are first named policy minus second."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from .environment_b import dump, table
from .environment_b_pair import require


SEEDS = (15, 16)
DEMANDS = {20271401: 820000, 20271402: 820001}
MODES = ('mean', 'sample')
COMPARISONS = ('A-I', 'B-I', 'B-A')
LATENCIES = ('completed_ms', 'penalized_ms', 'p99_completed_ms')
CHARGES = ('holding', 'switch')


def _rows(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def _number(value):
    return None if value in ('', None) else float(value)


def _delta(a, b, fields):
    return {k: None if not all(v[k] not in (None, '') for v in (a, b))
            else float(a[k])-float(b[k]) for k in fields}


def _read(root):
    rows = _rows(root/'summary.csv')
    require(len(rows) == 24, 'Expected all 24 V3 paths')
    evidence, means, fingerprints = {}, {}, set()
    for d, noise in DEMANDS.items():
        folder = root/str(d)
        plans = json.loads((folder/'plans.json').read_bytes())
        check = json.loads((folder/'verified.json').read_bytes())
        by_service = _rows(folder/'services.csv')
        records = [r for r in rows if int(r['demand']) == d]
        require(check['status'] == 'PASS' and len(records) == 12 and len(by_service) == 120
                and len(plans) == 12 and set(plans) == set(check['arms']) == {r['arm'] for r in records},
                'Missing or unverified group')
        fingerprints.add(check['request_sha256'])
        for r in records:
            seed, policy, mode, arm = int(r['seed']), r['policy'], r['mode'], r['arm']
            key = seed, d, mode, policy
            require(key not in evidence and key in product(SEEDS, DEMANDS, MODES, ('I', 'A', 'B'))
                    and r['request_sha256'] == check['request_sha256'] and int(r['gs']) == 4,
                    'Unexpected or duplicate arm')
            cert = check['arms'][arm]
            for field in ('reward', 'arrived', 'completed', 'timeouts', 'end_active', 'tail_active',
                          'total_cost', *LATENCIES, *CHARGES):
                v, ref = _number(r[field]), cert[field]
                require((v is None and ref is None) or
                        (v is not None and ref is not None and abs(v-ref) <= 1.e-7),
                        'Invalid summary for '+arm+' '+field)
            bits = plans[arm][0]
            if mode == 'mean':
                require(not r['draw'] and means.setdefault((seed,policy), bits) == bits,
                        'Mean placement depends on the demand')
            else:
                require(int(r['draw']) == noise, 'Wrong paired sample key')
            x = np.unpackbits(np.frombuffer(bytes.fromhex(bits), dtype='u1')).reshape(28, 32).astype(bool)
            require(plans[arm] == [bits]*4 and x.sum() == int(r['replicas'])
                    and sha256(np.repeat(x[None], 4, axis=0)).hexdigest() == cert['layout_sha256'],
                    'Wrong or changed deployment')
            raw = list(map(json.loads, (folder/(arm+'.jsonl')).read_bytes().splitlines()))
            require([(p['gs'], p['arm']) for p in raw] == [(i,arm) for i in range(1,5)] and
                    all(abs(p['reward_raw']+.01*p['penalized_ms']+p['holding']+p['switch']) <= 1.e-7
                        and p['switch'] == p['changed_bits'] == 0 and p['replicas'] == x.sum() for p in raw)
                    and abs(sum(p['reward_raw'] for p in raw)-cert['reward']) <= 1.e-7
                    and sum(p['arrived'] for p in raw) == cert['arrived'] == check['target_requests']
                    and abs(sum(p['arrived']*p['penalized_ms'] for p in raw)/cert['arrived']
                            -cert['penalized_ms']) <= 1.e-7, 'Wrong period ledger')
            services = {int(z['service_id']):z for z in by_service if z['arm']==arm}
            require(set(services)==set(range(10))
                    and all(int(z['demand'])==d for z in services.values())
                    and all(sum(int(z[k]) for z in services.values())==int(r[k])
                            for k in ('arrived','timeouts','replicas'))
                    and abs(sum(int(z['arrived'])*float(z['penalized_ms'] or 0) for z in services.values())
                            /cert['arrived']-cert['penalized_ms'])<=1.e-7, 'Wrong service ledger')
            r['max_boundary_active'] = max(p['active'] for p in raw)
            evidence[key] = r, x, services, raw
    require(len(fingerprints)==2, 'Expected two independent tapes')
    for (s,d,mode,p), (r,x,_,_) in evidence.items():
        require(int(r['mean_gap_bits'] or 0) == (x!=evidence[s,d,'mean',p][1]).sum(),
                'Incorrect distance from mean')
    return evidence


def _compare(data):
    pairs, services, stages = [], [], []
    for seed,demand,mode,contrast in product(SEEDS,DEMANDS,MODES,COMPARISONS):
        p,q = contrast.split('-')
        a,x,sa,_ = data[seed,demand,mode,p]
        b,y,sb,_ = data[seed,demand,mode,q]
        common = dict(seed=seed,demand=demand,mode=mode,comparison=contrast,draw=a['draw'])
        count = int(a['arrived'])
        worse = 0
        for i in range(10):
            u,v = sa[i],sb[i]
            require(u['arrived']==v['arrived'] and u['service']==v['service'], 'Service pairing')
            delta = _delta(u,v,LATENCIES+CHARGES)
            lag = delta['penalized_ms']
            degraded = lag is not None and lag > 0
            worse += int(degraded)
            services.append(dict(**common, service_id=i, service=u['service'], arrived=u['arrived'],
                                 **delta, timeouts=int(u['timeouts'])-int(v['timeouts']),
                                 replicas=int(u['replicas'])-int(v['replicas']), degraded=degraded,
                                 weighted_ms=None if lag is None else lag*int(u['arrived'])/count))
        add, rem = x & ~y, y & ~x
        plus, minus = add.sum(1), rem.sum(1)
        moves, sizes = np.minimum(plus,minus), np.abs(plus-minus)
        for i in range(28):
            stages.append(dict(**common,stage=i,replicas=int(plus[i]-minus[i]),moves=int(moves[i]),
                               added_hosts=','.join(map(str,np.flatnonzero(add[i]))),
                               removed_hosts=','.join(map(str,np.flatnonzero(rem[i])))))
        delta = _delta(a,b,LATENCIES+CHARGES+('reward','total_cost'))
        for field in ('replicas','mean_gap_bits','timeouts','end_active','tail_active','max_boundary_active'):
            delta[field] = int(a[field] or 0)-int(b[field] or 0)
        pairs.append(dict(**common,arrived=count,changed_bits=int((x!=y).sum()),
                          same_stage_moves=int(moves.sum()),count_changes=int(sizes.sum()),
                          changed_stages=int((x!=y).any(1).sum()),count_changed_stages=int((sizes>0).sum()),
                          added=int(plus.sum()),removed=int(minus.sum()),**delta,
                          degraded_services=worse,passes=delta['reward']>0 and delta['penalized_ms']<0
                          and delta['timeouts']<=0))
    return pairs,services,stages


def _plot(data,path):
    fig = Figure(figsize=(14,10),layout='constrained')
    axes = fig.subplots(4,4,sharex=True)
    fig.suptitle('V3 frozen deployments   /   Four continuous windows per path\n',
                 color='#17304b',fontsize=16,weight='bold')
    for j,(seed,d) in enumerate(product(SEEDS,DEMANDS)):
        axes[0,j].set_title(f'Seed {seed}    /    {d}',fontsize=11)
        for i,(mode,metric) in enumerate(product(MODES,('reward_raw','penalized_ms'))):
            ax = axes[i,j]
            for p,style,color,size in [('I','o-','#555b68',9),('A','s--','#ca5a1e',6),('B','^-','#007c77',4)]:
                raw = data[seed,d,mode,p][3]
                ax.plot([2,4,6,8],[v[metric] for v in raw],style,color=color,label=p,
                        markerfacecolor='white' if p!='B' else color,ms=size,lw=1.6)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['left','bottom']].set_color('#bdc9d6')
            ax.grid(axis='y',color='#dde5ef',lw=.8)
            ax.tick_params(length=0,pad=6)
            ax.set_xticks([2,4,6,8])
            ax.margins(x=.10,y=.13)
            if j==0:
                metric_name = 'Raw reward' if i%2==0 else 'Penalized E2E (ms)'
                ax.set_ylabel(mode.title()+'\n'+metric_name)
            if i==3:
                ax.set_xlabel('Window end (h)')
    fig.legend(axes[0,0].lines,['I   Initial','A   Original update','B   Row-separated update'],
               loc='upper center',bbox_to_anchor=(.5,.975),ncol=3,frameon=False)
    with path.open('xb') as f:
        fig.savefig(f,format='png',dpi=150)


def run(root: Path,out: Path):
    data = _read(root)
    pairs,services,stages = _compare(data)
    out.mkdir(parents=True,exist_ok=False)
    table(out/'paired.csv',pairs)
    table(out/'service_deltas.csv',services)
    table(out/'stage_changes.csv',stages)
    _plot(data,out/'raw_reward_e2e.png')
    result = {mode:{comparison:sum(int(r['passes']) for r in pairs if r['mode']==mode
                                    and r['comparison']==comparison) for comparison in COMPARISONS}
              for mode in MODES}
    result.update(paths=len(data),gs=sum(len(row[-1]) for row in data.values()),
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())})
    dump(out/'report.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    print(run(args.root,args.out))
