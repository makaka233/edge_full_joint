"""One self-contained REBUILD199 eligibility check on drained and live panels.

No combination of subsets, policies or engine versions into a reported mean.
Only complete all-system columns have measured aggregate values.
"""
import argparse
import json
import hashlib
import numpy as np
from simulation import wired199
from simulation.compare199 import MAIN, ARMS, ROOT, audit
from simulation.products199 import make, interfaces
from training.physical199 import save


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def inspect(folder, arms, profile, claims, lib, sha, sources, worlds):
    cuts=read(ROOT/claims)
    dll=hashlib.sha256((ROOT/lib).read_bytes()).hexdigest()
    report={}
    for arm in arms:
        records={}
        complete=[]
        all_floor=0.
        for seed in MAIN:
            case=cuts['systems'][str(seed)]
            n=case['n']
            cert=case['policies'].get(arm)
            stem=f'{seed}_{arm}'
            path=ROOT/folder/stem
            if folder=='exit' and not path.with_suffix('.json').exists():
                parallel=ROOT/'exit_parallel'/stem
                if parallel.with_suffix('.progress').exists():
                    path=parallel
            with np.load(ROOT/'port'/f'{seed}_speed.npz') as ref:
                floor=ref['stats'][:6,:,23].sum(1)
                assert ref['seen'][5].sum()==n
            lower=max(floor[-1],cert['floor_ms']*n/1000 if cert else 0.)
            rec=dict(n=n,status='pending')
            fail=path.with_suffix('.failure')
            if path.with_suffix('.json').exists():
                assert not fail.exists()
                w=worlds[profile][seed]
                row=audit(path,w,seed,arm,sources[profile][seed])
                assert row['profile']==profile and row['seconds']==86400 and row['count']==n
                assert row['dll']==dll and row['sha'].startswith(sha) and not row['cold']
                rec['sha']=row['sha']
                rec['dll']=row['dll']
                if cert:
                    with np.load(path.with_suffix('.npz')) as z:
                        assert cert['x_sha256']==hashlib.sha256(z['x'][0].tobytes()).hexdigest()
                full=wired199.one(path.parent,seed,arm,w,folder)
                assert full['cost']+1.e-3>=lower
                complete.append(full)
                lower=full['cost']
                rec.update(status='drained',metrics=wired199.pool([full]),wall_s=row['wall_s'],
                           max_gap=row['gap'],boundary=row['boundary'],max_drain_s=row['drain_s'])
            elif path.with_suffix('.progress').exists():
                q=read(path.with_suffix('.progress'))
                assert q['profile']==profile and q['seconds']==86400
                assert q['dll']==dll and q['sha'].startswith(sha)
                till=q['progress']
                unseen=max(0.,floor[-1]-floor[(till-1)//14400])
                lower=max(lower,q['area_ms']*q['arrivals']/1000+unseen)
                rec.update(status='incomplete',t=till,at_boundary=int(q['open']),wall_s=q['wall_s'])
            if fail.exists():
                rec.update(status='failure',error=read(fail)['error'])
            rec['floor_ms']=lower*1000/n
            all_floor+=lower
            records[seed]=rec
        report[arm]=dict(cells=records,drained=len(complete),
                         min_mean_ms=1000*all_floor/cuts['n'],denominator=cuts['n'])
        if len(complete)==len(MAIN):
            report[arm]['measured']=wired199.pool(complete)
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--reproduction-at-head',action='store_true',
        help='Require all outputs from exactly the current HEAD, for clean reruns only.')
    fresh=ap.parse_args().reproduction_at_head
    if fresh:
        from training.physical199 import revision
        expected=revision()
    worlds={p:{s:f(s,1) for s in MAIN} for p,f in [('delivery',make),('interfaces',interfaces)]}
    src={p:{s:{} for s in MAIN} for p in worlds}
    for s in MAIN:
        for key,arr in worlds['delivery'][s].items():
            if key not in ('r','s','ref_r','ref_s'):
                np.testing.assert_array_equal(arr,worlds['interfaces'][s][key])
    rows={}
    for folder,arms,profile,claims,dll,ver in (
        ('delivery',ARMS,'delivery','cuts.json','physical199.dll','efaed37b'),
        ('exit',ARMS,'delivery','cuts.json','exit199.dll','35af04da'),
        ('challenge',('balance','plus'),'delivery','cuts.json','exit199.dll','97e54c0d'),
        ('interfaces',('balance','plus'),'interfaces','cuts_interfaces.json','exit199.dll','8362cd01'),
        ('interfaces_joint',('joint','dynamic'),'interfaces','cuts_interfaces.json','exit199.dll','b8ead75b')):
        if not (ROOT/claims).exists():continue
        rows[folder]=inspect(folder,arms,profile,claims,dll,expected if fresh else ver,src,worlds)
        for a,item in rows[folder].items():
            m=item.get('measured')
            print(folder,a,item['drained'],round(item['min_mean_ms'],3),
                  (round(100*m['share'],3),round(m['stage'],3),m['all_checks']) if m else 'bound only')
    paired={}
    for k in ('interfaces','challenge'):
        if k not in rows or any('measured' not in a for a in rows[k].values()):continue
        a,b=(rows[k][c]['measured'] for c in ('balance','plus'))
        paired[k]=dict(saved={u:a[u]-b[u] for u in ('ms','stage','result','ingress','wired','compute')},
                       relative_gain=1-b['ms']/a['ms'],
                       paired_wins=sum(rows[k]['balance']['cells'][s]['metrics']['ms']>
                                       rows[k]['plus']['cells'][s]['metrics']['ms'] for s in MAIN))
    if 'interfaces' in paired:
        simple=rows['interfaces']
        # Give the more competitive of the two fixed controls the advantage.
        benchmark=min(simple,key=lambda a:simple[a]['measured']['ms'])
        base=simple[benchmark]['measured']
        for arm,info in rows['interfaces_joint'].items():
            metric=dict(benchmark=benchmark,benchmark_ms=base['ms'],
                        gain_ceiling=1-info['min_mean_ms']/base['ms'])
            if 'measured' in info:
                m=info['measured']
                gains=[(simple[benchmark]['cells'][s]['metrics']['ms']-row['metrics']['ms'],row['n'])
                       for s,row in info['cells'].items()]
                metric.update(paired_wins=sum(d>0 for d,n in gains),
                    large_gain_and_both=bool(m['all_checks'] and base['unstable']==0 and
                                             base['numerical_pass'] and m['ms']<=.8*base['ms']),
                    saved={u:base[u]-m[u] for u in ('ms','stage','result','ingress','wired','compute','installed_wait')},
                    leave_one_range_ms=[min((sum(d*n for d,n in gains)-v*k)/(m['n']-k) for v,k in gains),
                                        max((sum(d*n for d,n in gains)-v*k)/(m['n']-k) for v,k in gains)])
            paired[arm]=metric
    save(ROOT/'amendment.json',dict(panels=rows,paired=paired,notes=[
        'All systems, no imputation. The minimum mean is a bound whenever fewer than eight drained.',
        'Cell lower bound is the larger of fixed-matrix CPU proof (when applicable) and accrued time plus floor of unseen full intervals.',
        'The bound allows any causal or noncausal scheduling. Observed prefix costs hold fixed only the prefix already executed.',
        'Day one is developmental; training is not run.']))
    print('paired',paired)

if __name__=='__main__':main()
