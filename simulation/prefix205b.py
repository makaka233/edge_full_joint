"""Prefix certificate. Use a fixed prefix only, never project its sample mean."""
from simulation.build205 import ROOT
import sys,json
import numpy as np
from training.physical203 import save,revision

def run(panel,workload,match,cross,label):
    d,src,m,c,out=[ROOT/j for j in (panel,workload,match,cross,label)]
    out.mkdir()
    world=json.loads((src/'supply.json').read_text())['systems']
    prefix=list(world)[:6]
    total=sum(a['Q'] for a in world.values())
    q=sum(world[s]['Q'] for s in prefix)
    names=['guided','portfolio','joint','cutbalance','protect','balance','alternate','cut']
    report=dict(seeds=prefix,total=total,q=q,methods={},sha=revision())
    for k in names:
        a=[json.loads((d/f'{s}_{k}.json').read_text()) for s in prefix
           if (d/f'{s}_{k}.json').exists()]
        if len(a)<len(prefix):continue
        for r in a:
            v=world[str(r['seed'])]
            assert v['Q']==r['all_requests']
            with np.load(src/f"{r['seed']}.npz") as ext:
                assert ext['digest'].tolist()==[r['meta']['hash_hi'],r['meta']['hash_lo']]
        def weighted(fn):return sum(r['all_requests']*fn(r) for r in a)/q
        ms=weighted(lambda r:r['delay_ms'])
        fields={key:weighted(lambda r:r['ms'][key]) for key in a[0]['ms']}
        for key in ['free_ms','stable_ms']:
            fields['bound_'+key]=(ms*q+sum(v[key]*v['Q'] for s,v in world.items() if s not in prefix))/total
        fields.update(ms=ms,share=fields['wire']/ms,stable=sum(int(x['stable']) for x in a),
                      certified=sum(int(x['meta']['numeric_pass']) for x in a))
        report['methods'][k]=fields
    collect_prefix=[json.loads((c/f'{s}.json').read_text()) for s in prefix]
    flat=sum(collect_prefix,[])
    datasets=[json.loads((m/f'{s}_{t}.json').read_text()) for s in prefix for t in [0,7200]]
    den=sum(r['n'] for r in flat)
    vals={k:sum(r['n']*r[k] for r in flat)*1000/den for k in ['rank','portfolio','move']}
    vals['requests']=den
    vals['best']=sum(r['n']*min(u['test'] for u in h['rows']) for r,h in zip(flat,datasets))*1000/den
    modes=[(r['n'],v) for r in flat for v in r['combos'] if 'left' in v]
    vals['joint_cases']=len(modes)
    vals['reversals']=sum(min(v['left'],v['right'])>v['old']>v['both'] for n,v in modes)
    vals['reversal_ms']=1000*sum(n*(v['old']-v['both']) for n,v in modes
                      if min(v['left'],v['right'])>v['old']>v['both'])/sum(n for n,v in modes)
    report['matched']=vals
    print(report['methods']['guided'],vals)
    save(out/'prefix.json',report)

if __name__=='__main__':run(*sys.argv[1:])
