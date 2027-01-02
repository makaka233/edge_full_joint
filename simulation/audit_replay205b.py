"""Reproduce diagnostics for independent horizons and nested candidate sets."""
import json,sys
import numpy as np
from simulation.build205 import ROOT

def run(label):
    d=ROOT/label
    seeds=json.loads((d/'run.json').read_text()).get('seeds',list(range(205101,205109)))
    z=[json.loads((d/f'{s}_{t}.json').read_text())
       for s in seeds for t in [0,7200]]
    counts=[u['rows'][0]['requests'] for u in z]
    assert all(len(set(r['requests'] for r in u['rows']))==1 for u in z)
    out=dict(origins=len(z),unique=sum(u['unique'] for u in z),requests=sum(counts))
    for name in ['exchange','move']:
        pairs=[(r,next(x for x in u['rows'] if x['uid']==r['ref']))
               for u in z for r in u['rows'] if r['tag']==name]
        a=[r for r,s in pairs]
        ties=[r for r in a if r['cold']==r['inc']]
        out[name]=dict(n=len(a),improved=sum(r['cold']<r['inc'] for r in a),
            tied=len(ties),noop=sum(not r['change'] for r in a),
            tie_distinct=sum(bool(r['change']) for r in ties),
            tie_same_cold_totals=sum(r['equal_visits'] and r['equal_traffic'] for r in ties),
            tie_same_held_totals=sum(not (r['t'] or r['v']) for r in ties),
            tie_changed_time=sum(r['test']!=s['test'] for r,s in pairs if r in ties),
            changed_counts=sum(bool(r['changed_counts']) for r in a),
            median_bits=np.median([r['change'] for r in a]),
            median_visit_l1=np.median([r['v'] for r in a]),
            median_traffic_l1=np.median([r['t'] for r in a]),
            held_win=sum(r['test']<s['test'] for r,s in pairs),
            selected=sum(min([r for r in u['rows'] if r['kind']==name],key=lambda r:r['cold'])['tag']==name for u in z))
    banks={}
    for name in ['portfolio','exchange','move','portfolio+exchange','portfolio+exchange+move']:
        sub=[[r for r in u['rows'] if r['kind'] in name.split('+')] for u in z]
        y={}
        for key in ['cold','warm','longer','test']:
            choices=[min(v,key=lambda r:r[key]) for v in sub]
            vals=np.array([r['test']*1000 for r in choices])
            regret=vals-np.array([min(r['test'] for r in v)*1000 for v in sub])
            y[key]=dict(ms=np.average(vals,weights=counts),regret_ms=np.average(regret,weights=counts),
                     above_1ms=int((regret>1).sum()),ids=[r['uid'] for r in choices],per_origin_ms=vals.tolist())
        banks[name]=y
        print(name,*(round(y[k]['ms'],4) for k in y))
    print(out)
    out['banks']=banks
    (d/'audit.json').write_text(json.dumps(out,indent=1,allow_nan=False))

if __name__=='__main__':run(sys.argv[1])
