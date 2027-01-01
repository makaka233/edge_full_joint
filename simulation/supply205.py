"""Post-hoc counterexample. Does a causal whole-service placement recover?"""
import json,sys
import numpy as np
from simulation.build205 import ROOT
from simulation.physical205 import summary

def audit(panel,extra):
    d=ROOT/panel
    f=ROOT/extra
    j=json.loads((f/'run.json').read_text())
    r=json.loads((d/'run.json').read_text())
    assert j['dll']==r['dll'] and j['config']['seeds']==r['config']['seeds']
    rows=[]
    for seed in j['config']['seeds']:
        with np.load(d/f'{seed}_world.npz') as data:w=dict(data)
        with np.load(f/f'{seed}_world.npz') as data:
            for key,val in w.items():np.testing.assert_array_equal(data[key],val)
        with np.load(d/f'{seed}_whole.npz') as data:base=dict(data)
        with np.load(f/f'{seed}_protect.npz') as data:alt=dict(data)
        for key in ['seen']:np.testing.assert_array_equal(base[key],alt[key])
        np.testing.assert_array_equal(base['meta'][:,6:8],alt['meta'][:,6:8])
        np.testing.assert_array_equal(base['stats'][:,:,[0,3,22,23]],alt['stats'][:,:,[0,3,22,23]])
        metrics=summary({k:a[-1] for k,a in alt.items()},14400,w)
        assert metrics['meta']['numeric_pass'] and metrics['ms']['middle']==0
        lo=w['offset'][:-1]
        np.testing.assert_array_equal(np.repeat(alt['target'][:,lo],np.diff(w['offset']),axis=1),alt['target'])
        row=dict(seed=seed,delay=metrics['delay_ms'],requests=metrics['all_requests'],
                 stable=metrics['stable'],boundary=metrics['meta']['boundary'])
        if seed==205107:
            ids=np.argsort(-base['stats'][-1,:,2])[:2]
            work=np.add.reduceat(w['work'],lo)[ids]
            ram=np.add.reduceat(w['r'],lo)[ids]
            ssd=np.add.reduceat(w['s'],lo)[ids]
            possible=(ram[:,None]<=w['ram'])&(ssd[:,None]<=w['ssd'])
            row.update(ids=ids.tolist(),times=base['stats'][-1,ids,2].tolist(),
                       share=base['stats'][-1,ids,2].sum()/base['stats'][-1,:,2].sum())
            for name,x in [('union_relaxed',possible),('base',base['target'][0,lo[ids]]),
                           ('protected',alt['target'][0,lo[ids]])]:
                # Nonnegative price witnesses of infeasibility for mean flows.
                # Compare p.lambda to aggregate host capacity max_i p_i/t_ij.
                ratio=work[0]/work[1]
                p=np.vstack(([1.,0.],[0.,1.],np.column_stack([ratio,np.ones_like(ratio)])))
                loads=[]
                for z in range(4):
                    rate=(w['demand'][z]*w['scale'][z]).sum(0)[ids]
                    cap=np.max(p[:,:,None]*x/work,axis=1)@w['cpu'][3*z:3*z+3].mean(0)
                    loads.append((p@rate/cap).max())
                row[name]=dict(nodes=int(x.any(0).sum()),pressure=loads)
        rows.append(row)
    mean=np.average([v['delay'] for v in rows],weights=[v['requests'] for v in rows])
    print('whole protected',mean,'stable',sum(v['stable'] for v in rows),rows[6])
    (f/'audit.json').write_text(json.dumps(dict(mean=mean,rows=rows),indent=1,allow_nan=False))

if __name__=='__main__':audit(*sys.argv[1:])
