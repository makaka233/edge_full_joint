"""Attribute the net time difference to actual executions, not potential slots."""
from training.physical203 import ROOT, make
import numpy as np
import json,sys


def explain(label,first,second):
    d=ROOT/label
    suffix='_'+first if first in ('easy','whole_service') else ''
    audit=json.loads((d/f'audit{suffix}.json').read_text())
    rows=[]
    for cell in audit['cells']:
        seed=cell['seed']
        f=d/f"{seed}_{cell['arm']}"
        z=np.load(f.with_suffix('.npz'))
        run=json.loads(f.with_suffix('.json').read_text())
        w=make(seed,1,run['profile'])
        lo=w['offset'][:-1]
        fit=np.logical_and.reduce([np.add.reduceat(w[k],lo)[:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
        single=np.logical_and.reduce([w[k][:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
        only=~fit & np.minimum.reduceat(single,lo,axis=0)
        visits=z['visits'][-1]
        weights=visits*w['work']
        cannot=(~fit)[w['biz']]
        selected=only[w['biz']]
        rows.append(dict(seed=seed,arm=cell['arm'],duration=run['seconds'],
             slots=int(fit.size),forbidden_whole=int((~fit).sum()),
             individually_possible=int(only.sum()),visits=visits.sum(),
             use_impossible=visits[cannot].sum(),use_joint=visits[selected].sum(),
             nominal=weights.sum(),nominal_on_ineligible=weights[cannot].sum(),
             served_per_business=np.add.reduceat((visits*cannot).sum(1),lo).tolist(),
             arrival=z['stats'][-1,:,0].tolist(),names=w['names'].tolist()))
    def sumof(k,arm):return sum(r[k] for r in rows if r['arm']==arm)
    t=audit['totals']
    out={}
    for arm in [first,second]:
        a=t[arm]
        out[arm]=dict(prohibited_pct=100*sumof('forbidden_whole',arm)/sumof('slots',arm),
             visits_pct=100*sumof('use_impossible',arm)/sumof('visits',arm),
             visits_only_pct=100*sumof('use_joint',arm)/sumof('visits',arm),
             nominal_work_pct=100*sumof('nominal_on_ineligible',arm)/sumof('nominal',arm),
             delay=a['total'],wire_pct=a['share'],middle_pct=a['middle_share'],remote_pct=a['remote_share'])
    a,b=t[first],t[second]
    out.update(save_cpu=a['cpu']-b['cpu'],save_solo=a['solo']-b['solo'],
               save_share=a['cpu']-b['cpu']-a['solo']+b['solo'],
               extra_entry=b['ingress']-a['ingress'],extra_middle=b['middle']-a['middle'],
               net=a['total']-b['total'],gain_pct=t['gain_pct'])
    assert abs(out['net']-(out['save_cpu']-out['extra_entry']-out['extra_middle']))<1.e-6
    print(json.dumps(out))
    (d/f'exchange{suffix}.json').write_text(json.dumps(dict(result=out,systems=rows),indent=2),encoding='utf8')

if __name__=='__main__':
    explain(*sys.argv[1:])
