"""Describe FIRST decision-window public physical demand state, no policy outcomes."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from tempfile import TemporaryDirectory
from phase26.eval.run import world
from phase29.eval.study import key
from phase32.position_credit import initialize,physical_context

def main(args):
    learner=initialize(20261113);res=[]
    with TemporaryDirectory() as td,physical_context(learner,td,args.out):
        for c in args.cases:
            _,e=world(key(c));a=np.asarray(e.w.node_demand())
            res.append(dict(case=c,scope='opening physical decision state only',
                total_request_rate=float(a.sum()),region_request_rate=a.reshape(4,8,10).sum(axis=(1,2)).tolist(),
                service_request_rate=a.sum(0).tolist()))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'demand_regimes.json').write_text(json.dumps(res,indent=2)+'\n')
    for x in res:print('REGIME',x['case'],'rate',round(x['total_request_rate'],2),'regions',np.round(x['region_request_rate'],2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',type=int,nargs='+',default=[1013,1014,1015]);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
