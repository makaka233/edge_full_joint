"""Audit complete whole-service assignments over the 403 matched hardware draws."""
from simulation.world221 import generate
from comparison.placements221 import witness,expand
from comparison.revision221 import revise
from comparison.routing221 import dispatch
from simulation.build221 import ROOT
import numpy as np
import json

if __name__=='__main__':
    with (ROOT/'dispatch.jsonl').open('x') as log:
        for i in range(403):
            w=generate(2211000+i,20+i%31,8+i//31)
            revise(w,'reference')
            x,_=witness(w)
            candidates=[]
            for name in ('balance','joint','network','pop','fit','spread'):
                matrix=expand(w,x,True,name)
                fractions,cpu,wire=dispatch(w,matrix)
                candidates.append((max(cpu.max(),wire.max()),name,cpu.max(),wire.max(),matrix,fractions))
                if candidates[-1][0]<1-1e-6:break
            r,name,c,h,matrix,fractions=min(candidates,key=lambda z:z[0])
            print(json.dumps(dict(seed=w.seed,method=name,ratio=r,cpu=c,wire=h,
                                  initial=candidates[0][0],deployment=np.packbits(matrix).tobytes().hex(),
                                  shares=fractions.tolist())),file=log,flush=True)
