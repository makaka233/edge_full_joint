"""Offline mean-load feasibility of a given placement, not a deployment/scheduling oracle."""
import sys
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog
from simulation.build221 import ROOT
from simulation.world221 import generate
from simulation.env221 import check
from comparison.revision221 import revise


def feasibility(w,x,whole):
    check(w,x,whole)
    n=w.n;E=len(w.edges)
    rr=[];cc=[];vv=[];rhs=[];off=n+E
    count=0
    def add(row,v):
        if v:
            rr.append(row);cc.append(count);vv.append(v)
    def route(a,j,size):
        for e in w.paths[n*a+j]:add(n+e,size)
    def alloc(b):
        rhs.append(b);return off+len(rhs)-1
    for s in range(w.s):
        b,end=w.off[s:s+2]
        data=.008*w.base[s]*.000768
        prev={}
        for i in range(b,b+1 if whole else end):
            nextlayer={}
            for j in np.flatnonzero(x[i]):
                dest=alloc(0) if i+1<end and not whole else None
                nextlayer[j]=dest
                if i==b:
                    if j==np.flatnonzero(x[i])[0]:
                        prev={w.n+a:alloc(w.ap_share[a,s]*w.m*w.rate)
                              for a in np.flatnonzero(w.ap_share[:,s])}
                for a,row in prev.items():
                    add(row,1)
                    if dest is not None:add(dest,-1)
                    add(j,w.work[s]*(1 if whole else w.spec[i,0]))
                    route(a,j,data if i==b else data*w.spec[i-1,1]/12)
                    count+=1
            prev=nextlayer
    for i,c in enumerate(np.r_[w.rated*.9,w.edges[:,2]*.846]):add(i,-c)
    mat=coo_matrix((vv,(rr,cc)),shape=(off+len(rhs),count+1)).tocsr()
    res=linprog(np.r_[np.zeros(count),1.],A_eq=mat[off:],b_eq=rhs,A_ub=mat[:off],
                b_ub=np.zeros(off),method='highs')
    if not res.success:raise ArithmeticError(res.message)
    return float(res.fun)


def run(tag):
    p=json.loads((ROOT/f'{tag}_protocol.json').read_text())
    out=[]
    for seed in range(p['seed'],p['seed']+p['count']):
        w=generate(seed)
        if p['variant']!='base':revise(w,p['variant'])
        seen={}
        row={'seed':seed,'raw':float(w.m*w.rate*(w.pop@w.work)/(.9*w.rated.sum()))}
        for name in p['methods'].split(','):
            r=json.loads((ROOT/f"{tag}_{seed}_{name.replace(':','-')}.json").read_text())
            key=(r['deployment'],name.startswith('O'))
            if key not in seen:
                x=np.unpackbits(np.frombuffer(bytes.fromhex(key[0]),dtype=np.uint8))[:w.k*w.n].reshape(w.k,w.n)
                seen[key]=feasibility(w,x,key[1])
            row[name]=seen[key]
        out.append(row)
    (ROOT/f'{tag}_fluid.json').write_text(json.dumps(out,indent=2))
    print(tag,{k:round(max(r[k] for r in out),4) for k in out[0] if k!='seed'})


if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)
