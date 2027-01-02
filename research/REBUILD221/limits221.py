"""Deployment-independent workload envelope, including all work in the drain."""
import json
import sys
import numpy as np
from simulation.world221 import generate
from comparison.revision221 import revise
from .audit221 import records, ROOT


def certificate(rows):
    # D >= U + C + .15D (aggregate, once only).
    # Until T+L, work <= y*C + E + L*sum(rated-y)_+.
    # Beyond T+L only late jobs execute, at <= fmax each. Charge
    # remaining work times (1/y - 1/fmax) to their excess residence.
    c=np.geomspace(.00005,.1,181)[:,None]
    y=np.arange(60.,193.)[None,:]
    sums=np.zeros(len(c))
    evidence=[]
    count=0
    for row in rows:
        w=generate(row['seed'])
        if row['variant']!='base':revise(w,row['variant'])
        assert w.n==row['n'] and w.s==row['s'] and w.k==row['k']
        fmax=w.rated.max()
        actual=row['demand']
        wmax=w.work.max()*1.25*4/3
        assert abs(wmax-row['max_work'])<1.e-7
        original=np.array(row['excess'])[None,:]
        post=np.maximum(0,w.rated[:,None]-y).sum(0)
        # Per request lower bounds on compute, upload, and AP ingress.
        minimum=row['upload']+actual/fmax+row['input']/(.94*5)
        base_max=wmax/fmax+w.base.max()*1.25*768*8e-9*(1000/230+1/(.94*5))
        extra=wmax*np.maximum(1/y-1/fmax,0)
        L=base_max+extra/c
        rhs=row['upload']+(actual-original-post*L)/y+c*minimum
        choice=rhs.argmax(1)
        sums+=rhs.max(1)
        count+=row['q']
        evidence.append((choice,L,row['seed']))
    floor=1000*sums/(.85+c[:,0])/count
    i=int(floor.argmax())
    return dict(lower_ms=float(floor[i]),c=float(c[i,0]),q=int(count),
                parameters=[dict(seed=s,y=float(y[0,b[i]]),seconds=float(l[i,b[i]]))
                            for b,l,s in evidence])


def evaluate(tags):
    data,rows=records(tags)
    result=certificate(rows)
    print('Necessary lower bound',result['lower_ms'],'common c',result['c'])
    dest=ROOT/('-'.join(tags)+'_limit.json')
    dest.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    evaluate(sys.argv[1:])
