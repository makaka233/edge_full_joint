"""Service-as-a-whole comparison. All replicas contain the entire service.

No solver for the deployment; no change to event execution or actual S.
The planning load assumes each request stays on one host. Real dispatch
continues to be free to switch hosts at each stage.
"""
import numpy as np
from simulation.control203 import verify, balanced
from simulation.joint203 import _whole, independent, choose


def _score(y,mu,rate,t,peak):
    # y is [option, service, host]. Apportion a host's unit of CPU time
    # between its resident services. A large number of colocated replicas
    # must not all be credited with the entire node.
    speed=y*mu
    g=rate/np.maximum(speed.sum(2),1.e-12)
    share=y*g[:,:,None]
    for step in range(5):
        share/=np.maximum(1.e-14,share.sum(1,keepdims=True))
        allot=share*speed
        total=np.maximum(allot.sum(2),1.e-12)
        load=rate/total
        if step<4:
            share*=np.sqrt(load[:,:,None])
    # Delay at the nominal mix and a smooth approximation to peak pressure.
    expected=(allot*t).sum(2)/total
    p=12 if peak else 4
    return np.linalg.norm(load,ord=p,axis=1)*np.average(expected,axis=1,weights=rate)


def _edits(y,r,s,ram,disk):
    # Change one whole service on a host or exchange replicas on two hosts.
    # Only genuine capacity and coverage checks limit a legal trial.
    nr,nc=y.shape
    free_r,free_s=ram-r@y,disk-s@y
    missing,j=np.where(~y)
    k,l=np.where(y)
    room=(r[missing]<=free_r[j]+1.e-9)&(s[missing]<=free_s[j]+1.e-9)
    want,where=missing[room],j[room]
    add=np.repeat(y[None],len(want),0)
    add[np.arange(len(want)),want,where]=True
    b,h=np.where(np.broadcast_to((y.sum(1)>1)[:,None],y.shape)&y)
    remove=np.repeat(y[None],len(b),0)
    remove[np.arange(len(b)),b,h]=False
    u,v=np.where((j[:,None]==l)&(y.sum(1)[k]>1)&
                 ((r[missing,None]-r[k])<=free_r[l]+1.e-9)&
                 ((s[missing,None]-s[k])<=free_s[l]+1.e-9))
    switch=np.repeat(y[None],len(u),0)
    ix=np.arange(len(u))
    switch[ix,k[v],l[v]]=False
    switch[ix,missing[u],j[u]]=True
    u,v=np.triu_indices(len(k),1)
    a,c,i,m=k[u],k[v],l[u],l[v]
    ok=~y[a,m]&~y[c,i]
    for use,margin in [(r,free_r),(s,free_s)]:
        delta=use[a]-use[c]
        ok&=(delta<=margin[m]+1.e-9)&(-delta<=margin[i]+1.e-9)
    a,c,i,m=[z[ok] for z in (a,c,i,m)]
    ix=np.arange(len(a))
    swap=np.repeat(y[None],len(a),0)
    swap[ix,a,i]=False
    swap[ix,c,m]=False
    swap[ix,a,m]=True
    swap[ix,c,i]=True
    return np.concatenate((y[None],add,remove,switch,swap))


def options(w,robust=False):
    lo=w['offset'][:-1]
    lengths=np.diff(w['offset'])
    r,s,work=[np.add.reduceat(w[k],lo,axis=0) for k in ('r','s','work')]
    time=np.add.reduceat(w['work']/np.minimum(w['cpu'],w['p'][:,None]),lo,axis=0)
    mu=w['cpu']/work
    rate=w['demand'].sum(0)
    seeds=[balanced(w),choose(w,whole=True,common=True),independent(w,True)]
    seeds=[x for x in seeds if _whole(x,w['offset'])]
    if not seeds:raise ValueError('no whole-service layout')
    # Give the stronger benchmark its previous starts as well as exchanges.
    result=list(seeds)
    for peak in ((False,True,'capacity') if robust else (False,True)):
        # The last start minimises shared pressure alone. Final selection
        # still uses actual, independently sampled end-to-end delays.
        current_time=np.ones_like(time) if peak=='capacity' else time
        y=np.stack(seeds)[:,lo,:].astype(bool)
        for _ in range(24):
            j=np.argmin(_score(y,mu,rate,current_time,peak))
            if len(y)>len(seeds) and j==0:break
            y=_edits(y[j],r,s,w['ram'],w['ssd'])
        x=np.repeat(y[np.argmin(_score(y,mu,rate,current_time,peak))],lengths,axis=0).astype(np.int32)
        verify(w,x)
        result.append(x)
    return result
