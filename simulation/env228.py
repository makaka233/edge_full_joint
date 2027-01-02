"""Single-system physical runner. D/T use a boundary callback, S a per-choice callback."""
from ctypes import (CDLL, CFUNCTYPE, POINTER, c_double, c_int, c_uint64, c_void_p,
                    c_char_p, create_string_buffer)
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
from simulation.build228 import LIB

P = POINTER(c_double)
Change = CFUNCTYPE(c_int,c_double,c_int,P,P,P)
Choice = CFUNCTYPE(c_int,c_double,c_int,c_int,c_int,P,P,P,P)
RAW = np.dtype([('id','<u8')]+[(x,'<f8') for x in
    'birth delay upload ingress compute inter work input logical cross hop'.split()]+
    [(x,'<u4') for x in 'user svc route mask'.split()])
NAMES = ('q done delay upload ingress compute inter cpu_contention ingress_contention '
         'inter_contention demand input served wire stages flows cpu_solves wire_solves '
         'dual_steps cpu_error dual_gap link_error hop cross triggers changes decisions '
         'time_error elapsed relative_residual events max_delay logical transfers max_live '
         'area tail_area hash_lo hash_hi').split()


@lru_cache
def native():
    dll = CDLL(str(LIB.resolve()))
    dll.run228.argtypes=[P,c_uint64,c_int,c_int,c_double,c_double,P,P,P,P,c_void_p,c_void_p,c_char_p,c_char_p]
    dll.solve228.argtypes=[c_int,c_int,P,P,c_void_p,P]
    return dll


def ptr(x):
    return x.ctypes.data_as(P)


def pack(w):
    return np.concatenate([
        [w.n,w.s,w.k,w.m,w.g,w.na,len(w.edges),w.rate],w.off,
        np.c_[w.base,w.work].ravel(),w.spec.ravel(),
        np.c_[w.ng,w.rated,w.capacity].ravel(),w.edges.ravel(),
        w.serial_paths,w.members.ravel(),w.blocks.ravel(),w.dens.ravel(),
        w.profile.ravel(),w.slow.ravel(),[w.groups],w.logits.ravel()])


def check(w,x,whole=False,pinned=None):
    x=np.asarray(x)
    if x.shape!=(w.k,w.n) or not np.isin(x,[0,1]).all() or not x.any(1).all():
        raise ValueError('binary coverage')
    if whole and not np.array_equal(x,x[w.off[w.stage]]):
        raise ValueError('incomplete full replica')
    occupied=x.astype(bool)
    if pinned is not None:
        occupied |= pinned>0
    left=w.capacity-occupied.T@w.size
    if left.min()<0:
        raise ValueError('resource overflow')
    return left


def simulate(w,x,seconds,*,seed,whole=False,scheduler=8,share=None,control=None,
             raw=None,period=10800):
    check(w,x,whole)
    if not np.isfinite([seconds,period]).all() or seconds<=0 or period<=0:
        raise ValueError('clock')
    if not callable(scheduler) and scheduler not in range(12):
        raise ValueError('unknown scheduler')
    n,l,k=w.n,len(w.edges),w.k
    if share is None:
        share=x[w.off[:-1]]*w.rated
        share=share/share.sum(1)[:,None]
    if np.shape(share)!=(w.s,n):
        raise ValueError('share')
    if scheduler==0 and (control is not None or (share<0).any() or
            not np.allclose(share.sum(1),1) or (share*(1-x[w.off[:-1]])).any()):
        raise ValueError('invalid static binding')
    if raw and Path(raw).exists(): raise FileExistsError(raw)
    data=np.concatenate([pack(w),np.ravel(x),np.ravel(share),w.intervals])
    out=np.zeros(173)
    usage=np.zeros(2*n+2*l)
    hist=np.zeros((int(np.ceil(seconds/period)),7))
    svc=np.zeros((w.s,10))
    errors=[]
    def view(p,shape):
        return np.ctypeslib.as_array(p,shape=shape).copy()
    def state(p,extended=False):
        pos=3*n+2*l
        live=int(p[pos])
        tail=pos+1+20*live
        z=view(p,(tail+(2*w.g*k+w.s+w.recent if extended else 0),))
        obs=dict(node=z[:3*n].reshape(n,3),wire=z[3*n:3*n+2*l].reshape(l,2))
        obs['live']=z[pos+1:tail].reshape(live,20)
        if extended:
            end=tail+2*w.g*k
            split=end+w.s+(w.g+w.groups)*60
            obs.update(marks=z[tail:end].reshape(2,w.g,k),calls=z[end:end+w.s],
                       counts=z[end+w.s:split].reshape(w.g+w.groups,60),
                       content=z[split:].reshape(w.na,w.s,6))
        return obs
    def act(t,step,mat,ref,obs):
        try:
            old,pins=view(mat,(k,n)),view(ref,(k,n))
            new=control(t,step,old,pins,state(obs,True))
            if new is None:
                return 0
            check(w,new,whole,pins)
            np.ctypeslib.as_array(mat,shape=(k,n))[:]=new
            return 1
        except Exception as ex:
            errors.append(ex)
            return -1
    def pick(t,i,u,b,q,mat,ref,obs):
        try:
            return int(scheduler(t,i,u,bool(b),view(q,(14,)),view(mat,(k,n)),view(ref,(k,n)),state(obs)))
        except Exception as ex:
            errors.append(ex)
            return -1
    cb=Change(act) if control else None
    sc=Choice(pick) if callable(scheduler) else None
    err=create_string_buffer(256)
    start=time.perf_counter()
    rc=native().run228(ptr(data),seed,whole,-1 if sc else scheduler,seconds,period,
                       ptr(out),ptr(usage),ptr(hist),ptr(svc),cb,sc,
                       str(raw).encode() if raw else None,err)
    wall=time.perf_counter()-start
    if errors: raise errors[0]
    if rc: raise RuntimeError(err.value.decode())
    z=dict(zip(NAMES,out.tolist()))
    # All admissible schedules, including clairvoyant ones, share this supply.
    # Unfinished pre-cut jobs pay at least 60 s of E2E time apiece.
    grid=np.arange(60,193)
    wmax=5888*.00535*1.25*1.2
    z.update(reference_demand=float(svc[:,7].sum()),early_work=out[39],excess=out[40:].tolist(),max_work=wmax,
             occupancy_bound_s=float(np.max((out[39]-out[40:])/grid)))
    if not (z['q']==z['done']==svc[:,0].sum() and z['time_error']<1e-8 and
            z['cpu_error']<=1e-12 and z['dual_gap']<=2e-11 and z['link_error']<=1e-12 and
            z['relative_residual']<=1 and np.allclose(
            [z['served'],z['wire'],z['delay'],usage[:n].sum(),usage[2*n:2*n+l].sum()],
            [z['demand'],z['input']+z['cross'],z['area'],z['demand'],z['hop']],
            rtol=1e-9,atol=1e-10) and (not whole or z['cross']==0)):
        raise ArithmeticError(z)
    z.update(wall=wall,ms=1000*z['delay']/max(z['q'],1),
             wired=(z['ingress']+z['inter'])/max(z['delay'],1e-100),
             cpu_load=(usage[:n]/usage[n:2*n]).tolist(),
             edge_load=(usage[2*n:2*n+l]/usage[2*n+l:]).tolist(),
             history=hist.tolist(),by_service=svc.tolist())
    return z
