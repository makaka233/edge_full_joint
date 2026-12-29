"""Development Agent-D. No imported placement policy, controller state, or training runs."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from simulation.catalog192 import BUS, FIRST, M, AP
from simulation.world192 import Prefix, load, ptr, native_error, STEP
from training.forecast192 import Forecast
from training.noise192 import race

# The controller sees physical features and conditional action values, never
# a proposed deployment. Every valid prefix transition remains stochastic.
@lru_cache(None)
def _flow():
    b=load()
    P,I=C.c_void_p,C.c_int
    def bind(name,rest,*types):
        f=getattr(b,'e192_'+name);f.restype=rest;f.argtypes=list(types)
    bind('flow',P,I,I,*([P]*8))
    bind('next',I,P,I,P,P,P)
    bind('finish',None,P)
    return b

# Tabulate the same two layer hinge network in native and Python code.
# Weight arrays contain learned response values, not empirical expert actions.
GRID=512
def work_readout(table):
    """Read the fitted log-occupancy per unit of input work.
    The last grid point uses the last finite odds (plus one).
    """
    u=np.arange(1,table.shape[1],dtype=float)/(table.shape[1]-1)
    v=u/np.maximum(1.-u,1./(table.shape[1]-1))
    out=np.zeros_like(table)
    out[:,1:]=v*np.log1p(np.expm1(np.maximum(table[:,1:],0.))/v)
    return out

def phi(x):
    x=np.asarray(x)
    u=x/(1+x)
    return np.maximum(0.,u[...,None]-np.arange(0,32)/32.)

class Response:
    """Learn CPU / wire resource occupancy as a function of predicted work.
    Ridge readout of a fixed ReLU basis. Training uses only *executed*
    actions. No queue law, cost magnitudes or ranking supplied as labels.
    """
    def __init__(self):
        self.gram=np.zeros((2,32,32))
        self.rhs=np.zeros((2,32))
        self.coef=np.zeros_like(self.rhs)
        self.refresh()
    def refresh(self):
        self.coef=np.linalg.solve(self.gram+.002*np.eye(32),self.rhs[...,None])[...,0]
        u=np.arange(GRID+1)/GRID
        self.table=np.ascontiguousarray(np.maximum(0.,u[:,None]-np.arange(32)/32.)@self.coef.T).T.copy()
        if getattr(self,'work',False):self.table=work_readout(self.table)
    def fit(self,x,y,n):
        obs=np.log1p(y)
        pred=np.zeros_like(y)
        for typ,ix in enumerate((slice(0,n),slice(n,None))):
            z=phi(x[ix])
            pred[ix]=z@self.coef[typ]
            self.gram[typ]+=z.T@z
            self.rhs[typ]+=z.T@obs[ix]
        return np.mean((obs-pred)**2)
    def state(self):
        return {k:torch.from_numpy(v.copy()) for k,v in vars(self).items() if isinstance(v,np.ndarray)}

def estimate(model,h):
    x=torch.as_tensor(h[None],dtype=torch.float32)
    return model(x,torch.tensor([len(h)]))[0]

def features(w,rates):
    s=w.s;n=s.n
    cap=w.caps[w.t]
    loc=np.zeros((n,8));np.add.at(loc,s.entry,rates)
    rho=rates.sum(0)
    # Actual measured, causally available state. No future rates or population.
    prev_cpu=np.zeros_like(s.work) if w.last is None else w.last[1][:,:,1]/7200
    distance=s.paths@(1/cap[n:n+s.edges])
    incoming=loc.T@distance
    outgoing=loc.T@distance.T
    mem=s.ram[:M,None]/s.ram[M:]
    disk=s.disk[:M,None]/s.disk[M:]
    masks=w.pins
    rem1=(s.ram[:M]@masks)/s.ram[M:]
    rem2=(s.disk[:M]@masks)/s.disk[M:]
    col=lambda x:x[BUS,None]
    a=s.work/cap[:n]
    z=np.stack(np.broadcast_arrays(
        np.log1p(a*10),np.log1p(s.work/100),np.log(cap[:n]/1000),
        mem,disk,col(np.log1p(rho)),np.log1p(loc.T[BUS]),np.log1p(10*incoming[BUS]),
        np.log1p(10*outgoing[BUS]),np.log1p(s.mb[:M,None]),rem1,rem2,
        w.previous,masks,w.cached,np.log1p(prev_cpu),np.log1p(w.residual[:n,0]),
        np.log1p(w.residual[:n,1]/cap[:n])),axis=-1)
    return torch.tensor(z,dtype=torch.float64)

class Actor(nn.Module):
    """All parameters of the residual policy and resource price scales."""
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(M,5)
        self.encoder=nn.Sequential(nn.Linear(18+5,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.cell=nn.Linear(16,1)
        self.pool=nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,6))
        self.double()
    def forward(self,z):
        x=self.token.weight[:,None].expand(M,z.shape[1],-1)
        e=self.encoder(torch.cat([x,z],dim=-1))
        cell=self.cell(e).flatten()
        d=self.pool(e.mean((0,1)))
        # A lower fitted holding cost gives a higher probability. At the
        # empty data set both fitted differences are identically zero.
        price=-torch.exp(2*torch.tanh(d[3:5]))
        return torch.cat((cell-np.log(z.shape[1]),d[5:])),torch.cat((d[:3],price))

@dataclass
class Trace:
    z: torch.Tensor
    mask: np.ndarray
    dynamic: np.ndarray
    ids: np.ndarray
    logp: np.ndarray
    x: np.ndarray
    load: np.ndarray
    factor: bool|str=False
    underflow: int=0
    max_range: float=0.
    @property
    def lp(self):return self.logp.sum()
    def replay(self,net):
        b,coeff=net(self.z)
        d=torch.from_numpy(self.dynamic)
        logits=b+(d@coeff if coeff.ndim==1 else (d*coeff).sum(-1))
        mask=torch.from_numpy(self.mask)
        if self.factor:
            # Maintain the action mass of each row under the residual policy.
            # Avoid undefined gradients on a row having no allowed placement.
            def norm(v):
                v=v[:,:-1].reshape(len(v),M,-1)
                ok=mask[:,:-1].reshape(v.shape)
                u=v.masked_fill(~ok,-torch.inf)
                return u.masked_fill(~ok.any(-1,keepdim=True),0.).logsumexp(-1,keepdim=True)
            offset=norm(b+d[:,:,:3]@coeff[:3])-norm(logits)
            if self.factor=='renew':
                # Only an existing stage has an observed within-prefix serving
                # distribution against which to price a change in replica count.
                offset=offset*(d[:,:-1,0].reshape(len(d),M,-1)==0).all(-1,keepdim=True)
            logits=torch.cat(((logits[:,:-1].reshape(len(logits),M,-1)+offset).flatten(1),logits[:,-1:]),1)
        logits=logits.masked_fill(~mask,-torch.inf)
        full=logits.log_softmax(-1)
        pick=full.gather(1,torch.from_numpy(self.ids[:,None]))[:,0]
        return pick,full

def sample(w,actor,model,rates,rng,*,fixed=None,factor=False):
    lib=_flow()
    s=w.s;n=s.n;D=M*n
    z=features(w,rates)
    with torch.no_grad():
        b,c=(v.numpy() for v in actor(z))
    rates=np.ascontiguousarray(rates,dtype='d')
    assert rates.shape==(AP,8) and np.isfinite(rates).all() and np.all(rates>=0)
    if not np.isfinite(model.table).all():raise FloatingPointError('response')
    h=lib.e192_flow(n,s.edges,*map(ptr,(s.route,s.dst,s.entry,s.work,s.mb,w.caps[w.t],rates,model.table)))
    if not h:raise native_error()
    a=np.zeros((M,n),np.uint8)
    load_now=np.zeros(n+s.edges)
    ids=[];logp=[];masks=[];seq=[]
    underflow=0;max_range=0.
    prev=-1
    try:
        with Prefix(s,w.pins) as f:
            for step in range(D+1):
                mask=f.choices(prev).astype(bool)
                d=np.zeros((D+1,5),dtype='d')
                if lib.e192_next(h,prev,ptr(mask),ptr(d),ptr(load_now)):raise native_error()
                if c.ndim==2:
                    if factor:raise ValueError('incompatible controller')
                    d=contextual(d,mask,n)
                    if getattr(model,'scale',False):d=rescale(d,mask)
                elif getattr(model,'unit',False):
                    d[:,3:]=40*np.arcsinh(np.sinh(d[:,3:])/40.)
                l=b+(d@c if c.ndim==1 else np.einsum('ij,ij->i',d,c))
                if not np.isfinite(l).all():raise FloatingPointError('behavior')
                if factor:
                    def norm(v):
                        a=np.where(mask[:-1],v[:-1],-np.inf).reshape(M,n)
                        mx=np.max(a,axis=1,keepdims=True)
                        mx[~np.isfinite(mx)]=0.
                        total=np.exp(a-mx).sum(1,keepdims=True)
                        return mx+np.log(np.where(total>0,total,1.))
                    offset=norm(b+d[:,:3]@c[:3])-norm(l)
                    if factor=='renew':offset*=~a.any(1,keepdims=True)
                    l[:-1].reshape(M,n)[:]+=offset
                l[~mask]=-np.inf
                centered=l-np.max(l)
                valid=centered[mask]
                if not np.isfinite(valid).all():raise ArithmeticError('non-finite log weight')
                max_range=max(max_range,-float(valid.min()))
                # Draw directly in log space. A vanishing *linear* weight
                # cannot be used to discard any action or stop evaluation.
                lost=int((np.exp(valid)==0).sum())
                underflow+=lost
                normalizer=np.logaddexp.reduce(valid) if lost else np.log(np.exp(centered).sum())
                # Open-uniform Gumbels avoid losing small trailing categories
                # to a cumulative sum already rounded to one.
                if fixed is None:
                    noise=race(rng,len(l)) if getattr(model,'extend',False) else rng.gumbel(size=len(l))
                    j=int(np.argmax(l+noise))
                else:j=int(fixed[step])
                if not mask[j]:raise ValueError('replay of infeasible action')
                logp.append(centered[j]-normalizer)
                ids.append(j);masks.append(mask);seq.append(d)
                if j==D:break
                a.flat[j]=1
                prev=j
        if ids[-1]!=D or (fixed is not None and len(ids)!=len(fixed)):raise ValueError('stop')
        w.check(a)
        return Trace(z,np.stack(masks),np.stack(seq),np.asarray(ids,'int64'),np.array(logp),a,load_now,factor,underflow,max_range)
    finally:
        lib.e192_finish(h)

def rescale(d,mask):
    """Prefix-local feature units, independent of outcomes and chosen action."""
    result=d.copy()
    x=result[:-1,3:]
    valid=mask[:-1].astype(bool,copy=False)
    x[~valid]=0.
    result[-1,3:]=0.
    # Normalize the unit of each sensor across currently available cells.
    # Include valid zeros. Retain the original zero, including STOP.
    rms=np.sqrt(np.einsum('ij,ij->j',x,x)/max(1,int(valid.sum())))
    x/=np.where(rms>0.,rms,1.)
    return result

def contextual(d,mask,n):
    """Lossless split into row-mean and within-row conditional changes.

    This controller has no signed cost coefficient, crossover point or
    cost-to-score transform. Recover the two native response measurements.
    """
    v=np.sinh(d[:-1,3:].reshape(M,n,2))/40.
    ok=mask[:-1].reshape(M,n,1)
    avg=v.sum(1,keepdims=True)/np.maximum(1,ok.sum(1,keepdims=True))
    centered=v-avg
    r=np.zeros((M*n+1,11),dtype='d')
    g=r[:-1].reshape(M,n,-1)
    g[:,:,:3]=d[:-1,:3].reshape(M,n,3)
    g[:,:,3:5]=centered
    g[:,:,5:7]=avg
    # Supply the measured partial assignment indicator as an interaction
    # feature; neither regime is assigned a sign or a mandatory probability.
    g[:,:,7:11]=g[:,:,3:7]*(g[:,:,0:1]>0)
    return r

class ContextActor(nn.Module):
    """Signed response and prefix weights are learned independently per cell."""
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(M,5)
        self.encoder=nn.Sequential(nn.Linear(23,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,12))
        self.stop=nn.Linear(16,1)
        self.double()
    def forward(self,z):
        x=self.token.weight[:,None].expand(M,z.shape[1],-1)
        e=self.encoder(torch.cat([x,z],dim=-1))
        state=torch.cat([e,e.mean(1,keepdim=True).expand_as(e),
                         e.mean(0,keepdim=True).expand_as(e)],-1)
        v=self.read(state).flatten(0,1)
        stop=self.stop(e.mean((0,1)))
        return torch.cat((v[:,0]-np.log(z.shape[1]),stop)),torch.cat((v[:,1:],v.new_zeros(1,11)))
