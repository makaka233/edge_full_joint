"""P23 common causal pool. NO input from P20/P21/P22 or P23 trace files."""
import ctypes as ct
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from simulation.control203 import verify,balanced
from simulation.paths203 import paths
from simulation.simple203 import simple
from simulation.bundle203 import batch,block
from training.physical203 import ROOT,observation

LIB=ROOT/'forecast23.dll'
ARMS=('dual23','proxy23','light23')


class Score:
    """Continuous demand integration over complete paths, no arrival simulation."""
    def __init__(self,z,pieces=32):
        self.z=z
        self.dll=ct.CDLL(str(LIB.resolve()))
        self.fn=self.dll.score23
        self.fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*17
        self.fn.restype=ct.c_int
        self.n=n=len(z['cpu'])
        self.M=len(z['bw'])
        self.B=len(z['offset'])-1
        self.K=pieces
        self.s=len(z['work'])
        self.rate=z['demand'].sum(axis=0)
        route=csr_matrix(z['routes'].reshape(n*n,-1))
        self.route=route
        # Interleave strata to avoid ordering all traffic from the same site.
        q=((np.arange(pieces)*13)%pieces+.5)/pieces
        origins=np.stack([np.searchsorted(np.cumsum(v),q*v.sum(),side='left')
                          for v in z['demand'].T],axis=1)
        v=np.roll(z['data'],1)
        v[z['offset'][:-1]]=z['inputs']
        solo=z['work']/np.minimum(z['cpu'],z['p'][:,None])
        self.inputs=[np.ascontiguousarray(a,np.int32) for a in
                     (z['offset'],route.indptr,route.indices,origins)]
        self.real=[np.ascontiguousarray(a,np.float64) for a in
                   (self.rate,solo,z['work'],z['p'],v,z['prop'],z['cpu'],z['bw'])]
        assert self.inputs[0][0]==0 and self.inputs[0][-1]==self.s
        assert origins.min()>=0 and origins.max()<n and route.shape==(n*n,self.M)
        assert self.real[1].shape==self.real[2].shape==(self.s,n)
        assert self.real[5].shape==(n,n)
        self.src,self.ix=route.nonzero()
        self.idle=np.zeros(n*n)
        np.maximum.at(self.idle,self.src,1./z['bw'][self.ix])
        self.idle=self.idle.reshape(n,n)
        self.entry=z['demand'].T/np.maximum(self.rate[:,None],1.e-15)

    def compute(self,x,shared):
        x=np.ascontiguousarray(x,np.int32)
        assert x.shape==(self.s,self.n)
        rec=dict(visits=np.zeros_like(x,dtype=float),offered=np.zeros(self.n),
                 traffic=np.zeros(self.M),stats=np.zeros((self.B,24)))
        bufs=[*self.inputs,x,*self.real,*rec.values()]
        code=self.fn(self.n,self.B,self.M,self.K,int(shared),*(a.ctypes.data for a in bufs))
        if code:raise ArithmeticError(('fluid forecast',code))
        return 1000.*rec['stats'][:,2].sum()/self.rate.sum(),rec


def models(w):
    z=observation(w)
    return [Score(dict(z,cpu=.8*w['nominal_cpu'],bw=.8*w['nominal_bw'])),Score(z)]


def pool(w,seed,rounds=96):
    # Exactly the same generation, including both rankings, for all arms.
    ms=models(w)
    z=ms[0].z
    r=np.stack([z['r'],z['s']])
    cap=np.stack([z['ram'],z['ssd']])
    keys={}
    xs=[]
    scores=[]
    def put(x):
        x=np.ascontiguousarray(x,np.int32)
        key=x.tobytes()
        if key not in keys:
            verify(z,x)
            vals=[[m.compute(x,k)[0] for k in (False,True)] for m in ms]
            keys[key]=len(xs)
            xs.append(x.copy())
            scores.append(np.mean(vals,axis=0))
        return keys[key]
    for share in (False,True):
        for x in paths(z,share):put(x)
        put(balanced(z,share))
    put(simple(w,seed,False,None)[0])
    for load in (1.,4.):
        put(simple(w,seed,True,None,direct=(load,1.,1.,0.,0.,0.))[0])
    init=len(xs)
    rng=np.random.default_rng([seed,2303])
    for epoch in range(rounds):
        q=epoch%2
        ranking=np.argsort(np.array(scores)[:,q],kind='stable')
        root=int(ranking[0 if epoch%8<6 else rng.integers(min(8,len(ranking)))])
        x=xs[root]
        m=ms[int(epoch%6>=4)]
        rec=m.compute(x,q)[1]
        model=m.z
        cpu=model['cpu']
        bw=model['bw']
        use=rec['traffic']/bw
        work=rec['offered']/cpu
        hot=work**2+use[:m.n]**2+use[m.n:2*m.n]**2
        stats=rec['stats']
        extra=(stats[:,2]-stats[:,7]-stats[:,11]).clip(0.)
        busy=np.zeros(m.n**2)
        np.maximum.at(busy,m.src,((2*use+3*use**2)/bw)[m.ix])
        busy=busy.reshape(m.n,m.n)
        freq=rec['visits']/np.maximum(m.rate[np.repeat(np.arange(m.B),np.diff(z['offset']))][:,None],1.e-12)
        chance=(freq+.001)*x*(hot+.02)*(x.sum(1)>1)[:,None]
        room=cap-r@x

        def observed(y):
            return scores[put(y)][q]
        observed.base=scores[root][q]

        def propose(i):
            if i%3==0 or (i%3==1 and i<18):
                return block(dict(model,cpu=cpu[None]),x,rng,rec,1.,m.idle,busy,
                             m.real[1],r,cap,m.entry,hot,extra),'joint'
            y=x.copy()
            if chance.sum() and (i%2==0 or i>60):
                stage,node=divmod(int(rng.choice(chance.size,p=chance.ravel()/chance.sum())),m.n)
                y[stage,node]=0
                if i%4==0:return y,'remove'
            else:
                stage=int(rng.integers(len(y)))
            ok=np.flatnonzero((x[stage]==0)&(room>=r[:,stage,None]-1.e-10).all(0))
            if len(ok):
                price=m.real[1][stage,ok]*(1.+work[ok]**2)
                y[stage,ok[np.argmin(price*rng.lognormal(0.,.2,len(ok)))]]=1
            return y,'row'
        batch(x,r,cap,rng,observed,propose)
    return np.stack(xs),np.stack(scores),init


def select(w,seed,arm):
    if arm not in ARMS:raise ValueError(arm)
    xs,scores,initial=pool(w,seed)
    rank=np.argsort(scores[:,int(arm!='dual23')],kind='stable')
    ix=rank[:12]
    data=dict(probes=0,initial=initial,pool_count=len(xs),top=ix.tolist(),
              pool_sha=hashlib.sha256(xs.tobytes()).hexdigest(),
              scoring_library=hashlib.sha256(LIB.read_bytes()).hexdigest(),
              scores=scores.tolist(),selected=int(ix[0]))
    if arm=='light23':
        from simulation.funnel203 import pair,forecasts
        fs=forecasts(w)
        confirm=[pair(fs,xs[j],seed,3400000011,12.) for j in ix]
        data.update(confirmation=confirm,probes=2*len(ix),
                    selected=int(ix[np.argmin(np.mean(confirm,axis=1))]))
    x=xs[data['selected']]
    verify(w,x)
    return x,data
