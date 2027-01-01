"""Check joint proposals and the causal, paired planning budgets."""
import numpy as np
from scipy.sparse import csr_matrix
from simulation.control203 import verify
from simulation.slate203 import exchange
from simulation.simple203 import simple
from simulation.envelope203 import SEEDS
from training.physical203 import observation,make


def test_slate_structure():
    edits=set()
    for seed in SEEDS:
        w=make(seed,1,'association')
        x=simple(w,seed,False,None)[0]
        backup=x.copy()
        z=observation(w)
        n=len(z['cpu'])
        routes=csr_matrix(z['routes'].reshape(n*n,-1))
        src,idx=routes.nonzero()
        inv=np.zeros(n*n)
        np.maximum.at(inv,src,1./z['bw'][idx])
        mu=z['demand'].T
        entry=mu/np.maximum(1.e-15,mu.sum(1,keepdims=True))
        rec=dict(visits=x.copy(),stats=np.zeros((len(mu),24)),
            traffic=z['bw']*.3,offered=z['cpu']*.5)
        z.update(cpu=z['cpu'][None],bw=z['bw'][None],demand=z['demand'][None])
        rng=np.random.default_rng(seed)
        for mode in range(4):
            y=exchange(z,x,rng,rec,3.,src,idx,inv.reshape(n,n),entry,mode)
            verify(w,y)
            np.testing.assert_array_equal(x,backup)
            edits.add(len(set(w['biz'][(x!=y).any(1)])))
    assert max(edits)>1


def test_prefix_and_call_budget(monkeypatch):
    import simulation.search203 as s
    seed=2034402
    w=make(seed,1,'association')
    x=simple(w,seed,False,None)[0]
    monkeypatch.setattr(s,'compare_open',lambda *args:(x.copy(),dict(candidates=[123.])))
    calls=[]
    class Stub:
        def __init__(self,f,tape):
            self.f=f
            assert f['cpu'].shape[0]==3 and f['demand'].shape[0]==1
        def run(self,y,sec,drain):
            calls.append(sec)
            assert drain
            return dict(visits=y,stats=np.ones((len(self.f['offset'])-1,24)),
                traffic=self.f['bw'][0]*.2,offered=self.f['cpu'][0]*.7)
        def close(self):pass
    monkeypatch.setattr(s,'Engine',Stub)
    monkeypatch.setattr(s,'summary',lambda r,*args:dict(meta=dict(numeric_pass=True),delay_ms=float(r['visits'].sum())))
    traces=[]
    for rounds in (48,192):
        calls.clear()
        y,info=s.search(w,seed,lambda _:None,grouped=True,slate=True,rounds=rounds,audit_prefix=True)
        verify(w,y)
        assert info['probes']==len(calls)+48==48+21*rounds+2*(1+rounds//8)
        assert calls.count(3.)==21*rounds
        traces.append(info)
    assert traces[0]['hashes']==traces[1]['hashes'][:7]
    assert traces[0]['prefix_sha']==traces[1]['prefix_sha']
