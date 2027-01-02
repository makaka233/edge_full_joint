import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from simulation.world228 import generate
from simulation.env228 import simulate, native, ptr, RAW, check
from comparison.placements228 import witness, expand
from simulation.build228 import ROOT


class Test228(unittest.TestCase):
    def test_simultaneous_criteria(self):
        from comparison.gate228 import criteria
        good=dict(delayMS=200.,wired=.15)
        self.assertTrue(all(criteria(good,250.,240.,240.).values()))
        self.assertFalse(criteria(dict(delayMS=199.,wired=.3),300.,300.,300.)['latency'])
        self.assertFalse(criteria(dict(delayMS=401.,wired=.3),600.,600.,600.)['latency'])
        self.assertFalse(criteria(good,249.,300.,300.)['whole'])
        self.assertFalse(criteria(good,300.,235.,300.)['direct'])
        self.assertFalse(criteria(good,300.,300.,235.)['portfolio'])
        self.assertFalse(criteria(dict(delayMS=200.,wired=.401),300.,300.,300.)['wired'])
        self.assertFalse(criteria(dict(delayMS=200.,wired=.149),300.,300.,300.)['wired'])

    def test_pressure_order_and_capacity(self):
        from comparison.ranking228 import pressure
        for installed in (False,'coverage'):
            w=generate(35221,installed=installed)
            x,share=witness(w)
            frozen=x.copy()
            estimate=pressure(w,x,True)
            actual=(w.service_cost*share).sum(0)/(.90*w.rated)
            self.assertLessEqual(estimate,actual.max()+1.e-8)
            self.assertLessEqual(pressure(w,x,False),estimate+1.e-8)
            expanded=expand(w,x,False)
            self.assertLessEqual(pressure(w,expanded,False),pressure(w,x,False)+1.e-8)
            np.testing.assert_array_equal(frozen,x)

    def test_blind_forecast(self):
        from comparison.ranking228 import forecast
        w=generate(909)
        old=forecast(w)
        w.intervals[:]=0
        w.logits[:]=np.inf
        w.members[:,2]=np.nan
        trial=forecast(w)
        for key in ('intervals','logits','members'):
            np.testing.assert_array_equal(getattr(old,key),getattr(trial,key))
            self.assertFalse(np.array_equal(getattr(old,key),getattr(w,key)))

    def test_wire_monotone(self):
        from ctypes import c_double,c_int
        fn=native().transfer228
        fn.argtypes=[c_double,c_double,c_double,c_int]
        fn.restype=c_double
        for shadow in (0,1):
            for alpha in (1.,.6,1.35,2.,3.,1.55):
                for load in (.01,.1,1.,10.):
                    dt=np.r_[0.,np.geomspace(.0001,20,300)]
                    loss=np.array([fn(t,load,alpha,shadow) for t in dt])
                    self.assertTrue((np.diff(loss)>0).all())
                    self.assertGreaterEqual(loss.min(),0.)

    def test_continuous(self):
        rng=np.random.default_rng(91228)
        for it in range(180):
            n,m=rng.integers(2,12,2)
            a=np.r_[rng.random((m,n))<.5,np.eye(n)].astype(np.int32)
            w=rng.uniform(.05,2,n)
            c=rng.uniform(.5,2.5,m+n)
            if it%4==0:
                a[0]=1
                a[1]=1
                a[1,0]=0
                c[1]=c[0]*(1+1e-8)
            out=np.zeros(n+1)
            steps=native().solve228(n,len(c),ptr(w),ptr(c),a.ctypes.data,ptr(out))
            self.assertGreaterEqual(steps,0)
            x=out[:-1]
            self.assertTrue(np.all(a@x<=c*(1+1e-10)))
            self.assertLessEqual(out[-1],1e-9)
            # Independent primal solution, plus primal/dual KKT certificate via NNLS.
            from scipy.optimize import nnls
            tight=a@x>=c*(1-1e-7)
            lam,_=nnls(a[tight].T.astype(float),w/x**2,maxiter=1000)
            lower=(2*np.sqrt(w*(a[tight].T@lam))).sum()-c[tight]@lam
            self.assertLess((sum(w/x)-lower)/sum(w/x),1e-8)
            if it<24:
                ans=minimize(lambda y:sum(w/y),np.full(n,c.min()/n),jac=lambda y:-w/y**2,
                             bounds=[(1e-9,None)]*n,method='SLSQP',
                             constraints=[dict(type='ineq',fun=lambda y:c-a@y,jac=lambda y:-a)],
                             options=dict(ftol=1e-12,maxiter=800))
                self.assertAlmostEqual(ans.fun/sum(w/x),1,places=6)

    def test_external_and_drain(self):
        w=generate(623,20,20)
        x,share=witness(w)
        y=expand(w,x,False,'network')
        def stages(t,i,src,whole,q,mat,pinned,obs):
            return np.flatnonzero(mat[i])[0]
        with TemporaryDirectory(dir=ROOT) as name:
            def trial(b,whole,rule,num):
                path=Path(name)/str(num)
                res=simulate(w,b,25,whole=whole,seed=278,scheduler=rule,share=share,raw=path)
                a=np.sort(np.fromfile(path,dtype=RAW),order='id')
                self.assertEqual(a.size,res['done'])
                self.assertTrue(np.allclose(a['delay'],a['upload']+a['compute']+a['ingress']+a['inter']))
                self.assertAlmostEqual(a['delay'].sum(),res['area'],places=7)
                self.assertGreater(res['tail_area'],0)
                for h in range(5):
                    idx=w.off[a['svc']]+h
                    mask=idx<w.off[a['svc']+1]
                    j=(a['route']>>(6*h))&63
                    self.assertTrue(b[idx[mask],j[mask]].all())
                factor=np.zeros(len(a))
                for h in range(5):
                    r=w.off[a['svc']]+h
                    ok=r<w.off[a['svc']+1]
                    typ=a['mask'][ok]>>8
                    base=a['input'][ok]/(768*8e-9)
                    nodes=(a['route'][ok]>>(6*h))&63
                    work=base*w.dens[a['svc'][ok],typ]*w.profile[r[ok],typ,0]
                    sign=2*((a['mask'][ok]>>h)&1).astype(float)-1
                    factor[ok]+=work*(1+.2*sign)*w.slow[r[ok],typ,nodes]
                self.assertAlmostEqual(factor.sum()/res['served'],1.,places=9)
                self.assertTrue(np.all(factor>=a['work']-1.e-9))
                return a
            a=trial(x,True,0,1)
            z=trial(y,False,stages,2)
            self.assertEqual(a['cross'].sum(),0)
            self.assertGreater(z['cross'].sum(),0)
            for field in ['birth','user','upload','input','work','mask','svc','logical']:
                np.testing.assert_array_equal(a[field],z[field])
            trial(witness(generate(623,20,20))[0],True,0,3)
            np.testing.assert_array_equal(a,trial(x,True,0,4))

    def test_commitments(self):
        for whole in [True,False]:
            w=generate(872)
            base,_=witness(w)
            x=expand(w,base,whole)
            def control(t,i,mat,refs,obs):
                self.assertEqual(len(obs['live']),obs['node'][:,1].sum()+np.count_nonzero(obs['live'][:,6]))
                self.assertGreaterEqual(obs['live'][:,8].min(initial=1),0)
                if i%3==0:return None
                if i%3==1:return base
                return x
            z=simulate(w,x,65,seed=369,whole=whole,period=5,control=control)
            self.assertGreater(z['changes'],2)
            self.assertTrue(any(h[4] for h in z['history']))
            self.assertAlmostEqual(z['tail_area']+sum(h[3] for h in z['history']),z['delay'],places=6)
            with self.assertRaises(ValueError):
                simulate(w,x,10,seed=369,whole=whole,period=5,control=lambda *args:np.zeros_like(x))
            with self.assertRaises(ValueError):
                check(w,np.ones_like(x))
            with self.assertRaisesRegex(RuntimeError,"S illegal"):
                simulate(w,x,5,seed=369,scheduler=lambda *args:-1)

    def test_generation(self):
        for n,s in ((20,8),(20,20),(50,8),(50,20),(31,15)):
            w=generate(231*n+s,n,s)
            self.assertEqual(len(set(w.kind)),s)
            self.assertEqual(len(set(w.contract)),s)
            self.assertEqual(len(w.operations),w.k)
            self.assertTrue((w.sub<s).all() and (w.sub>=0).all())
            x,f=witness(w)
            self.assertTrue(((f*w.service_cost).sum(0)<.9*w.rated).all())
            np.testing.assert_allclose(f.sum(1),1)
            np.testing.assert_allclose(w.ap_calls.sum((0,2))/w.calls.sum(),w.pop)
            np.testing.assert_allclose(np.add.reduceat(w.spec[:,0],w.off[:-1]),1)
            self.assertTrue((np.bincount(w.ap)<=300).all())
            for z,path in enumerate(w.paths):
                u,j=divmod(z,w.n)
                for e in path:
                    self.assertEqual(w.links[e,0],u)
                    u=w.links[e,1]
                self.assertEqual(u,j)
            free=generate(231*n+s)
            swap=generate(231*n+s,catalog_seed=287)
            for key in ('capacity','rated','links','ap','ng','node','ug'):
                np.testing.assert_array_equal(getattr(free,key),getattr(swap,key))
            alt=generate(231*n+s,n,s,catalog_seed=19)
            for key in ('capacity','rated','links','ap','ng','node','ug'):
                np.testing.assert_array_equal(getattr(w,key),getattr(alt,key))
            self.assertGreater(np.min(np.diff(w.off)),1)
            self.assertLessEqual(np.max(np.diff(w.off)),5)
            self.assertTrue((w.out_mb[w.off[1:]-1]==0).all())
            np.testing.assert_allclose(w.demand.sum(),w.calls@w.work)
