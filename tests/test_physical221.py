import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from simulation.world221 import generate
from simulation.env221 import simulate, native, ptr, RAW, check
from comparison.placements221 import witness, expand
from simulation.build221 import ROOT


class Test221(unittest.TestCase):
    def test_continuous(self):
        rng=np.random.default_rng(91221)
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
            steps=native().solve221(n,len(c),ptr(w),ptr(c),a.ctypes.data,ptr(out))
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

    def test_adaptive_bit_packing(self):
        from comparison.joint221 import design
        from types import SimpleNamespace
        w=generate(4361)
        x,_=witness(w)
        mat,controller,extra=design(w,x,"P",False,SimpleNamespace(budget=.025))
        z=simulate(w,mat,20,seed=902,control=controller,period=5,scheduler=6)
        self.assertEqual(z['triggers'],3)
        self.assertEqual(len(extra['ledger']),4)

    def test_generation(self):
        for n,s in ((20,8),(20,20),(50,8),(50,20),(31,15)):
            w=generate(231*n+s,n,s)
            self.assertEqual(len(set(w.kind)),s)
            self.assertEqual(len(set(w.contract)),s)
            self.assertEqual(len(w.operations),w.k)
            self.assertTrue((w.sub<s).all() and (w.sub>=0).all())
            x,f=witness(w)
            np.testing.assert_allclose(f.sum(1),1)
            np.testing.assert_allclose(w.ap_share.sum(0),w.pop)
            np.testing.assert_allclose(np.add.reduceat(w.spec[:,0],w.off[:-1]),1)
            self.assertTrue((np.bincount(w.ap)<=512).all())
            for z,path in enumerate(w.paths):
                u,j=divmod(z,w.n)
                for e in path:
                    self.assertEqual(w.edges[e,0],u)
                    u=w.edges[e,1]
                self.assertEqual(u,j)

    def test_dispatch_and_envelope(self):
        from comparison.routing221 import dispatch
        from comparison.revision221 import revise
        from research.REBUILD221.limits221 import certificate
        seed=2222005
        w=generate(seed)
        revise(w,'reference')
        x,_=witness(w)
        x=expand(w,x,True,'balance')
        shares,cpu,edge=dispatch(w,x)
        self.assertLess(max(cpu.max(),edge.max()),1.)
        np.testing.assert_allclose(shares.sum(1),1.)
        self.assertTrue((shares<=x[w.off[:-1]]).all())
        np.testing.assert_allclose(((w.pop*w.rate*w.m*w.work)@shares)/(.9*w.rated),cpu)
        z=simulate(w,x,60,seed=seed+34192717,whole=True,scheduler=0,share=shares)
        z.update(n=w.n,s=w.s,k=w.k,seed=seed,variant='reference')
        # With >=15% wire, or by adding just enough residence to meet 15%.
        cost=max(z['delay'],(z['compute']+z['upload'])/.85)
        self.assertLessEqual(certificate([z])['lower_ms'],cost*1000/z['q'])
