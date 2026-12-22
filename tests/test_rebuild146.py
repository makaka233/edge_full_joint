"""Synthetic interface/gradient tests. No native engine stepping."""
import contextlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from agents.deployment.hierarchy import CAP
from training import integrated_run as r


def synthetic(cat):
    quota = np.repeat(list(CAP),list(CAP.values()),axis=0)
    frame = np.r_[cat.nodes[:,0],quota.T.ravel(),np.ones(16),cat.stages[:,3:5].T.ravel(),1.]
    obs = np.random.default_rng(146).random(13160)
    return obs,frame


class JointTests(TestCase):
    def test_schedule(self):
        probes = [dict(seconds=t,periods=3,kind=k) for t,k in
                  [(20,"train")]*6+[(8,"dev")]*3]
        for n in range(2,97):
            self.assertLessEqual(48*3*(n+len(r.points(n)))+6*8*171,24000)
            self.assertIn(n,r.points(n))
        self.assertEqual(r.json.loads(r.json.dumps(r.plan(probes,40000)))["batches"],96)
        self.assertTrue(r.plan(probes,10)["short"])
        adv,_,scale = r.advantage([.1,.2,.3,.4]+[.8]*12)
        self.assertLess(scale[0],1)
        self.assertEqual(scale[1],1)
        self.assertLess(float(adv.reshape(4,4).sum(1).abs().max()),1e-12)

    def test_eligibility(self):
        def rows(d):
            return [dict(status="settled",seed=s,steps=[],delay=d,area=d*11,arrivals=11)
                    for s in r.C["test_seeds"]]
        a,b = rows(.7),rows(.6)
        self.assertEqual(r.assess(a,b)["verdict"],"passed")
        a[0]["status"] = "risk"
        self.assertEqual(r.assess(a,b)["verdict"],"incomplete_pairs")
        b[0]["status"] = "risk"
        self.assertEqual(r.assess(a,b)["verdict"],"failed")

    def test_full_gradient_and_checkpoint(self):
        if not r.ENGINE.exists():
            self.skipTest("requires REBUILD146 engine fixture")
        _,cat,routes = r.setup()
        obs,f = synthetic(cat)
        state = r.Frame.read(obs,8,f)
        missing = np.full_like(obs,np.nan)
        missing[6848:7016] = 0
        first = r.Frame.read(missing,0,f)
        self.assertTrue(np.isfinite(first.signals).all())
        model,opt = r.build(cat,routes,"cold1",initial=True)
        base = r.layout_digest(model)
        with mock.patch.object(r.JointAgent,"inherit",side_effect=AssertionError):
            self.assertEqual(base,r.layout_digest(r.build(cat,routes,"cold1",initial=True)[0]))
        self.assertNotEqual(base,r.layout_digest(r.build(cat,routes,"cold2",initial=True)[0]))
        transfer,_ = r.build(cat,routes,"transfer",initial=True)
        self.assertNotEqual(base,r.layout_digest(transfer))
        actions,tape = model.draw([first,state,state,first],[[146,i] for i in range(4)],True)
        for act in actions:
            self.assertEqual(len(act.trace["choices"]),112)
            self.assertLessEqual(act.logp,0)
        self.assertTrue(r.layout_digest(model)==base)
        rows = [dict(area=j+1,arrivals=20,failed=False) for j in range(4)]*4
        learning = r.update(model,opt,[(list(range(4)),tape)],rows)
        r.json.dumps([learning,[a.trace for a in actions]],allow_nan=False)
        self.assertTrue(learning["accepted"])
        self.assertLessEqual(learning["kl"],.25)
        self.assertTrue(all(v>0 for v in learning["movement"].values()))
        self.assertTrue(all(v>0 for v in learning["grad"].values()))
        with TemporaryDirectory(dir=r.ROOT) as directory:
            p = Path(directory)/"fixture.pt"
            digest = r.checkpoint(p,model,opt,"cold1",1)
            copy,other = r.restore(cat,routes,p,digest,"cold1",1)
            self.assertEqual(len(other.state),len(opt.state))
            a = model.act(obs,8,f,[146])
            b = copy.act(obs,8,f,[146])
            self.assertEqual(a.logp,b.logp)
            self.assertEqual(a.trace,b.trace)
            np.testing.assert_array_equal(a.action,b.action)
            with self.assertRaises(ValueError):
                r.restore(cat,routes,p,"bad","cold1",1)

    def test_interface(self):
        # Synthetic trajectory. One branch stops immediately, another reaches clearance.
        class Fake:
            def __init__(self,dll,seed,*args,**kwargs):
                self.s = seed
                self.i = 0
            def __enter__(self):
                return self
            def __exit__(self,*args):
                return None
            def observe(self):
                return np.zeros(13160),min(24,self.i*8)
            def resources(self):
                return np.ones(157)

        class Agent:
            def draw(self,states,keys,record):
                return [SimpleNamespace(action=np.ones((22,32),np.uint8),logp=0.,trace={})
                        for _ in states],None

        def step(env,act,i,last):
            self.assertEqual(i,env.i)
            env.i += 1
            t = 4000 if env.s==1 else min((i+1)*7200,168*7200+1)
            n = 10*min(i+1,168)
            done = i==168
            pending = 0 if done else 2
            a = dict(time=t,arrived=n,completed=n-pending,pending=pending,
                     delay=n-pending,age=pending,done=done)
            b = dict(time=t,area=n,pending=pending,reason=2 if env.s==1 else 0)
            return dict(report=a,risk=b,fingerprint=1,packed=r.packed(act.action))

        calls = []
        with mock.patch.object(r,"Environment",Fake),mock.patch.object(r,"advance",step),ThreadPoolExecutor(2) as pool:
            rows,_,_ = r.rollout(None,pool,Agent(),[1,2],1,168,146,calls.append,lambda:None)
        self.assertEqual(sum(calls),170)
        self.assertEqual([t["status"] for t in rows],["risk","settled"])
        self.assertEqual(rows[1]["delay"],1)

    def test_paired_fail(self):
        a = dict(stamp="x",fingerprint=1,report=dict(time=7200,arrived=88))
        with self.assertRaises(AssertionError):
            r.pairing([(1,[a]),(1,[dict(a,fingerprint=2)])])

    def test_orchestration_resume_export(self):
        if not r.ENGINE.exists():
            self.skipTest("requires REBUILD146 input package")
        devices = r.setup()

        def fake(dll,pool,model,seeds,n,horizon,stream,reserve,deadline,**kwargs):
            reserve(len(seeds)*n)
            result = []
            for s in seeds:
                for i in range(n):
                    step = dict(stamp="x",report=dict(time=7200,arrived=100),fingerprint=s)
                    result.append(dict(steps=[step],seed=s,rep=i,arrivals=100,area=20.,failed=0,
                        sum_s=.2,severe=False,peak_pending=2,delay=.2,
                        status="settled" if horizon==168 else "window"))
            return result,[],0.

        def fake_update(*args):
            return dict(accepted=False,grad={},reward=[0.]*16)

        with TemporaryDirectory(dir=r.ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(r,"ROOT",Path(tmp)),mock.patch.object(r,"MANIFEST",Path(tmp)/"manifest.json"), \
                mock.patch.dict(r.C,max_batches=3),mock.patch.object(r,"rollout",fake), \
                mock.patch.object(r,"update",fake_update):
            e = r.Experiment(devices,None,False)
            e.start_weights()
            e.unit("dev","cold1",0)
            restored = r.Experiment(devices,None,True)
            restored.execute()
            self.assertEqual(restored.meta["attempts"],9)
            self.assertEqual(restored.meta["plan"]["batches"],3)
            self.assertEqual(restored.meta["state"],"done")
            self.assertEqual(len(restored.meta["results"]),3*(4+3+2)+1)
            with self.assertRaises(RuntimeError):
                r.Experiment(devices,None,True)
            r.export()
            self.assertEqual(len(list(Path(tmp).glob("*.zip"))),1)
