"""Synthetic tests only. No real engine, checkpoint or registered seed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training import assess178 as a


class FakeWorld:
    def __init__(self, dll, seed, periods):
        self.n = 0
        self.periods = periods
        self.seed = seed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def observe(self):
        return dict(carry=np.zeros((22,136,4)))

    def fingerprint(self):
        return (2**63+17+self.n, 3, 4, 5)

    def step(self, x):
        self.n += 1
        done = self.n == self.periods
        dwell = np.zeros(3024)
        dwell[0] = 3
        dwell[704] = 2
        dwell[2992] = 1
        boundary = dwell.copy()
        if done:
            dwell[0] += 9
        return dict(tail=9 if done else 0, cost=float(dwell.sum()), dwell=dwell,
                    boundary_dwell=boundary, od=np.zeros((22,32,32)),
                    completed_stage=np.zeros((22,32)), bins=np.zeros((8,136)),
                    feedback=np.zeros(3296),served=np.zeros((22,136)),
                    pending=0 if done else 1, arrived=self.seed*self.n,
                    completed=self.seed*self.n-(0 if done else 1), boundary_pending=2,
                    done=done, delay=6*self.n+(9 if done else 0))


class FakePolicy:
    def __init__(self):
        self.draws=[]

    def draw(self, state, seed, prev):
        assert not torch.is_grad_enabled()
        self.draws.append((seed, prev))
        return dict(x=np.eye(22,32,dtype=np.uint8),actions=np.r_[np.arange(22)*33,704],
                    logp=np.full(23,-10.),z=np.array([1.,-1.]),logz=-1.)


class Assessment(unittest.TestCase):
    def setUp(self):
        a.ROOT.mkdir(exist_ok=True,parents=True)
        self.tmp = tempfile.TemporaryDirectory(dir=a.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    @patch.object(a,'World',FakeWorld)
    def test_settlement_previous_input_and_pairing(self):
        panels = {}
        for k in [0,11]:
            group=[]
            for seed in [7,31]:
                actor=FakePolicy()
                e=a._rollout(self.dir,None,actor,k,seed,2,float('inf'))
                self.assertIsNone(actor.draws[0][1])
                self.assertEqual(actor.draws[1][1]['pending'],1)
                self.assertEqual(e['request_s'],21)
                self.assertEqual(e['cpu_s'],15)
                self.assertEqual(e['peak_pending'],2)
                self.assertEqual(e['tail_s'],9)
                self.assertEqual(e['pending'],0)
                self.assertEqual(e['periods'],2)
                with np.load(self.dir/f'step_{k:04d}_seed_{seed}_t000.npz') as trace:
                    self.assertEqual(int(trace['fingerprint'][0]),2**63+18)
                    np.testing.assert_array_equal(trace['actions'][:-1],np.flatnonzero(trace['x']))
                group.append(e)
            panels[k]=group
        out=a._compare(self.dir,self.dir,panels[0],panels[11])
        self.assertEqual(out['delta_s'],0.)
        self.assertAlmostEqual(out['after']['mean_s'],42/76)
        self.assertEqual(out['ties'],2)
        path=self.dir/panels[0][0]['log']
        lines=path.read_text('utf8').splitlines()
        row=json.loads(lines[0])
        row['input_hash']+=1
        lines[0]=json.dumps(row)
        path.write_text('\n'.join(lines)+'\n','utf8')
        with self.assertRaises(RuntimeError):
            a._compare(self.dir,self.dir,panels[0],panels[11])

    def test_no_partial_statistics(self):
        e=a._rollout(self.dir,None,None,0,22,2,-1)
        self.assertFalse(e['complete'])
        with self.assertRaises(ValueError):
            a._aggregate([e])

    def test_bad_trace(self):
        p=FakePolicy()
        with torch.no_grad():
            action=p.draw(None,42,None)
        action['actions'][0]=1
        with self.assertRaises(RuntimeError):
            a._check_action(action)
