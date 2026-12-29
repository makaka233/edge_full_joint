"""Deterministic branch accounting and coupling checks. No native simulation."""
import unittest
import numpy as np

from training.branches188 import rollout


class FakeWorld:
    """Tiny ledger. Nonterminal frames leave exactly one live request."""
    def __init__(self, fault=None):
        self.fault = fault
        self.copies = [self]
        self.calls = []
        self.events = ()
        self.closed = False
        self.m = dict(t=0, periods=6, pending=0, age=0., delay=0., area=0., arrived=0,
                      completed=0, done=False)

    def fork(self, periods=None):
        other = object.__new__(type(self))
        other.__dict__ = self.__dict__.copy()
        other.m = self.m.copy()
        if periods is not None:
            assert self.m['t'] < periods <= self.m['periods']
            other.m['periods'] = periods
        self.copies.append(other)
        return other

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def metrics(self):
        return self.m.copy()

    def fingerprint(self):
        return np.array([100+self.m['t'], self.m['arrived'], sum(self.events),
                         self.m['completed']], dtype=np.uint64)

    def observe(self):
        assert not self.closed and not self.m['done']
        return dict(t=self.m['t'], previous=np.array(self.events), contract=np.arange(32),
                    nodes=np.full((32, 3), 100.), stages=np.ones((22, 8)))

    def step(self, x):
        assert not self.closed and not self.m['done']
        t = self.m['t']
        site = int(x[0].argmax())
        self.events += (site,)
        n = self.m['arrived'] + 10+t
        done = self.m['periods'] == t+1
        age = 0. if done else 1.
        tail = 4. if done else 0.
        dwell = 20.+site+t
        area = self.m['area']+dwell+tail
        self.m.update(t=t+1, pending=int(not done), age=age, area=area, delay=area-age,
                      arrived=n, completed=n-int(not done), done=done)
        self.calls.append((t, self, done, x))
        ordinary = np.array([dwell])
        y = dict(**self.m, boundary_pending=1, tail=tail, dwell=ordinary+tail,
                 boundary_dwell=ordinary, cost=dwell+tail, windows=np.array([10+t]),
                 contract=np.arange(32), supply=np.arange(32)+t,
                 throttled_s=np.ones(32), rate_changes=np.zeros(32))
        for key in ('od','served','interference','columns','bins','feedback','queue','completed_stage'):
            y[key] = ordinary.copy()
        if self.fault == 'source' and self is self.copies[2]:
            y['windows'] += 1
        if self.fault == 'carry' and t == 2 and not done:
            y['od'] += 1
        if self.fault == 'cost' and done:
            y['cost'] += 2
        return y


class FakeActor:
    def __init__(self, bad=False):
        self.bad = bad
        self.calls = []

    def draw(self, s, seed, prev, *, sign, categorical_seed, cache_physical):
        assert sign == 1 and cache_physical
        self.calls.append((s, seed, prev, categorical_seed))
        # Later actions must be redrawn from their own trajectory, never copied.
        last = int(s['previous'][-1]) if s['previous'].size else 0
        site = (last+seed+categorical_seed) % 32
        x = np.zeros((22, 32), dtype=np.uint8)
        x[:, site] = 1
        if self.bad:
            x[5] = 0
        a = np.r_[np.flatnonzero(x), 704]
        return dict(x=x, actions=a, logp=np.zeros(len(a)), z=np.empty(0), logz=0.)


def run(net, live, prev=None, carrier=3, step=1):
    block = dict(start=live.m['t'], limit=6, h=3, carrier=carrier)
    return rollout(net, live, prev, experiment=188, seed=188001, step=step, block=block)


class BranchTest(unittest.TestCase):
    def check_paths(self, tracks, step, prev):
        main = tracks[0]
        self.assertEqual([len(h) for h in tracks], [3]*4)
        self.assertEqual(len({id(r) for h in tracks for r in h}), 9)
        for lane, h in enumerate(tracks):
            for t, r in enumerate(h):
                self.assertEqual(r is main[t], lane == 0 or t < lane-1)
                self.assertIs(r['prev'], h[t-1]['y'] if t else prev)
                branch = lane if t == lane-1 else 0
                expected = tuple(int(np.random.SeedSequence([188, 188001, role, step, t, branch])
                                     .generate_state(1)[0]) for role in (3, 4))
                self.assertEqual((r['seed'], r['category']), expected)
                self.assertEqual(r['sign'], 1)
                self.assertEqual(r['y']['done'], t == 2)
                before = r['s']['previous']
                if t:
                    self.assertEqual(before[-1], h[t-1]['action']['x'][0].argmax())
                if lane and t == lane-1:
                    np.testing.assert_array_equal(before, main[t]['s']['previous'])
                    self.assertIs(r['prev'], main[t]['prev'])
                if lane and t > lane-1:
                    self.assertIsNot(r['action'], main[t]['action'])
        # In this controlled example the first redraw changes the next state
        # and the next action even though later random keys are identical.
        self.assertFalse(np.array_equal(main[1]['s']['previous'], tracks[1][1]['s']['previous']))
        self.assertFalse(np.array_equal(main[1]['action']['x'], tracks[1][1]['action']['x']))

    def test_cold_then_warm(self):
        w, net = FakeWorld(), FakeActor()
        tracks, child, carry, audit = run(net, w)
        self.check_paths(tracks, 1, None)
        self.assertEqual((len(net.calls), len(w.calls)), (9, 10))
        self.assertEqual([sum(k==t for k, *_ in w.calls) for t in range(3)], [2, 3, 5])
        self.assertEqual(audit['carrier'], 0)
        self.assertEqual(audit['extra'], 1)
        self.assertEqual(audit['scored_steps'], 9)
        self.assertEqual(audit['arrivals'], 4*33)
        self.assertEqual(audit['conservation_max'], 0.)
        self.assertEqual(child.m['pending'], 1)
        self.assertFalse(child.m['done'])
        self.assertEqual(w.m['t'], 0)
        self.assertEqual(child.events, tuple(r['action']['x'][0].argmax() for r in tracks[0]))
        self.assertEqual(child.m['area'], tracks[0][-1]['y']['area']-4.)
        self.assertEqual(sum(done for _,_,done,_ in w.calls), 4)
        self.assertTrue(all(z.closed for z in w.copies if z is not child and z is not w))
        self.assertIs(next(x for _,z,_,x in w.calls if z is child), tracks[0][-1]['action']['x'])
        self.assertTrue(all(any(x is r['action']['x'] for *_,x in w.calls)
                            for h in tracks for r in h))
        self.assertNotIn('tail', carry)
        second, last, prev, info = run(net, child, carry, carrier=None, step=2)
        self.check_paths(second, 2, carry)
        self.assertEqual((last, prev), (None, None))
        self.assertEqual((len(net.calls), len(w.calls)), (18, 19))
        self.assertEqual((info['extra'], info['arrivals']), (0, 4*42))
        self.assertEqual(info['start_metrics']['age'], 1.)
        self.assertEqual(info['conservation_max'], 0.)
        self.assertTrue(all(z.closed for z in w.copies if z is not child and z is not w))
        for h in second:
            self.assertEqual(h[-1]['y']['completed']-child.m['completed'], 43)
            self.assertEqual(h[-1]['y']['delay']-child.m['delay'], 1.+sum(r['y']['cost'] for r in h))

    def test_reject_invalid_actions_and_mismatched_physics(self):
        for fault in ('source', 'carry', 'cost', 'action'):
            with self.subTest(fault=fault):
                world = FakeWorld(fault)
                with self.assertRaises((RuntimeError, ArithmeticError, AssertionError)):
                    run(FakeActor(fault=='action'), world)
                self.assertTrue(all(w.closed for w in world.copies[1:]))
                self.assertFalse(world.closed)
                if fault=='action':
                    self.assertEqual(len(world.calls), 0)


if __name__ == '__main__':
    unittest.main()
