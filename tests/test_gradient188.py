"""Exact, in-memory audit of the finite horizon REBUILD188 estimator.

Run: python -B -m unittest tests.test_gradient188 -v
No optimization, files, training checkpoints or native scenarios are used.
"""
from contextlib import nullcontext
from itertools import product
from pathlib import PurePath
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch

from training import run188 as run


THETA = np.array([.41, -.88, .61])
ARRIVALS = (2, 3, 1)
AGE = 1.75
N = 1 + sum(ARRIVALS)


def features(t, q):
    return np.array([1., float(q), float(t-1)])


def probability(t, q, theta=THETA):
    return 1./(1.+np.exp(-features(t,q)@theta))


def record(t, q, a):
    """Two-resource toy ledger. Action changes which jobs survive to t+1."""
    next_q = 1-a
    cpu = (q+ARRIVALS[t])*(.3+.2*t+.55*q+.25*a)
    link = .2*(1+a)*(1+t)+.5*q*next_q
    tail = 3.2*next_q if t==2 else 0.
    dwell = np.array([cpu+tail,link])
    y = dict(cost=dwell.sum(), dwell=dwell, tail=tail, windows=np.array([ARRIVALS[t]]),
             boundary_pending=next_q, done=t==2)
    return dict(s=(t,q), prev=q, action=dict(x=np.array([a])), y=y)


def exact(theta):
    """Direct expectation over all eight distinct main trajectories."""
    objective = 0.
    mass = 0.
    gradient = np.zeros((3,3))
    for actions in product((0,1),repeat=3):
        q, p, c = 1, 1., AGE
        scores = []
        for t,a in enumerate(actions):
            pi = probability(t,q,theta)
            p *= pi if a else 1.-pi
            c += record(t,q,a)['y']['cost']
            scores.append(features(t,q)*(a-pi))
            q = 1-a
        mass += p
        objective += p*c/N
        gradient += p*c/N*np.stack(scores)
    np.testing.assert_allclose(mass,1.,rtol=0,atol=1.e-14)
    return objective,gradient


def partitions(t):
    # Shared U_t is split at all possible action thresholds. Integrating on
    # these intervals is exact even when branches have different backlogs.
    marks = sorted([0.,probability(t,0),probability(t,1),1.])
    return [((a+b)*.5,b-a) for a,b in zip(marks,marks[1:])]


def cluster(uniform, redraw):
    main = []
    paths = [main]
    p = 1.
    q = 1
    for t,u in enumerate(uniform):
        pi = probability(t,q)
        a = int(u<pi)
        alt = redraw[t]
        p *= pi if alt else 1.-pi
        h = main.copy()
        h.append(record(t,q,alt))
        other = 1-alt
        for j in range(t+1,3):
            # Rerun the stochastic policy, with the same innovation but
            # evaluated at the alternate branch's actual pre-action state.
            b = int(uniform[j]<probability(j,other))
            h.append(record(j,other,b))
            other = 1-b
        paths.append(h)
        main.append(record(t,q,a))
        q = 1-a
    for h in paths:
        h[-1]['y']['delay'] = 20.+AGE+sum(r['y']['cost'] for r in h)
    return paths,p


class ExtraActions:
    def draw(self,s,seed,prev,*,categorical_seed):
        assert prev==s[1]
        self.calls.append((seed,categorical_seed))
        return dict(x=np.array([next(self.draws)]))


def proxy(t,q,a):
    # A deliberately inaccurate, frozen, action-dependent prediction in ms
    # per new request. It lacks the subsequent cost and terminal settlement.
    return np.array([350.+(1+t)*2100.*a, 500.+(2+q)*450.*(1.-a)])


def frozen(s,prev,x):
    assert not torch.is_grad_enabled()
    t,q = s
    return torch.from_numpy(np.log1p(np.stack([proxy(t,q,a) for a in x[:,0]])))


class Gradient188(unittest.TestCase):
    def test_exact_shared_sample_control(self):
        self.assertEqual(run.DRAWS,6)
        cost,ref = exact(THETA)
        h = 1.e-5
        fd = np.array([(exact(THETA+h*e)[0]-exact(THETA-h*e)[0])/(2*h) for e in np.eye(3)])
        np.testing.assert_allclose(fd,ref.sum(0),atol=2.e-9,rtol=0)
        # Invoke the real matched() and coefficients() without instantiating
        # a trainable actor or taking an optimizer step.
        trial = SimpleNamespace(seed=188052,k=2,net=ExtraActions(),critic=frozen)
        plain,corrected,missing,biased = np.zeros((4,3,3))
        mass = np.zeros(3)
        means = np.zeros(4)
        clusters = calls = diverged = 0
        moments = {}
        for pieces in product(*(partitions(t) for t in range(3))):
            uniforms,lengths = zip(*pieces)
            for redraw in product((0,1),repeat=3):
                paths, conditional = cluster(uniforms,redraw)
                clusters += 1
                w = np.prod(lengths)*conditional
                means += w*np.array([(p[-1]['y']['delay']-20.)/N for p in paths])
                for t in range(3):
                    alt = paths[t+1]
                    main = paths[0]
                    for k in range(t):
                        self.assertIs(main[k],alt[k])
                    if any(main[k]['action']['x'][0]!=alt[k]['action']['x'][0]
                           for k in range(t+1,3)):
                        diverged += 1
                    state = main[t]['s']
                    q = state[1]
                    self.assertEqual(alt[t]['s'], state)
                    pi = probability(t,q)
                    delta = (main[-1]['y']['delay']-alt[-1]['y']['delay'])/N
                    pair = tuple(int(x[t]['action']['x'][0]) for x in (main,alt))
                    plain[t] += w*.5*(pair[0]-pair[1])*delta*features(t,q)
                    for extra in product((0,1),repeat=4):
                        k = sum(extra)
                        prob = w*pi**k*(1.-pi)**(4-k)
                        trial.net.draws = iter(extra)
                        trial.net.calls = []
                        _,_,actions,c,d = run.Trial.matched(trial,paths,t,N)
                        calls += 1
                        self.assertEqual(len(set(trial.net.calls)),4)
                        self.assertIs(actions[0],main[t]['action'])
                        self.assertIs(actions[1],alt[t]['action'])
                        self.assertAlmostEqual(d['gap'],delta,places=12)
                        self.assertAlmostEqual(float(sum(c)),0.,places=12)
                        a = pair+extra
                        key = (state,a)
                        if key not in moments:
                            pred = np.array([proxy(t,q,j).sum() for j in a])*ARRIVALS[t]/(1000.*N)
                            scores = (np.array(a)-pi)[:,None]*features(t,q)
                            moments[key] = (pred,scores)
                        pred,scores = moments[key]
                        self.assertLess(np.max(np.abs(np.array(d['model'])-pred)),1.e-12)
                        self.assertAlmostEqual(d['predicted'],pred[0]-pred[1],places=12)
                        corrected[t] += prob*(c@scores)
                        residual = .5*(delta-pred[0]+pred[1])*(scores[0]-scores[1])
                        missing[t] += prob*residual
                        biased[t] += prob*(residual+(pred-pred.mean())@scores/6.)
                        mass[t] += prob
        self.assertEqual((clusters,calls),(216,10368))
        self.assertGreater(diverged,0)
        np.testing.assert_allclose(mass,1.,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(means,cost,rtol=0,atol=1.e-12)
        for g in (plain,corrected):
            np.testing.assert_allclose(g,ref,rtol=0,atol=1.e-12)
        # Negative controls. Omitting the correction, or dividing a centered
        # six-sample covariance by 6 rather than 5, must both fail.
        self.assertGreater(abs(missing-ref).max(),1.e-3)
        self.assertGreater(abs(biased-ref).max(),1.e-3)
        print('clusters',clusters,'support terms',calls,'divergent suffixes',diverged,
              'objective',cost,'gradient',ref.sum(0).tolist(),
              'max errors plain, corrected, fd, missing, wrong denominator',
              max(abs(plain-ref).ravel()),max(abs(corrected-ref).ravel()),
              max(abs(fd-ref.sum(0))),max(abs(missing-ref).ravel()),max(abs(biased-ref).ravel()))

    def test_warm_cohort_and_unique_accounting(self):
        # No file I/O. Isolate the real reporting code from physical simulation
        # and the optimizer. Four paths share three records across prefixes.
        paths,_ = cluster([.9,.1,.95],(1,0,1))
        distinct = {id(r):r for group in paths for r in group}
        for r in distinct.values():
            r['s'] = dict(valid=np.ones(24,bool))
            r['action']['x'] = r['action']['x'].reshape(1,1)
            r['action']['forced'] = False
        src = dict(age=AGE,pending=1,delay=20.)
        audit = dict(start_metrics=src,arrivals=4*sum(ARRIVALS),extra=1,scored_steps=9)
        expected = np.array([AGE+sum(v['y']['cost'] for v in p) for p in paths])/N
        items = run.unique_records(paths)
        self.assertEqual(len(items),9)
        self.assertEqual({id(r) for r in items},{id(r) for p in paths for r in p})
        # Deliberately mark a triply shared record to check event counts.
        paths[0][0]['y']['boundary_pending'] = 10001
        logical = sum(v['y']['cost'] for p in paths for v in p)
        def learn(got,n):
            self.assertIs(got,paths)
            self.assertEqual(n,N)
            return {}
        trial = SimpleNamespace(k=1,net=None,learn=learn,checkpoint=lambda directory:'no_disk')
        with patch.object(run,'rollout',return_value=(paths, None, None, audit)), \
                patch.object(run,'archive',return_value=dict(request_s=logical)):
            row,_,_ = run.iterate(trial,None,PurePath('.'),SimpleNamespace(seed=188052),
                                  nullcontext(),object(),world=None)
        self.assertEqual(row['scored'],9)
        self.assertEqual(row['length'],9)
        self.assertEqual(row['extra'],1)
        self.assertEqual(row['pending_10k'],1)
        self.assertEqual(row['arrivals'],4*N)
        self.assertEqual(row['inherited_age_s'],4*AGE)
        np.testing.assert_allclose(row['individual'],expected,rtol=0,atol=1.e-12)
        self.assertAlmostEqual(row['reward'],-expected.mean())
        self.assertAlmostEqual(row['main_s'],expected[0])


if __name__ == '__main__':
    unittest.main()
