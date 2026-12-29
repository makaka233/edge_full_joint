"""REBUILD185 policy checks. No step, optimizer update, or external arrival.

Run from the project root with python -B -m unittest tests.test_rebuild185_policy -v.
"""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from agents.policy185 import Actor, Reach
from simulation.build185 import sha
from training.flow185 import ROOT, World, engine


S, N, END = 22, 32, 704
HEADS = ('location', 'stage', 'repeat', 'host_count', 'chain_path',
         'stop', 'host_identity', 'stage_prefix', 'stop_prefix')


def prob(logits, allowed):
    p = np.zeros_like(logits)
    if np.any(allowed):
        a = logits[allowed]
        p[allowed] = np.exp(a-a.max())
        p /= p.sum()
    return p


def exhaustive_support():
    # Small exact witness independent of the branch-and-bound feasibility test.
    size = np.array([[2, 1], [1, 2], [2, 2]])
    capacity = np.array([[2, 2], [3, 3], [2, 1]])
    all_x = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3)
    feasible = all_x[((all_x.transpose(0, 2, 1) @ size) <= capacity).all((1, 2))]
    complete = feasible[feasible.any(2).all(1)]
    mask = Reach(size, capacity)
    for x in feasible:
        extensions = complete[(complete >= x).all((1, 2))]
        np.testing.assert_array_equal(mask.allowed(x), extensions.any(0) & (x == 0))
    return dict(binary=512, capacity_feasible=len(feasible), complete=len(complete))


def independent_law(s, outputs, a, seed=None, category=None, sign=1):
    """Calculate the law directly as stop hazard times conditional distributions.

    Accumulate each old (stage, node) contribution individually. Neither the
    sampler's expression nor score's batched prefix tensors are called here.
    """
    loc, stage, repeat, host, route, stop, cross, margin, halt = outputs
    reach = Reach(s['stages'], s['nodes'])
    business = s['stages'][:, 0]
    noise = None
    if seed is not None:
        rng = np.random.default_rng([seed, category, int(sign < 0)])
        noise = rng.gumbel(size=(705, S+1+N))
    x = np.zeros((S, N), dtype=bool)
    history, logs = [], []
    actions = a['actions']
    assert actions[-1] == END and np.all((actions[:-1] >= 0) & (actions[:-1] < END))
    for t, action in enumerate(actions):
        i, j = divmod(int(action), N)
        allowed = reach.allowed(x)
        legal = allowed.any(1)
        covered = x.any(1).all()
        np.testing.assert_array_equal(a['stage_masks'][t], np.r_[legal, covered])
        assert a['choices'][t] == allowed.sum() + int(covered)
        v = stage.copy()
        extra = 0.
        for u, n in history:
            v[u] += repeat[u] + margin[u, n]
            extra += halt[u, n]
        hazard = 1. / (1. + np.exp(-stop[0]-extra/max(1, t))) if covered else 0.
        if not legal.any():
            assert covered
            hazard = 1.
        first = np.r_[(1.-hazard)*prob(v, legal), hazard]
        assert abs(first.sum()-1.) < 1.e-12 and first[i] > 0
        if noise is not None:
            with np.errstate(divide='ignore'):
                assert i == int(np.argmax(np.log(first) + noise[t, :S+1]))
        if i == S:
            logs.append(np.log(hazard))
            assert bool(a['forced']) == (not legal.any())
            break
        np.testing.assert_array_equal(allowed[i], a['node_masks'][t])
        b = loc[i].copy()
        for u, n in history:
            b[n] += host[i, n] + cross[i, u, n]
            if business[u] == business[i]:
                if u == i-1:
                    b += route[i, n, :]
                if u == i+1:
                    b += route[u, :, n]
        second = prob(b, allowed[i])
        assert abs(second.sum()-1.) < 1.e-12 and second[j] > 0 and not x[i, j]
        if noise is not None:
            with np.errstate(divide='ignore'):
                assert j == int(np.argmax(np.log(second) + noise[t, S+1:]))
        logs.append(np.log(first[i])+np.log(second[j]))
        x[i, j] = True
        history.append((i, j))
    np.testing.assert_array_equal(x, a['x'])
    assert x.any(1).all() and (x.T @ s['stages'][:, -2:] <= s['nodes'][:, -2:]).all()
    return np.asarray(logs)


def longest_extension(net, s, a):
    # Exercise the singular all-stages-masked STOP branch on a legal path.
    # This deterministic path is a probability test, not a behavioral sample.
    x = a['x'].copy()
    path = list(a['actions'][:-1])
    mask = Reach(s['stages'], s['nodes'])
    while True:
        opts = np.flatnonzero(mask.allowed(x))
        if not len(opts):
            break
        x.flat[opts[0]] = 1
        path.append(int(opts[0]))
    return net.draw(s, 0, record=dict(x=x, actions=np.array(path+[END])))


def check_derivatives(net, s, a, path_id):
    # Compare gradients of score() to central differences of the independent
    # sequential draw(record=...) likelihood, holding all choices fixed.
    rng = np.random.default_rng(185500+path_id)
    weights = np.ones(len(a['actions'])) if not path_id else rng.choice([-1., 1.], len(a['actions']))
    outputs = []

    def capture(module, args, result):
        outputs.extend(result)
        for z in result:
            if z.requires_grad:
                z.retain_grad()

    net.zero_grad(set_to_none=True)
    handle = net.register_forward_hook(capture)
    try:
        law = net.score(s, None, a)
    finally:
        handle.remove()
    (law*torch.from_numpy(weights)).sum().backward()

    def evaluate():
        return float(weights @ net.draw(s, 0, record=a)['logp'])

    stats = []

    def check(name, numeric, analytic, tol):
        error = abs(numeric-analytic)
        if not np.isfinite(error) or error > tol*(1.+abs(analytic)):
            raise AssertionError((net.variant, path_id, name, numeric, analytic, error))
        stats.append(dict(name=name, central=numeric, autograd=analytic, absolute_error=error))

    with torch.no_grad():
        # Each output includes only its own channel, e.g. prefix STOP is
        # checked independently of base STOP. These channels are float64.
        for idx, z in enumerate(outputs):
            if not z.requires_grad:
                continue
            assert z.grad is not None and torch.isfinite(z.grad).all(), HEADS[idx]
            if not z.grad.any():
                continue
            component = int(z.grad.abs().argmax())
            eps = 1.e-5
            values = []
            for h in (eps, -eps):
                def perturb(module, args, result):
                    tmp = list(result)
                    y = result[idx].contiguous().clone()
                    y.view(-1)[component] += h
                    tmp[idx] = y
                    return tuple(tmp)
                hook = net.register_forward_hook(perturb)
                try:
                    values.append(evaluate())
                finally:
                    hook.remove()
            check('head.'+HEADS[idx], (values[0]-values[1])/(2*eps),
                  float(z.grad.reshape(-1)[component]), 2.e-6)

        # All active parameter tensors. One coordinate per tensor on path
        # zero; dense random directions on path one. Use actual float32
        # displacements, since the requested perturbations are rounded.
        inactive = []
        for name, p in net.named_parameters():
            if not p.requires_grad:
                assert p.grad is None
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            g = p.grad.double()
            if not g.any():
                inactive.append(name)
                continue
            old = p.clone()
            if not path_id:
                d = torch.zeros_like(p)
                d.view(-1)[int(g.abs().argmax())] = 1.
            else:
                d = torch.tensor(rng.choice([-1., 1.], size=tuple(p.shape)), dtype=p.dtype)
                d /= max(1., p.numel()**.5)
            eps = .001
            plus, minus = old+eps*d, old-eps*d
            try:
                p.copy_(plus)
                hi = evaluate()
                p.copy_(minus)
                lo = evaluate()
            finally:
                p.copy_(old)
            slope = (g*(plus.double()-minus.double())).sum()/(2*eps)
            check('parameter.'+name, (hi-lo)/(2*eps), float(slope), 1.e-3)
    return dict(path_id=path_id, length=len(weights), inactive=inactive, checks=stats)


class PolicyChecks(unittest.TestCase):
    def test_actions_and_gradients(self):
        torch.set_num_threads(1)
        dll = engine()
        with World(dll, 185076, 3) as w:
            s = w.observe()
            self.assertEqual(w.metrics()['arrived'], 0)
        report = dict(support=exhaustive_support(), engine=Path(dll).name, state_seed=185076,
                      source={str(p):sha(p) for p in (Path('agents/policy185.py'), Path('agents/reach178.py'),
                                                     Path('training/flow185.py'), Path(__file__))}, variants={})
        hidden = dict(s, factor=s['factor']*13.+.625, carry=s['carry'].copy())
        hidden['carry'][:, :, 1::2] = 1000.
        for kind in ('graph', 'pair', 'blind'):
            torch.manual_seed(185700)
            net = Actor(kind)
            with torch.no_grad():
                forward = net(s, None)
                torch.testing.assert_close(forward, net(hidden, None), atol=0, rtol=0)
                params = [v.numpy() for v in forward]
            sampled, errors, independent = [], [], []
            for k in range(12):
                seed, category, sign = 185800+k, k%3+1, 1-2*(k%2)
                a = net.draw(s, seed, categorical_seed=category, sign=sign)
                twin = net.draw(hidden, seed, categorical_seed=category, sign=sign)
                replay = net.draw(s, 0, record=a)
                for field in ('x', 'actions', 'logp', 'entropy', 'stage_masks', 'node_masks'):
                    np.testing.assert_array_equal(a[field], twin[field])
                    np.testing.assert_array_equal(a[field], replay[field])
                check = independent_law(s, params, a, seed, category, sign)
                independent.append(float(np.abs(check-a['logp']).max()))
                with torch.no_grad():
                    score = net.score(s, None, a)
                    torch.testing.assert_close(score, net.score(hidden, None, a), rtol=0, atol=0)
                    errors.append(float(np.abs(score.numpy()-a['logp']).max()))
                sampled.append(a)
            self.assertLessEqual(max(errors+independent), 1.e-7)
            self.assertGreater(len({a['x'].tobytes() for a in sampled}), 1)
            free = next(a for a in sampled if not a['forced'])
            forced = longest_extension(net, s, free)
            self.assertTrue(forced['forced'])
            self.assertEqual(forced['logp'][-1], 0.)
            np.testing.assert_allclose(independent_law(s, params, forced), forced['logp'], rtol=0, atol=1.e-7)
            with torch.no_grad():
                np.testing.assert_allclose(net.score(s, None, forced).numpy(), forced['logp'], rtol=0, atol=1.e-7)
            differences = [check_derivatives(net, s, a, j) for j, a in enumerate((free, forced))]
            checks = [d for path in differences for d in path['checks']]
            names = {d['name'] for d in checks}
            expected = HEADS if kind != 'pair' else ('location', 'repeat', 'stop')
            self.assertFalse({'head.'+n for n in expected}-names)
            report['variants'][kind] = dict(
                sampled=len(sampled), legal=len(sampled), decisions=sum(len(a['actions']) for a in sampled),
                distinct=len({a['x'].tobytes() for a in sampled}), forced_count=sum(bool(a['forced']) for a in sampled),
                replay_max_error=max(errors), independent_max_error=max(independent), hidden_invariant=True,
                derivatives=differences, max_derivative_error=max(d['absolute_error'] for d in checks))
        out = ROOT/'actions'
        out.mkdir(exist_ok=True, parents=True)
        (out/'check.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    unittest.main()
