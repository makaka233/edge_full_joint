"""Independent checks of the REBUILD187 ordered deployment distribution.

python -B -m unittest tests.test_rebuild187_policy -v
No request rollout or training. The history probe is a synthetic tensor test.
"""
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from agents.policy187 import Actor, Reach, attributes, observation
from simulation.build187 import sha
from simulation.catalog187 import table187
from training.flow187 import ROOT, World, engine


HEAD = ('site', 'stage', 'repeat', 'density', 'path', 'stop', 'cohost',
        'stage_prefix', 'stop_prefix', 'extent')
S, N, STOP = 22, 32, 704


def support_check():
    size = np.array([[2, 1], [1, 2], [2, 2]])
    cap = np.array([[2, 2], [3, 3], [2, 1]])
    all_x = np.array(list(product((0, 1), repeat=9))).reshape(-1, 3, 3)
    feasible = all_x[((all_x.transpose(0, 2, 1) @ size) <= cap).all((1, 2))]
    complete = feasible[feasible.any(2).all(1)]
    reach = Reach(size, cap)
    for x in feasible:
        continuations = complete[(complete >= x).all((1, 2))]
        np.testing.assert_array_equal(reach.allowed(x), continuations.any(0) & ~x.astype(bool))
    return dict(all=len(all_x), within_capacity=len(feasible), complete=len(complete))


def with_feedback(s, previous):
    # Distinct values for all 6144 positions. Deliberately no physical
    # interpretation or simulation of the outcome of a sampled matrix.
    rng = np.random.default_rng(187402)
    d = np.arange(6144).reshape(24, N, 8)/4096.
    carry = rng.integers(0, 9, size=(S, 136, 4)).astype(float)
    z = dict(s, history=d, valid=np.ones(24, dtype=bool), previous=previous, carry=carry)
    served, lost = rng.random((2, S, 136))*10.
    prev = dict(od=rng.integers(0, 7, size=(S, N, N)), served=served,
                interference=np.stack((lost.T, (served+lost).T), axis=2))
    raw, wire, routes = observation(z, prev, True)
    types = z['stages'][:, 0].astype(int)
    np.testing.assert_array_equal(raw[:, :, :24].numpy(), d.transpose(2, 1, 0)[types])
    np.testing.assert_array_equal(raw[:, :, 24:48].numpy(), np.ones((S, N, 24)))
    np.testing.assert_array_equal(raw[:, :, 48].numpy(), previous)
    np.testing.assert_array_equal(routes.numpy(), s['routes'])
    np.testing.assert_allclose(wire[:, :, -1].numpy(), np.broadcast_to(s['links'][:, 2]/4000., (S, 104)))
    return z, prev


def softmax(scores, valid):
    a = np.zeros_like(scores)
    v = scores[valid]
    if len(v):
        a[valid] = np.exp(v-v.max())
        a /= a.sum()
    return a


def audit_law(s, outputs, trace, rng_key=None, laws=None, errors=None):
    # Reconstruct the two draws conditionally. Average contributions are
    # accumulated one earlier addition at a time, not via score()'s einsums.
    loc, stage, repeat, host, path, stop, cross, marginal, halt, extent = outputs
    family = s['stages'][:, 0]
    reach = Reach(s['stages'], s['nodes'])
    x = np.zeros((S, N), dtype=bool)
    noise = None if rng_key is None else np.random.default_rng(rng_key).gumbel(size=(705, S+1+N))
    logp, history, stage_probs, node_probs = [], [], [], []
    actions = trace['actions']
    assert actions[-1] == STOP and ((actions[:-1]>=0) & (actions[:-1]<STOP)).all()
    for t, a in enumerate(actions):
        i, j = divmod(int(a), N)
        valid = reach.allowed(x)
        can = valid.any(1)
        covered = x.any(1).all()
        np.testing.assert_array_equal(trace['stage_masks'][t], np.r_[can, covered])
        assert trace['choices'][t] == valid.sum()+int(covered)
        k, count = x.sum(1), x.sum(0)
        logits = stage+repeat*np.log(1.+k)
        h = float(stop[0]+extent[0]*np.log(1.+t))
        for u, n in history:
            logits[u] += marginal[u, n]/k[u]
            h += halt[u, n]/t
        p = 1./(1.+np.exp(-h)) if covered else 0.
        if not can.any():
            assert covered
            p = 1.
        first = np.r_[(1.-p)*softmax(logits, can), p]
        stage_probs.append(first)
        assert first[i]>0. and abs(first.sum()-1.)<1.e-12
        if noise is not None:
            with np.errstate(divide='ignore'):
                assert i==np.argmax(np.log(first)+noise[t, :S+1])
        if i==S:
            assert trace['forced']==(not can.any())
            logp.append(np.log(first[i]))
            break
        b = loc[i]+host[i]*np.log(1.+count)
        for u, n in history:
            b[n] += cross[i, u, n]/count[n]
            if family[u]==family[i]:
                if u==i-1:
                    b += path[i, n, :]/k[u]
                if u==i+1:
                    b += path[u, :, n]/k[u]
        np.testing.assert_array_equal(trace['node_masks'][t], valid[i])
        second = softmax(b, valid[i])
        node_probs.append(second)
        assert second[j]>0. and not x[i, j] and abs(second.sum()-1.)<1.e-12
        if noise is not None:
            with np.errstate(divide='ignore'):
                assert j==np.argmax(np.log(second)+noise[t, S+1:])
        logp.append(np.log(first[i])+np.log(second[j]))
        x[i, j] = True
        history.append((i, j))
    np.testing.assert_array_equal(x, trace['x'])
    assert x.any(1).all() and (x.T @ s['stages'][:, -2:] <= s['nodes'][:, -2:]).all()
    if laws is not None:
        for channel, expected, log_law in zip(('stages', 'sites'), (stage_probs, node_probs), laws):
            assert not log_law.requires_grad
            pred = log_law.numpy()
            prob = np.array(expected)
            np.testing.assert_array_equal(np.isneginf(pred), prob==0.)
            np.testing.assert_allclose(np.exp(pred).sum(1), 1., rtol=0, atol=1.e-12)
            err = np.abs(pred[prob>0.] - np.log(prob[prob>0.]))
            assert err.max()<1.e-10
            if errors is not None:
                errors[channel+'_active'] += len(err)
                errors[channel+'_masked'] += int((prob==0).sum())
                errors[channel+'_max'] = max(errors[channel+'_max'], float(err.max()))
    return np.asarray(logp)


def contract_code(seed, t, node, mode):
    if mode in (8, 10):
        return 0. if mode==8 else 2.
    mask = (1<<64)-1
    stream = (seed+0x173a431b59a1cfdd)&mask
    stream = ((stream^(stream>>30))*0xbf58476d1ce4e5b9)&mask
    stream = ((stream^(stream>>27))*0x94d049bb133111eb)&mask
    key = stream ^ (stream>>31) ^ ((t*0x9e3779b97f4a7c15+node)&mask)
    key = ((key^(key>>30))*0xbf58476d1ce4e5b9)&mask
    key = ((key^(key>>27))*0x94d049bb133111eb)&mask
    variable = (key^(key>>31)) < 1<<(61 if mode==15 else 62)
    return (10. if mode==13 else 30.) if variable else 0.


@torch.no_grad()
def contract_probe(net, states, errors):
    # All worlds have identical requests, geometry and budgets. Only the
    # contract field differs. Keep a fixed path to compare conditional laws.
    ref = states[8]
    probe = net.draw(ref, 187470)
    base = net.score(ref, None, probe, laws=True)[1][1].exp().numpy()
    result = {}
    for mode, s in states.items():
        _, hosts = attributes(s)
        normalized = np.log1p(s['contract'])/np.log(31.)
        np.testing.assert_allclose(hosts[:, -1].numpy(), normalized, atol=1.e-7)
        out = [x.numpy() for x in net(s, None)]
        joint, laws = net.score(s, None, probe, laws=True)
        expected = audit_law(s, out, probe, laws=laws, errors=errors)
        np.testing.assert_allclose(joint.numpy(), expected, rtol=0, atol=1.e-10)
        delta = float(np.abs(laws[1].exp().numpy()-base).max())
        if mode>=13:
            assert 0<np.count_nonzero(normalized)<N and delta>1.e-9
        # Nonlinear graph path must receive contract even when its shared
        # linear coefficient is removed. This is a mechanism probe only.
        coeff = net.linear[15].clone()
        try:
            net.linear[15].zero_()
            p = net.score(s, None, probe, laws=True)[1][1].exp()
            q = net.score(ref, None, probe, laws=True)[1][1].exp()
            nonlinear = float((p-q).abs().max())
        finally:
            net.linear[15].copy_(coeff)
        if mode>=13:
            assert (nonlinear>1.e-10)==(net.variant=='graph')
        result[mode] = dict(variable_sites=int(np.count_nonzero(normalized)),
                            site_probability_gap=delta, gap_without_linear_term=nonlinear)
    return result


def forced_path(net, s, prev, trace):
    # An explicit boundary test, excluded from the statistics of sampled paths.
    x = trace['x'].copy()
    path = list(trace['actions'][:-1])
    reach = Reach(s['stages'], s['nodes'])
    while True:
        allowed = np.flatnonzero(reach.allowed(x))
        if not len(allowed):
            break
        path.append(int(allowed[0]))
        x.flat[allowed[0]] = 1
    return net.draw(s, 0, prev, record=dict(actions=np.array(path+[STOP]), x=x))


def derivatives(net, s, prev, trace, signed):
    # Differentiate the optimizer's batched score, then perturb the actual
    # sequential sampler along the same fixed trajectory. Never resample it.
    rng = np.random.default_rng(187700+int(signed))
    n = len(trace['actions'])
    weights = rng.choice([-1., 1.], n) if signed else np.ones(n)
    outputs = []

    def capture(module, args, result):
        outputs.extend(result)
        for z in result:
            if z.requires_grad:
                z.retain_grad()

    net.zero_grad(set_to_none=True)
    hook = net.register_forward_hook(capture)
    try:
        y, laws = net.score(s, prev, trace, laws=True)
        assert y.requires_grad and not any(z.requires_grad for z in laws)
    finally:
        hook.remove()
    (y*torch.from_numpy(weights)).sum().backward()
    rows = []

    def target():
        return float(weights @ net.draw(s, 0, prev, record=trace)['logp'])

    def check(name, fd, grad, tol):
        err = abs(fd-grad)
        if not np.isfinite(err) or err>tol*(1.+abs(grad)):
            raise ArithmeticError((net.variant, name, fd, grad, err))
        rows.append(dict(name=name, difference=fd, autograd=grad, absolute_error=err))

    with torch.no_grad():
        for index, z in enumerate(outputs):
            if not z.requires_grad:
                continue
            assert z.grad is not None and torch.isfinite(z.grad).all(), HEAD[index]
            if not z.grad.any():
                continue
            component = int(z.grad.abs().argmax())
            h = 1.e-5
            values = []
            for step in (h, -h):
                def perturb(module, args, result):
                    data = list(result)
                    v = data[index].contiguous().clone()
                    v.view(-1)[component] += step
                    data[index] = v
                    return tuple(data)
                handle = net.register_forward_hook(perturb)
                try:
                    values.append(target())
                finally:
                    handle.remove()
            check('channel.'+HEAD[index], (values[0]-values[1])/(2*h),
                  float(z.grad.reshape(-1)[component]), 2.e-6)

        # Float32 inputs to the network. Use the actual rounded displacement
        # of both sides, including for tiny coefficients of the linear policy.
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            old, g = p.clone(), p.grad.double()
            if name=='linear':
                directions = list(enumerate(torch.eye(p.numel(), dtype=p.dtype)))
            elif signed:
                u = torch.tensor(rng.choice([-1., 1.], size=tuple(p.shape)), dtype=p.dtype)
                directions = [('dense', u/(p.numel()**.5))]
            else:
                u = torch.zeros_like(p)
                u.view(-1)[int(g.abs().argmax())] = 1.
                directions = [('coordinate', u)]
            for label, d in directions:
                h = .001
                plus, minus = old+h*d, old-h*d
                try:
                    p.copy_(plus)
                    hi = target()
                    p.copy_(minus)
                    lo = target()
                finally:
                    p.copy_(old)
                grad = (g*(plus.double()-minus.double())).sum()/(2*h)
                check(f'parameter.{name}.{label}', (hi-lo)/(2*h), float(grad), .001)
    return rows


class PolicyTest187(unittest.TestCase):
    def test_policy(self):
        torch.set_num_threads(1)
        dll, table = engine(), table187()
        np.testing.assert_array_equal(np.ptp(table, axis=1), np.zeros(32))
        states = {}
        for mode in (8, 10, 13, 14, 15):
            with World(dll, 187052, 3, mode=mode, table=table) as world:
                s = world.observe()
                states[mode] = s
                self.assertEqual(world.metrics()['arrived'], 0)
                expected = [contract_code(187052, 0, n, mode) for n in range(N)]
                np.testing.assert_array_equal(s['contract'], expected)
                for k, v in states[8].items():
                    if k!='contract':
                        np.testing.assert_array_equal(v, s[k])
        state = states[14]
        report = dict(seed=187052, mode=14, runtime='compiler', candidates=2,
                      engine=Path(dll).name, exhaustive=support_check(), variants={},
                      source={p.name:sha(p) for p in (Path('agents/policy187.py'), Path('agents/reach178.py'),
                              Path('simulation/catalog187.py'), Path('training/flow187.py'), Path(__file__))})
        observed, _ = attributes(state)
        np.testing.assert_allclose(observed[:, 2], state['stages'][:, 3]*state['factor'][:, 0], rtol=1.e-7)
        invalid = state['factor'].copy()
        invalid[0, 31] *= 2
        with self.assertRaises(ValueError):
            attributes(dict(state, factor=invalid))
        for kind in ('graph', 'pair'):
            torch.manual_seed(187901)
            net = Actor(kind)
            errors = {c+'_'+tag:0 for c in ('stages','sites') for tag in ('active','masked','max')}
            contracts = contract_probe(net, states, errors)
            previous = net.draw(state, 187051)['x']
            warm, feedback = with_feedback(state, previous)
            cold = (state, None)
            hot = (warm, feedback)
            with torch.no_grad():
                reference = net(*hot)
                hidden = dict(warm, hardware=np.roll(warm['hardware'], 1),
                              kernel=np.roll(warm['kernel'], 1), carry=warm['carry'].copy())
                hidden['carry'][:, :, 1::2] = 1.e6
                torch.testing.assert_close(reference, net(hidden, feedback), rtol=0., atol=0.)
                changed = warm['history'].copy()
                changed[:-1] = changed[:-1][::-1]
                reversed_history = dict(warm, history=changed)
                diff = max(float((x-y).abs().max()) for x, y in zip(reference, net(reversed_history, feedback)))
                self.assertEqual(diff>0., kind=='graph')
                net.ablate = 'history'
                torch.testing.assert_close(net(*hot), net(reversed_history, None), rtol=0., atol=0.)
                net.ablate = 'prefix'
                masked = net(*hot)
                for k in (3, 4, 6, 7, 8):
                    self.assertFalse(masked[k].any())
                for k in (0, 1, 2, 5, 9):
                    torch.testing.assert_close(masked[k], reference[k], rtol=0., atol=0.)
                net.ablate = 'none'
            all_traces, checks, max_errors = [], [], []
            for z, (s, prev) in enumerate((cold, hot)):
                with torch.no_grad():
                    outputs = [v.numpy() for v in net(s, prev)]
                batch = []
                for k in range(8):
                    key = [187300+8*z+k, 1+k%3, k%2]
                    trace = net.draw(s, key[0], prev, sign=(-1)**key[2], categorical_seed=key[1])
                    again = net.draw(s, 0, prev, record=trace)
                    for field in ('actions', 'x', 'logp', 'entropy', 'stage_masks', 'node_masks'):
                        np.testing.assert_array_equal(trace[field], again[field])
                    with torch.no_grad():
                        y, laws = net.score(s, prev, trace, laws=True)
                        score = y.numpy()
                        np.testing.assert_array_equal(score, net.score(s, prev, trace).numpy())
                    expected = audit_law(s, outputs, trace, key, laws, errors)
                    max_errors.append([float(np.max(np.abs(x-trace['logp']))) for x in (score, expected)])
                    batch.append(trace)
                all_traces.extend(batch)
                free = next(a for a in batch if not a['forced'])
                held = forced_path(net, s, prev, free) if z else free
                self.assertEqual(bool(held['forced']), bool(z))
                with torch.no_grad():
                    y, laws = net.score(s, prev, held, laws=True)
                    np.testing.assert_allclose(y.numpy(), held['logp'], rtol=0, atol=1.e-7)
                np.testing.assert_allclose(audit_law(s, outputs, held, laws=laws, errors=errors),
                                           held['logp'], rtol=0, atol=1.e-7)
                checks.append(derivatives(net, s, prev, held, bool(z)))
            names = {c['name'] for row in checks for c in row}
            heads = HEAD if kind=='graph' else ('site', 'stage', 'repeat', 'density', 'stop', 'extent')
            self.assertFalse({'channel.'+k for k in heads}-names)
            self.assertLessEqual(np.max(max_errors), 1.e-7)
            distinct = len({a['x'].tobytes() for a in all_traces})
            self.assertGreater(distinct, 1)
            report['variants'][kind] = dict(
                contracts=contracts, all_law_entries=errors,
                sampled=len(all_traces), legal=len(all_traces), distinct=distinct,
                sampled_forced=sum(int(a['forced']) for a in all_traces),
                decisions=sum(len(a['actions']) for a in all_traces),
                replay_max=np.max(max_errors, axis=0)[0], independent_max=np.max(max_errors, axis=0)[1],
                synthetic_history_max_channel_change=diff, reservation_and_id_invariant=True,
                derivative_max=max(c['absolute_error'] for row in checks for c in row),
                ordinary_cold_gradient=checks[0], signed_forced_synthetic_gradient=checks[1])
        out = ROOT/'policy_checks_mixed_keys'
        out.mkdir(parents=True, exist_ok=True)
        (out/'check.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    unittest.main()
