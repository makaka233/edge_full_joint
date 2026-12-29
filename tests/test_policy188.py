"""REBUILD188 policy audit, using only an in-memory engineering fixture.

Run with python -B -m unittest tests.test_policy188 -v. No checkpoints or
trajectories are read and no physical episode or parameter update is run.
"""
import unittest
import numpy as np
import torch

from agents.policy188 import Actor, observe


SEED = 188052
S, N, E, STOP = 22, 32, 104, 704


def fixture(slots=4):
    rng = np.random.default_rng(SEED)
    stages = np.array([[b, k, length, rng.uniform(.08, .7), rng.uniform(.1, 15),
                        rng.uniform(.01, 5), 8., 64.]
                       for b, length in enumerate((2, 3, 4, 2, 3, 3, 3, 2))
                       for k in range(length)])
    # Identical RAM and SSD footprints allow an exact oracle for masks,
    # independent of the production packing and pruning implementation.
    k = np.full(N, slots)
    if slots > 1:
        k[::3] -= 1
    else:
        k[S:] = 0  # exactly 22 usable slots guarantee a forced STOP
    nodes = np.column_stack((rng.uniform(9, 19, N), k*8+1, k*64+3))
    pairs = [(i, (i+1)%N) for i in range(N)]+[(i, i+8) for i in range(20)]
    links = np.array([[a, b, rng.uniform(300, 3500)]
                      for j, l in pairs for a,b in ((j,l),(l,j))])
    routes = np.zeros((N,N,E))
    for source in range(N):
        queue = [source]
        for j in queue:
            for e in np.flatnonzero(links[:,0]==j):
                dest = int(links[e,1])
                if dest not in queue:
                    routes[source,dest] = routes[source,j]
                    routes[source,dest,e] = 1.
                    queue.append(dest)
    s = dict(nodes=nodes, workers=rng.choice([8,12], N), stages=stages,
             contract=rng.choice([0.,30.], N), routes=routes, links=links,
             factor=np.repeat(rng.uniform(.7, 1., (S,1)), N, axis=1),
             history=rng.permutation(6144).reshape(24,N,8)/1000.,
             valid=np.ones(24, bool), previous=np.eye(S,N),
             carry=rng.random((S,136,4))*20)
    prev = dict(od=rng.integers(0, 200, (S,N,N)),
                served=rng.uniform(0, 100, (S,136)),
                interference=rng.uniform(0, 500, (136,S,2)))
    return s, prev


def normalized(values, mask):
    y = np.full(len(values), -np.inf)
    if mask.any():
        y[mask] = values[mask] - np.logaddexp.reduce(values[mask])
    return y


@torch.no_grad()
def verify(net, s, prev, seed, cat, sign):
    a = net.draw(s, seed, prev, sign=sign, categorical_seed=cat, cache_physical=True)
    repeated = net.draw(s, 0, prev, record=a)
    for field in ('actions','x','stage_masks','node_masks','choices','logp','entropy'):
        np.testing.assert_array_equal(a[field], repeated[field])
    joint, (ls, ln) = net.score(s, prev, a, laws=True)
    torch.testing.assert_close(joint, net.score(s, prev, a), rtol=0, atol=0)
    ls, ln = ls.numpy(), ln.numpy()
    assert np.isfinite(joint.numpy()).all() and a['actions'][-1]==STOP
    site, job, repeat, density, road, stop, emit, read, group, marginal, halt, extent = (
        y.numpy() for y in net(s,prev))
    family = s['stages'][:,0]
    slots = np.minimum(s['nodes'][:,1]//8, s['nodes'][:,2]//64).astype(int)
    rng = np.random.default_rng([seed, cat, int(sign<0)])
    g = rng.gumbel(size=(705,S+1+N))
    x = np.zeros((S,N), bool)
    expected, err = [], 0.
    for t, item in enumerate(a['actions']):
        i,j = divmod(int(item),N)
        n, k = x.sum(0), x.sum(1)
        empty = slots-n
        # After a selection there must still be one free slot per uncovered
        # row. Every unrepresented row can be placed at any nonfull node.
        valid = (~x) & (empty>0) & ((empty.sum()-1 >= (k==0).sum()-(k==0))[:,None])
        ok = valid.any(1)
        covered = bool(k.min())
        np.testing.assert_array_equal(a['stage_masks'][t], np.r_[ok,covered])
        assert a['choices'][t]==valid.sum()+int(covered)
        # Rebuild all messages from earlier choices, including the change
        # in weight of *old* replicas when another copy joins a stage.
        selected = [divmod(int(z),N) for z in a['actions'][:t]]
        pools = np.zeros_like(emit[0])
        for r,h in selected:
            pools[h] += emit[r,h]/k[r]
        pools = np.tanh(pools)
        logits = job+repeat*np.log1p(k)
        end = stop[0]+extent[0]*np.log1p(t)
        for r,h in selected:
            logits[r] += (marginal[r,h]+group[r,h]@pools[h])/k[r]
            end += halt[r,h]/t
        law = np.r_[normalized(logits, ok), -np.inf]
        if covered and ok.any():
            law[:-1] -= np.logaddexp(0., end)
            law[-1] = -np.logaddexp(0., -end)
        elif not ok.any():
            assert covered
            law[-1] = 0.
        np.testing.assert_array_equal(np.isneginf(ls[t]), ~np.r_[ok,covered])
        assert i==np.argmax(law+g[t,:S+1])
        finite = np.isfinite(law)
        err = max(err, abs(law[finite]-ls[t,finite]).max())
        expected.append(law[i])
        if i==S:
            assert a['forced']==(not ok.any()) and t==len(a['actions'])-1
            break
        node = site[i]+density[i]*np.log1p(n)
        node += np.array([read[i,h]@pools[h] for h in range(N)])
        for r,h in selected:
            if family[r]==family[i]:
                if r==i-1:
                    node += road[i,h,:]/k[r]
                elif r==i+1:
                    node += road[r,:,h]/k[r]
        nl = normalized(node, valid[i])
        np.testing.assert_array_equal(a['node_masks'][t], valid[i])
        np.testing.assert_array_equal(np.isneginf(ln[t]), ~valid[i])
        assert j==np.argmax(nl+g[t,S+1:]) and not x[i,j]
        err = max(err, abs(nl[valid[i]]-ln[t,valid[i]]).max())
        expected[-1] += nl[j]
        x[i,j] = True
    np.testing.assert_array_equal(x, a['x'])
    assert x.any(1).all() and (x.T@s['stages'][:,6:]<=s['nodes'][:,1:]).all()
    err = max(err, abs(joint.numpy()-a['logp']).max(), abs(a['logp']-expected).max())
    assert np.isfinite(err) and err<1.e-9
    return a, float(err)


def derivative(net, s, prev, a):
    """Directional differences of actual sequential probabilities on a fixed path."""
    rng = np.random.default_rng(SEED)
    weights = rng.choice([-1.,1.], len(a['actions']))
    net.zero_grad(set_to_none=True)
    channels = []

    def capture(module, args, result):
        channels.extend(result)
        for y in channels:
            if y.requires_grad:
                y.retain_grad()

    handle = net.register_forward_hook(capture)
    try:
        scores, laws = net.score(s, prev, a, laws=True)
    finally:
        handle.remove()
    assert scores.requires_grad and not any(x.requires_grad for x in laws)
    (scores@torch.from_numpy(weights)).backward()
    errors, params = [], []

    def target():
        return float(weights@net.draw(s, 0, prev, record=a)['logp'])

    with torch.no_grad():
        for i,z in enumerate(channels):
            if not z.requires_grad:
                continue
            assert z.grad is not None and z.grad.isfinite().all(), i
            if not z.grad.any():
                continue
            index = int(z.grad.abs().argmax())
            h = 1.e-5
            slope = 0.
            for sign in (-1,1):
                def alter(module, args, result):
                    out = list(result)
                    out[i] = out[i].contiguous().clone()
                    out[i].view(-1)[index] += sign*h
                    return tuple(out)
                handle = net.register_forward_hook(alter)
                try:
                    slope += sign*target()
                finally:
                    handle.remove()
            errors.append(abs(slope/(2*h)-z.grad.reshape(-1)[index].item()))
        # A deterministic direction per parameter tensor tests that each
        # layer is wired into the same stochastic law as the real sampler.
        for name,p in net.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(), name
            old = p.clone()
            h = .001
            direction = torch.tensor(rng.choice([-1.,1.], size=tuple(p.shape)),
                                     dtype=p.dtype)/(p.numel()**.5)
            plus, minus = old+h*direction, old-h*direction
            try:
                p.copy_(plus)
                hi = target()
                p.copy_(minus)
                lo = target()
            finally:
                p.copy_(old)
            ref = float((p.grad.double()*(plus.double()-minus.double())).sum()/(2*h))
            params.append(abs((hi-lo)/(2*h)-ref))
    assert max(errors)<2.e-6 and max(params)<1.e-3, (max(errors),max(params))
    return len(errors), max(errors), len(params), max(params)


class Audit188(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_law_and_gradient(self):
        for kind in ('graph','pair'):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                net = Actor(kind)
            base = {name:p.detach().clone() for name,p in net.named_parameters()}
            rng = np.random.default_rng(SEED)
            traces, errors = [], []
            for scale in (0., .03, .25, .8):
                with torch.no_grad():
                    for name,p in net.named_parameters():
                        p.copy_(base[name]+scale*torch.tensor(
                            rng.normal(size=tuple(p.shape)), dtype=p.dtype))
                for slots,sign in ((4,1),(1,-1)):
                    s, prev = fixture(slots)
                    a, err = verify(net,s,prev,SEED,len(traces),sign)
                    traces.append(a)
                    errors.append(err)
                    if slots==4 and scale==0:
                        self.assertFalse(a['forced'])
                        grad = derivative(net,s,prev,a)
                        self.assertEqual(grad[0], 12 if kind=='graph' else 6)
                    if slots==1:
                        self.assertTrue(a['forced'])
                        net.zero_grad(set_to_none=True)
                        net.score(s,prev,a).sum().backward()
                        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))
            print(kind, 'deployments',len(traces),'steps',sum(len(x['actions']) for x in traces),
                  'max_logp_error',max(errors),'directional_derivatives',grad)

    @torch.no_grad()
    def test_information_and_ablations(self):
        s, prev = fixture()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            net, pair = Actor('graph'), Actor('pair')
        pair.linear.copy_(net.linear)
        a = net.draw(s, SEED, prev)
        history, loc, wire, routes = observe(s,prev,True)
        ids = s['stages'][:,0].astype(int)
        np.testing.assert_allclose(history[:,:,:24], np.log1p(s['history'].transpose(2,1,0)[ids]))
        np.testing.assert_array_equal(history[:,:,24:], 1.)
        np.testing.assert_array_equal(loc[:,:,8],s['previous'])
        np.testing.assert_array_equal(routes,s['routes'])
        np.testing.assert_allclose(wire[:,:,0:4], np.log1p(s['carry'][:,N:])/10.)
        without = observe(s,prev,False)
        self.assertFalse(without[0][:,:,:24].any())
        for actual, wanted in zip(without[1:],(loc,wire,routes)):
            torch.testing.assert_close(actual,wanted,rtol=0,atol=0)

        def probs(model,z=s,p=prev):
            return torch.cat([y.exp().flatten() for y in model.score(z,p,a,laws=True)[1]])

        ref = probs(net)
        d = s['history'].copy()
        d[:-1] = d[:-1][::-1]
        changed = dict(s,history=d)
        changes = dict(history=probs(net,changed), contract=probs(net,dict(s,contract=np.zeros(N))),
                       previous=probs(net,dict(s,previous=np.zeros_like(s['previous']))),
                       carry=probs(net,dict(s,carry=np.zeros_like(s['carry']))),
                       physical=probs(net,s,None),
                       valid=probs(net,dict(s,valid=np.zeros(24,bool))),
                       paths=probs(net,dict(s,routes=s['routes'].transpose(1,0,2).copy())))
        net.ablate = 'history'
        torch.testing.assert_close(probs(net),probs(net,changed),rtol=0,atol=0)
        self.assertGreater(float(abs(probs(net)-probs(net,s,None)).max()),0.)
        net.ablate = 'graph'
        torch.testing.assert_close(probs(net),probs(pair),rtol=0,atol=0)
        net.ablate = 'prefix'
        changes['prefix'] = probs(net)
        z = net(s,prev)
        for i in (3,4,6,9,10):
            self.assertFalse(z[i].any())
        net.ablate = 'none'
        full = net(s,prev)
        for i in (0,1,2,5,7,8,11):
            torch.testing.assert_close(z[i],full[i],rtol=0,atol=0)
        for head in ('emit','group','read'):
            layer = net.emit if head=='emit' else net.query
            def mask(module,args,out):
                out = out.clone()
                out[:,:,8 if head=='group' else 0:16 if head=='group' else 8] = 0
                return out
            hook = layer.register_forward_hook(mask)
            try:
                changes[head] = probs(net)
            finally:
                hook.remove()
        differences = {k:float(abs(q-ref).max()) for k,q in changes.items()}
        self.assertTrue(all(v>1.e-12 for v in differences.values()),differences)
        net.ablate = 'uniform'
        self.assertTrue(all(not y.any() for y in net(s,prev)))
        self.assertTrue(all(0.<=v<=1. for v in differences.values()))
        print('max_changed_probabilities',differences)


if __name__ == '__main__':
    unittest.main()
