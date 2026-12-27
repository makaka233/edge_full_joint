"""Invariant and gradient tests for the full-placement teacher, independent of training."""
import os
import unittest

import numpy as np
import torch

from agents.physics175 import DEPTH, E, N, R, S, T, Physical, label, physical_loss


def fixture():
    """Toy directed ring. Unused links intentionally have zero traffic."""
    b = 2
    stage = torch.ones(S, 8)
    stage[:, 0] = torch.repeat_interleave(torch.arange(8), torch.tensor([2]+[3]*6+[2]))
    for depth, ids in enumerate(DEPTH):
        stage[list(ids), 1] = depth
    stage[:, 2] = 2 + ((stage[:, 0] != 0) & (stage[:, 0] != 7)).float()
    stage[:, 4] = 20.
    nodes = torch.tensor([20., 128., 512.]).repeat(N, 1)
    links = torch.tensor([0., 1., 4000.]).repeat(E, 1)
    links[:N, 0] = torch.arange(N)
    links[:N, 1] = (torch.arange(N)+1) % N
    routes = torch.zeros((E, N, N), dtype=torch.uint8)
    src = torch.arange(N)[None, :, None]
    routes[:N] = (torch.arange(N)[:, None, None]-src) % N < (torch.arange(N)-src) % N
    carry = torch.zeros(S, R, 4)
    # Stage 0 is absent at 31 in the new placements. Its jobs still execute.
    carry[0, 31] = torch.tensor([10., .2, 3., .12])
    carry[0, N+30] = torch.tensor([3., .015, 0., 0.])
    carry[0, N+29] = torch.tensor([0., 0., 1., .004])
    obs = dict(h=torch.rand(N, 8, 24)*.15, valid=torch.ones(24),
               stages=stage, nodes=nodes, links=links, routes=routes.flatten(1),
               previous=torch.ones(S, N), alpha=torch.ones(8), beta=torch.ones(8),
               feedback=torch.zeros(3296), carry=carry)
    x = torch.zeros(b, S, N)
    x[:, :, 0] = 1
    x[0, 1:, [1, 2]] = 1
    x[1, 1:, [4, 5]] = 1
    return {k: torch.stack([v]*b) for k,v in obs.items()}, x


def dummy_label():
    p3 = np.zeros((2, 69))
    p3[:, 0:3] = [1, 3, 0]
    p3[:, 5] = [.1, .3]
    p3[:, 37] = [3., 5.]
    return label(dict(od=np.ones((S,N,N)), completed_stage=np.zeros((S,N)),
                      served=np.ones((S,R)), bins=np.ones((8,R)),
                      interference=np.zeros((R,S,2)),
                      columns=np.tile([0, 1], (R,1)), boundary_dwell=np.full(3024,2.),
                      feedback=np.ones(3296), dwell=np.full(3024,3.), p3=p3))


class Physical175Test(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        torch.manual_seed(350)
        self.model = Physical()
        self.o, self.x = fixture()

    def test_mask_and_release_by_depth(self):
        with torch.no_grad():
            out = self.model(self.o, self.x)
        self.assertEqual(len(out['iters']), 2)
        self.assertEqual(tuple(out['y'].shape), (2,6320))
        self.assertTrue(out['y'].isfinite().all() and (out['y'] >= 0).all())
        prob = out['probs']
        torch.testing.assert_close(prob.sum(-1), torch.ones_like(prob[...,0]))
        self.assertTrue((prob * (1-self.x[:, :, None]) == 0).all())
        self.assertTrue((prob[:,0,:,0] == 1.).all())
        od = out['od']
        torch.testing.assert_close(od.sum(-2).flatten(1), out['y'][:, :704])
        for ids in DEPTH[1:]:
            torch.testing.assert_close(od[:, ids].sum(-1),
                                       out['completed_stage'][:, [i-1 for i in ids]])
        # Siblings have the same new arrivals, including their spatial pattern.
        torch.testing.assert_close(od[0, DEPTH[0]].sum(-1), od[1, DEPTH[0]].sum(-1))

    def test_cpu_wire_conservation_and_block_order(self):
        with torch.no_grad():
            out = self.model(self.o, self.x)
        y = out['y']
        work = self.o['stages'][:, :, 3, None] / self.o['nodes'][:, None, :, 0]
        cpu = (work * out['od'].sum(-2)).sum(1)
        old = self.o['carry'][..., 1].sum(1)
        cpu += old[:, :N] + self.o['carry'][:, :, :N, 3].sum(1)
        wire = y[:,704:2992].view(-1,S,E).sum(1) / self.o['links'][:, :, 2]
        busy = y[:,2992:3128]
        self.assertTrue((busy <= T + .002).all())
        torch.testing.assert_close(busy[:,:N]+y[:,3128:3160]+y[:,3160:3192], cpu,
                                   rtol=2.e-5, atol=2.e-5)
        torch.testing.assert_close(busy[:,N:]+y[:,3192:3296], wire+old[:,N:])
        torch.testing.assert_close(out['service'].sum(1), busy)
        torch.testing.assert_close((out['overlap']+out['service']).sum(1),out['bins'].sum(1))
        self.assertTrue((out['service'][:,0,31] > 0).all())
        torch.testing.assert_close(y[:,3296:4000], out['dwell'][:,:,:N].flatten(1))
        torch.testing.assert_close(y[:,4000:6288], out['dwell'][:,:,N:].flatten(1))

    def test_observation_supervision_and_credited_choices(self):
        one = dummy_label()
        self.assertAlmostEqual(one['seen'][1,3,0,0].item(), np.log([6.,16.]).mean(), 5)
        self.assertAlmostEqual(one['seen'][1,3,0,1].item(), np.log([4.,6.]).mean(), 5)
        self.assertEqual(one['seen_n'][1,3], 2)
        labels = {k:torch.stack((v,v)) for k,v in one.items()}
        out = self.model(self.o, self.x)
        # Raw labels are ordinarily from a legal action, with zero counts
        # outside deployed candidates.
        labels['od'] *= self.x[:,:,None]
        loss, diagnostics = physical_loss(out,labels, [(0,1)])
        self.assertGreater(float(diagnostics['pair']), 0.)
        self.assertEqual(physical_loss(out,labels)[1]['pair'], 0.)
        # Terminal settlement belongs only in actor/critic targets.
        labels['y'][:,3296:] += 1.e8
        torch.testing.assert_close(loss,physical_loss(out,labels, [(0,1)])[0])
        # Dispatch gradients reach the arrival-conditioned queue predictors.
        seen = torch.autograd.grad(out['probs'][:,:,:,0].sum(), out['seen'], retain_graph=True)[0]
        self.assertTrue(seen.isfinite().all() and seen.abs().sum() > 0)
        loss.backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all(), name)

    def test_history_reset_and_extreme_work(self):
        self.o['valid'].zero_()
        self.o['h'].zero_()
        self.o['carry'][:, 2, 0, :2] = torch.tensor([1.e6, 4.e4])
        out = self.model(self.o,self.x)
        self.assertTrue((out['busy'][:,0] <= T + .002).all())
        self.assertTrue((out['pending'][:,0] >= 4.e4 - T).all())
        self.assertTrue((out['overlap'][:,2,0] > 0).all())
        self.assertTrue(out['y'].isfinite().all())

    @unittest.skipUnless(os.environ.get('RUN_NATIVE175') == '1', 'optional native replay')
    def test_real_siblings(self):
        """Single untrained forward pass on physical regression layouts only."""
        from agents.physics174 import pack
        from simulation.agentd175_env import AgentDEnv, build_engine
        from tests.test_native175 import fixture as layout

        torch.manual_seed(1024)
        model = Physical()
        with AgentDEnv(build_engine(), 6900137, 4) as env:
            env.step(layout(env.observe(), 1233, True))
            o = env.observe()
            # Isolate the new observation and carry in this cold-start test.
            s = dict(pack(o, np.zeros(3296)), carry=torch.tensor(o['carry'], dtype=torch.float32))
            x = [layout(o, 557, False), layout(o, 564, True)]
            labels = []
            for a in x:
                with env.fork() as copy:
                    labels.append(label(copy.step(a)))
        targets = {k:torch.stack([v[k] for v in labels]) for k in labels[0]}
        out = model({k:torch.stack([v,v]) for k,v in s.items()},
                    torch.tensor(np.stack(x), dtype=torch.float32))
        loss, metrics = physical_loss(out, targets, [(0, 1)])
        loss.backward()
        true_cost = targets['boundary_dwell'].sum(-1)
        pred_cost = out['y'][:,3296:].sum(-1)
        print('native sibling costs', true_cost.tolist(), 'prediction', pred_cost.tolist(),
              'pair loss', float(metrics['pair']))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                            for p in model.parameters()))
        self.assertGreater(float((pred_cost[0]-pred_cost[1]).detach()), 0.)
        self.assertGreater(float(true_cost[0]-true_cost[1]), 0.)


if __name__ == '__main__':
    unittest.main()
