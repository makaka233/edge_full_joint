"""Synthetic invariants for the REBUILD177 event predictor."""
import unittest

import torch

from agents.physical177 import Physical177, T, gap_and_static, resource_table, work


def inputs(batch=2):
    labels = torch.tensor([[i, step, n, 1., 20., 30., 2., 12.]
                           for i, n in enumerate([2, 3, 3, 3, 3, 3, 3, 2])
                           for step in range(n)])
    nodes = torch.tensor([20., 32., 400.]).repeat(batch, 32, 1)
    edges = torch.tensor([0., 1., 2000.]).repeat(batch, 104, 1)
    layout = torch.zeros(batch, 22, 32)
    layout[:, torch.arange(22), torch.arange(22)] = 1.
    layout[:, :5, -1] = 1.
    routes = torch.eye(32)[None, None].expand(batch, 32, -1, -1).clone()
    routes[:, torch.arange(32), torch.arange(32)] = 0.
    routes = torch.nn.functional.pad(routes, (0, 72))
    state = dict(routes=routes, stages=labels.repeat(batch, 1, 1),
                 t=torch.arange(batch).float(), valid=torch.ones(batch, 24),
                 history=torch.rand(batch, 24, 32, 8),
                 previous=layout.clone(), alpha=torch.ones(batch, 8),
                 beta=torch.ones(batch, 8), nodes=nodes, links=edges,
                 carry=torch.zeros(batch, 22, 136, 4),
                 residual=torch.zeros(batch, 168))
    state['valid'][0] = 0.
    return state, layout


class PhysicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(177)
        torch.set_num_threads(2)

    def test_dispatch_work_conservation_and_cost(self):
        model = Physical177()
        s, x = inputs()
        s['carry'][:, 6, 31] = torch.tensor([10., 1., 11., 2.])
        out = model(s, x)
        self.assertTrue((out['od'] * (1.-x[:, :, None, :]) == 0).all())
        torch.testing.assert_close(out['p'].sum(-1), torch.ones_like(x))
        torch.testing.assert_close(out['cost'], out['dwell'].sum(1))
        torch.testing.assert_close(resource_table(out['dwell']),
                                   out['served'] + out['waiting'])
        self.assertTrue((out['served'].sum(1) <= T+.01).all())
        self.assertGreater(out['dwell'][0, 6*32+31].item(), 0.)
        self.assertEqual(out['od'][:, 6, :, 31].sum().item(), 0.)
        torch.testing.assert_close(out['od'][:, 1].sum(2), out['completed'][:, 0])
        torch.testing.assert_close(out['od'][:, 4].sum(2), out['completed'][:, 3])
        columns = torch.arange(22).expand(2, 136, 22)
        torch.testing.assert_close(model.competition(out, columns).sum(-1),
                                   out['waiting'].transpose(1, 2))

    def test_all_losses_and_backward(self):
        model = Physical177()
        state, layout = inputs()
        out = model(state, layout)
        y = dict(feedback=torch.rand(2, 3296), boundary_dwell=torch.rand(2, 3024),
                 od=out['od'].detach().round(), completed_stage=torch.rand(2, 22, 32),
                 columns=torch.randint(22, (2, 136, 2)),
                 served=torch.rand(2, 22, 136), interference=torch.rand(2, 136, 22, 2))
        losses = model.loss(out, y)
        sum(losses.values()).backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_candidate_independence_and_history_mask(self):
        model = Physical177().eval()
        s, x = inputs()
        with torch.no_grad():
            y = model(s, x)
            x[1] = x[1].flip(1)
            s['history'][0].fill_(1.e5)
            z = model(s, x)
        for field in ['od', 'dwell', 'cost', 'rate']:
            torch.testing.assert_close(y[field][0], z[field][0])

    def test_gap_and_incidence(self):
        s, x = inputs()
        routes = s['routes'].reshape(2, 1024, 104)
        gap, cost, downstream = gap_and_static(s, x, routes)
        torch.testing.assert_close(gap[:, 0, :, 0], -gap[:, 0, :, -1])
        self.assertTrue((downstream[:, 1] == 0).all())
        self.assertTrue((downstream[:, 0] > 0).all())
        od = torch.zeros(2, 22, 32, 32)
        od[:, 3, 1, 5] = 17.
        v, w = work(od, torch.full((2, 22, 136), 2.), routes)
        self.assertTrue((v[:, 3, 5] == 17).all())
        self.assertTrue((v[:, 3, 37] == 17).all())
        self.assertTrue((w.sum((1, 2)) == 68).all())


if __name__ == '__main__':
    unittest.main()
