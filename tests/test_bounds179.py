"""No formal seeds, no training, no checkpoint selection."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.policy179 import Policy
from training import assess179, bounds179 as b
from training.flow179 import ROOT, World, engine
from training.run179 import write


class Bounds179(unittest.TestCase):
    def test_relaxation_enumerates_full_paths(self):
        stages = np.array([[s, i, 3, .1*(1+s+i), .7+i, 0, 1+i, 4]
                           for s in range(8) for i in range(3)])
        nodes = np.array([[5., 3., 4.], [10., 2., 4.], [15., 1., 4.]])
        hop = np.abs(np.arange(3)[:, None] - np.arange(3)[None, :])
        cpu = nodes[:, 0]
        k, access = b.relaxed(stages, nodes, cpu, (hop/20., hop))
        for src, s in product(range(3), range(8)):
            brute = []
            for path in product(range(3), repeat=3):
                if any(nodes[n, 1] < 1+i for i, n in enumerate(path)):
                    continue
                total, prior = 0., src
                for i, n in enumerate(path):
                    work, size = stages[3*s+i, 3:5]
                    total += work/cpu[n] + size*hop[prior, n]/20.
                    total -= (1+hop[prior, n])*b.VISIT_MARGIN
                    prior = n
                brute.append(total)
            self.assertAlmostEqual(k[src, s], min(brute))
            self.assertAlmostEqual(access[s], .7/300. - b.VISIT_MARGIN)

    def test_terminal_uncertainty(self):
        # Some previous-period requests have not entered stage 0 yet.
        certain, remainder = b.final_counts(np.array([8, 13]), np.array([10, 7]), 11)
        np.testing.assert_array_equal(certain, [0, 6])
        self.assertEqual(remainder, 5)
        with self.assertRaises(ValueError):
            b.history_counts(np.zeros((24, 32, 8)), np.ones(24), 1)

    def test_smoke(self):
        torch.set_num_threads(1)
        torch.manual_seed(179291)
        seed = 179292
        dll = engine()
        actor = Policy().eval().requires_grad_(False)
        folder = ROOT/'bounds_smoke'
        folder.mkdir(exist_ok=True)
        # New subdirectory per run so an already-restored record cannot
        # substitute for a real simulator test on the next invocation.
        dest = folder/f"smoke_{len(list(folder.glob('smoke_*'))):04d}"
        dest.mkdir()
        with patch.object(assess179, 'policy', return_value=actor):
            case = assess179.execute(dll, dest, 'smoke', 0, 'smoke', (seed, 'base', 2))
        with World(dll, seed, 1) as w:
            bcase = b.bound_case(case, dest, b.route_tables(w.observe()))
        self.assertLessEqual(bcase['lower_mean_s'], case['mean_s'])
        self.assertGreaterEqual(bcase['unknown_final'], 0)
        self.assertEqual(bcase['arrived'], case['arrived'])
        write(dest/'bounds.json', bcase)
        initial = b.origin(dest, dll, seed, actor, horizon=2)
        self.assertGreater(initial['start']['pending'], 0)
        result = b.recover(dest, dll, initial, 'smoke', actor, 1, 2)
        self.assertEqual(result, b.recover(dest, dll, initial, 'smoke', actor, 1, 2))
        short = result['horizons']['1']
        self.assertEqual(short['end']['pending'], 0)
        self.assertEqual(short['rows'][-1]['input_hash'], bcase['periods'][-1]['input_hash'])
        self.assertAlmostEqual(short['whole_stream_mean_s'], case['mean_s'], places=8)
        self.assertEqual(b.pooled([short])['owners'], short['count'])
        self.assertAlmostEqual(short['cohort_e2e_s'],
                               short['end']['delay'] - initial['start']['delay'], places=3)


if __name__ == '__main__':
    unittest.main()
