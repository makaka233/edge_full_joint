"""Matched physical checks. No learned weights or archived deployments."""
import math
import unittest

import numpy as np

from simulation.catalog195 import draw
from simulation.world195 import World
from training.controls195 import placement


SEED = 1964579


class Pair196(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = draw(195011, nodes=32)
        cls.x = placement(cls.spec, 'pair')

    def replay(self, r1, lookahead, durations, spec=None, x=None):
        spec = self.spec if spec is None else spec
        x = self.x if x is None else x
        with World(spec, SEED, lookahead=lookahead, r1_stream=r1) as world:
            log = [world.step(x if k == 0 else None, seconds=dt)
                   for k, dt in enumerate(durations)]
            log.append(world.settle())
        end = log[-1]
        self.assertEqual(end['requests'], end['completed'])
        self.assertEqual(end['outstanding'], 0)
        self.assertEqual(end['switches'], 0)
        self.assertEqual(end['jobs'], end['dispatch'].sum())
        np.testing.assert_array_equal(end['dispatch'].sum(axis=1),
                                      np.repeat(end['counts'], list(map(len, spec['chains']))))
        np.testing.assert_array_equal(end['counts'], end['demand'].sum(axis=0))
        self.assertFalse(end['dispatch'][x == 0].any())
        for r in log:
            np.testing.assert_array_equal(r['ready'], x)
        np.testing.assert_allclose(
            [sum(r['step_area'] for r in log), end['residence'], end['costs'].sum(),
             sum(end[k] for k in ('cpu', 'activation', 'wired', 'access'))],
            end['area'], rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose([end['cores_done'], end['bits_done_Mbit']],
                                   [end['offered_cores'], end['offered_Mbit']], rtol=1e-7)
        return log

    def test_matched_streams_and_segmentation(self):
        fingerprints = set()
        for r1 in (False, True):
            greedy, ahead = [self.replay(r1, mode, [120])[-1] for mode in (False, True)]
            fingerprints.add((greedy['source_hi'], greedy['source_lo']))
            if r1:
                # R1 32-node source prefix, independent of the new hardware draw.
                self.assertEqual((greedy['requests'], greedy['r1_upload']), (11492, 1047984078))
            for k in ('source_hi', 'source_lo', 'r1_upload', 'requests', 'counts', 'demand'):
                np.testing.assert_array_equal(greedy[k], ahead[k])
            self.assertNotEqual(greedy['schedule_hash'], ahead['schedule_hash'])
            self.assertFalse(np.array_equal(greedy['dispatch'], ahead['dispatch']))
            for mode, reference in ((False, greedy), (True, ahead)):
                split = self.replay(r1, mode, [50, 3, 67])
                self.assertGreater(split[0]['outstanding'], 0)
                for k in ('source_hi', 'source_lo', 'r1_upload', 'schedule_hash', 'dispatch',
                          'counts', 'link_mbit', 'costs', 'residence'):
                    np.testing.assert_array_equal(split[-1][k], reference[k])
        self.assertEqual(len(fingerprints), 2)

    def test_only_downstream_bytes_reverse_first_choice(self):
        s = draw(195011, nodes=32)
        x = np.zeros((22, 32), dtype=np.uint8)
        x[0, :2] = 1
        x[1, 1] = 1
        # Disjoint hosts for the remaining stages. No competition in this test.
        others = sorted(range(2, 22), key=lambda i: -s['memory'][i])
        hosts = sorted(range(2, 32), key=lambda j: -s['ram'][j])
        x[others, hosts[:20]] = 1
        s['work'][0][:2] = [.004, .008]  # 1 ms and 2 ms on four cores
        s['rates'] = [1.] + [1e-9]*7

        # Stop arrivals immediately after the first arrival. Only the first
        # global and service-A frame draws matter at this precision.
        def random32(seed):
            while True:
                seed = (1664525*seed+1013904223) % 2**32
                yield (seed+.5)/2**32

        env, arrivals = random32(SEED), random32(SEED+723151)
        for _ in range(8):
            next(env)
        rate = (1+.22*.3*(2*next(env)-1))*(1+.5*.35*(2*next(env)-1))
        horizon = -math.log(next(arrivals))/rate + 1e-6
        next(arrivals)
        size = .75+.5*next(arrivals)
        for mb, preferred in ((.01, 0), (16., 1)):
            # Hosts 0 and 1 have the same ingress cost. Running on 0 saves
            # 1 ms * size but costs an additional 2-hop transfer to stage 1.
            s['outgoing'][0] = s['incoming'][1] = mb
            a, b = [self.replay(True, mode, [horizon], s, x)[-1] for mode in (False, True)]
            self.assertEqual(a['requests'], 1)
            self.assertEqual(a['counts'][0], 1)
            self.assertEqual(a['r1_upload'], b['r1_upload'])
            self.assertEqual(a['dispatch'][0, 0], 1)
            self.assertEqual(b['dispatch'][0, preferred], 1)
            gain = 8*mb*size/10000 + .0001 - .001*size
            self.assertAlmostEqual(a['area']-b['area'], max(0., gain), places=9)
