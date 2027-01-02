"""Synthetic microcases and failure injection. Never read development systems."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from simulation.build208 import LIB, ROOT
from training import trials208 as t


def fixture():
    routes = np.zeros((2, 2, 6), np.int32)
    routes[0, 1, [0, 3, 4]] = 1
    routes[1, 0, [1, 2, 5]] = 1
    cpu = np.ones((6, 2))
    cpu[1:] = 2.
    bw = np.full((6, 6), 100.)
    bw[1:] = 500.
    return dict(routes=routes, prop=np.zeros((2, 2)), bw=bw, cpu=cpu,
                nominal_bw=np.full(6, 100.), region=np.arange(2),
                ram=np.full(2, 2.), ssd=np.full(2, 2.), names=np.array(['test']),
                offset=np.array([0, 2], np.int32), r=np.ones(2), s=np.ones(2),
                biz=np.array([0, 0]), work=np.full((2, 2), .002),
                demand=np.array([[[20.], [20.]], [[90.], [80.]]]),
                scale=np.array([[[1.], [1.]], [[.8], [1.2]]]),
                base=np.array([[20.], [20.]]), data=np.array([.1, 0.]), inputs=np.array([.01]))


def fake(w, x, seed, kind, mode, end, folder, sha):
    # Score the second occurrence higher only in the miniature mocked search.
    score = 20. if folder.name == '001' else 30.
    result = dict(sha=sha, target_sha=t._target(x), horizon=end, seed=seed, kind=kind,
                  mode=mode, relaxation=False, delay_ms=score, all_requests=5,
                  tape=str(seed), request_audit={'floor_sha256':'floor'},
                  meta=dict(physical_events=30, max_gap=0., drain_s=0., hash_hi=42.,
                            hash_lo=43., peak=2., numeric_pass=True, open=0.),
                  ms=dict(upload=1., cpu=16., solo_cpu=15., wire=3., ingress=1., middle=2.),
                  raw_reward=-.1, flow=dict(remote_mib=3.), longest_s=.03, seconds=.01)
    t.save(folder/'report.json', result)
    np.save(folder/'requests.npy', np.array([seed]))
    np.savez(folder/'account.npz', target=x)
    return result


class Trials(unittest.TestCase):
    def setUp(self):
        ROOT.mkdir(exist_ok=True, parents=True)
        temp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def log(self):
        return json.loads((self.folder/'trials.json').read_text(encoding='utf8'))

    def test_frozen_shared_tape_and_distinct_final_evaluation(self):
        w = fixture()
        with patch.object(t, 'evaluate', side_effect=fake) as evaluate:
            r = t.trials(w, 13, 'portfolio', self.folder, 'abc', budget=3, seconds=30.)
        self.assertEqual(evaluate.call_count, 4)
        for call in evaluate.call_args_list[:3]:
            model, _, seed, kind, mode, end = call.args[:6]
            self.assertEqual((kind, mode, end), ('portfolio', 'social', 30.))
            self.assertEqual(seed+700_000_000, 13*10000+1_000_000_000)
            np.testing.assert_array_equal(model['bw'], 100.)
            np.testing.assert_array_equal(model['cpu'], 1.)
            np.testing.assert_array_equal(model['demand'], 20.)
            np.testing.assert_array_equal(model['scale'], 1.)
        self.assertIs(evaluate.call_args.args[0], w)
        self.assertEqual(r['seed'], 13)
        log = self.log()
        self.assertEqual(log['chosen'], 1)
        self.assertEqual(log['total_trial_requests'], 15)
        self.assertEqual(log['unique_targets'], 1)  # Duplicates still consumed trials.
        for row in log['trials']:
            path = self.folder/row['path']
            for name in ('target.npy', 'requests.npy', 'account.npz', 'report.json'):
                self.assertEqual(row['sha256'][name], t._hash(path/name))
        with self.assertRaises(FileExistsError):
            t.trials(w, 13, 'portfolio', self.folder, 'abc')

    def test_retain_failed_rows_and_disallow_partial_evaluation(self):
        def fail(*args):
            folder = args[6]
            if folder.name == '001':
                raise ValueError('isolated solver failure')
            r = fake(*args)
            if folder.name == '002':
                r['tape'] = 'different'
            return r
        with patch.object(t, 'evaluate', side_effect=fail) as evaluate:
            with self.assertRaisesRegex(RuntimeError, 'failed or missing'):
                t.trials(fixture(), 13, 'joint', self.folder, 'abc', budget=4)
        self.assertEqual(evaluate.call_count, 4)
        self.assertFalse((self.folder/'report.json').exists())
        log = self.log()
        self.assertEqual(log['state'], 'incomplete')
        self.assertEqual([r['state'] for r in log['trials']],
                         ['settled', 'failed', 'failed', 'settled'])
        self.assertIn('solver failure', log['trials'][1]['failure'])
        self.assertIn('unpaired', log['trials'][2]['failure'])

    def test_cap_never_censors_a_started_trial(self):
        with patch.object(t, 'evaluate', side_effect=fake) as evaluate:
            with patch.object(t.time, 'process_time', side_effect=range(100)):
                with self.assertRaisesRegex(RuntimeError, 'CPU budget'):
                    t.trials(fixture(), 13, 'whole', self.folder, 'abc', budget=3, cpu_cap=.1)
        self.assertEqual(evaluate.call_count, 1)
        log = self.log()
        self.assertFalse(log['within_cap'])
        self.assertEqual(log['unstarted'], 2)
        self.assertEqual(log['trials'][0]['state'], 'settled')
        self.assertFalse((self.folder/'report.json').exists())

    @unittest.skipUnless(LIB.is_file(), 'requires the REBUILD208 event library')
    def test_two_node_synthetic_end_to_end_pairing(self):
        methods = ('portfolio', 'joint', 'whole')
        rows = [t.trials(fixture(), 13, k, self.folder/k, 'abc', end=2., budget=3, seconds=1.)
                for k in methods]
        metrics = t.paired_metrics(rows, [13], [(k, 'social') for k in methods])
        self.assertEqual(len(metrics), 3)
        self.assertEqual(len({r['search']['stamp'] for r in rows}), 1)
        for r in rows:
            self.assertNotEqual(r['tape'], r['search']['stamp'][2])
            self.assertEqual(r['meta']['open'], 0.)
            self.assertTrue(r['search']['within_cap'])
