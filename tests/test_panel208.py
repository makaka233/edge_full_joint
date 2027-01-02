"""Synthetic score arithmetic and panel wiring, without engine or training."""
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from simulation.build208 import ROOT
from training import panel208 as p


X = np.ones((2, 2), dtype=bool)


def score(w, x, seed, kind, mode, end, folder, sha):
    q = 2 if seed == 1 else 8
    floor = .175 if seed == 1 else .195
    delay = dict(whole=340., joint=250., portfolio=295., cut=315. if seed == 1 else 300.,
                 colocate=220. if seed == 1 else 330.).get(kind, 360.)
    raw = np.zeros((q, len(p.REQUEST_COLUMNS)))
    raw[:, 8] = floor
    np.save(folder/'requests.npy', raw)
    np.savez(folder/'account.npz', target=x)
    return dict(seed=seed, kind=kind, mode=mode, sha=sha, horizon=end, stable=True,
                eligibility='legal', target_sha=sha256(x.astype(np.uint8).tobytes()).hexdigest(),
                delay_ms=delay, all_requests=q, relaxation=False, tape=f'eval-{seed}',
                flow=dict(remote_mib=7.), longest_s=.6, seconds=.1,
                meta=dict(hash_hi=31, hash_lo=43, open=0., peak=5., max_gap=0.,
                          drain_s=.01, numeric_pass=True),
                request_audit=dict(floor_sha256=f'fixed-{seed}', floor_sum_s=floor*q),
                ms=dict(upload=5., cpu=delay-55., solo_cpu=100., wire=50., ingress=10.,
                        middle=40.))


def search(w, seed, method, folder, sha, end, budget, seconds, cpu_cap):
    np.save(folder/'target.npy', X)
    r = score(w, X, seed, method, 'social', end, folder, sha)
    stamp = (7, seconds, f'probe-{seed}', sha, 4, 6, 'lower')
    rows = [dict(state='settled', stamp=stamp, ms=200.+i, target_sha=r['target_sha'])
            for i in range(budget)]
    r['search'] = dict(state='settled', budget=budget, key=seed*10000, trials=rows,
                       trial_seconds=seconds, stamp=stamp, within_cap=True,
                       total_trial_requests=7*budget, trial_engine_seed=seed*10000+1_000_000_000,
                       eval_engine_seed=seed+700_000_000, target_sha=r['target_sha'],
                       chosen=0, cpu_seconds=1., cpu_cap=cpu_cap, wall_seconds=1.5,
                       total_trial_events=1000, unique_targets=1)
    return r


class Panel(unittest.TestCase):
    def setUp(self):
        ROOT.mkdir(exist_ok=True, parents=True)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(TemporaryDirectory(dir=ROOT)))
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch.multiple(p, SEEDS=(1, 2), LIB=Path(__file__),
                                           _generate=lambda seed: dict(seed=seed),
                                           inventory=lambda w, end: {}, context=lambda w: w,
                                           choose=lambda *args: X.copy(), evaluate=score,
                                           trials=search))
        self.check = stack.enter_context(patch.object(p, 'check', return_value={'pressure':.6}))

    def test_search_global_best_and_no_trial_pooling(self):
        result = p.panel(self.path, 'abc', 1, 'search')
        self.assertEqual(result['state'], 'settled')
        self.assertEqual(result['requests_per_arm'], 10)
        self.assertEqual(result['gates']['best_direct'], 'cut')
        self.assertAlmostEqual(result['gates']['B'], 303.)
        self.assertTrue(result['gates']['all_numeric_pass'])
        self.assertAlmostEqual(result['necessary']['floor_ms'], 191.)
        self.assertAlmostEqual(result['necessary']['lower_ms'], 191./.85)
        self.assertFalse(result['necessary']['conflict'])
        self.assertFalse(result['formal_acceptance'])
        self.assertEqual(len(result['budgets']), 6)
        self.assertEqual(self.check.call_count, 2*2*(3+len(p.DIRECT)))
        self.assertEqual(sum(c.args[2] for c in self.check.call_args_list), 4)
        for suffix in ('target.npy', 'report.json', 'account.npz', 'requests.npy'):
            self.assertTrue((self.path/'1_cut_social'/suffix).is_file())

    def test_screen_excludes_unknowns_and_rejects_old_directory(self):
        r = p.panel(self.path, 'abc', 1, 'screen')
        self.assertEqual(len(r['metrics']), 6)
        self.assertEqual(r['gates']['best_direct'], 'colocate')
        self.assertIsNone(r['gates']['all_numeric_pass'])
        self.assertIsNone(r['gates']['P'])
        self.assertIsNone(r['gates']['H'])
        self.assertFalse(r['budgets'])
        self.assertNotIn('portfolio_ms', r['necessary']['upper_sources_ms'])
        with self.assertRaises(FileExistsError):
            p.panel(self.path, 'abc', 1, 'search')

    def test_search_streams_cannot_be_mixed(self):
        def wrong(*args, **kwargs):
            r = search(*args, **kwargs)
            if r['kind'] == 'portfolio':
                log = r['search']
                log['stamp'] = (*log['stamp'][:-1], 'mismatch')
                for t in log['trials']:
                    t['stamp'] = log['stamp']
            return r
        with patch.object(p, 'trials', side_effect=wrong):
            with self.assertRaisesRegex(ValueError, 'unpaired'):
                p.panel(self.path, 'abc', 1, 'search')
        log = json.loads((self.path/'run.json').read_text(encoding='utf8'))
        self.assertEqual(log['state'], 'incomplete')
        self.assertNotIn('metrics', log)

    def test_diagnostic_failure_is_distinct_from_a_bound_conflict(self):
        data = dict(J=300., wire_fraction=.1, cpu=260., ingress=5., middle=25.)
        metrics = {k+'_social':dict(data) for k in ('joint', 'whole', 'cut', 'portfolio')}
        gates, bound = p._gates(metrics, ['cut'], 100.)
        self.assertFalse(gates['all_numeric_pass'])
        self.assertFalse(gates['checks']['wire'])
        self.assertFalse(bound['conflict'])
        metrics['cut_social']['J'] = 230.
        _, bound = p._gates(metrics, ['cut'], 100.)
        self.assertTrue(bound['conflict'])
        self.assertIn('direct_relative', bound['conflicting_sources'])
