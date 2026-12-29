"""Closed-form checks for the REBUILD185 continuous resource model.

Run from the repository root with python -B -m unittest tests.test_rebuild185_events -v.
Only the external tape is replaced. The event loop and GPS code are the
production sources, and all fixture binaries and caches stay under events/.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np

from simulation.build185 import DEFINES, NATIVE, ROOT, sha, sources
from training.flow185 import World

OUT = ROOT / 'events'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'rebuild185_events.cpp'
W0 = .0663552
TOL = 1.e-8


def compile_fixture():
    OUT.mkdir(parents=True, exist_ok=True)
    zig = 'zig.exe' if os.name == 'nt' else 'zig'
    tool = ROOT.parent / 'REBUILD173' / 'toolchain' / 'ziglang' / zig
    cc = os.environ.get('CXX') or (str(tool) if tool.is_file() else None) or shutil.which(zig) or shutil.which('g++')
    if not cc:
        raise RuntimeError('C++17 compiler required')
    cmd = [cc] + (['c++'] if Path(cc).name in ('zig', 'zig.exe') else [])
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(OUT / 'zig-local'),
               ZIG_GLOBAL_CACHE_DIR=str(OUT / 'zig-cache'), TMP=str(OUT), TEMP=str(OUT))
    version = subprocess.check_output([*cmd, '--version'], text=True, env=env)
    cmd += ['-std=c++17', '-O3', '-DNDEBUG', '-shared', '-I', str(NATIVE)]
    cmd += ['-D' + x for x in (*DEFINES, 'AGENTD174', 'AGENTD175', 'AGENTD179',
                               'REBUILD160_LATENCY_AUDIT', 'AGENTD181', 'AGENTD181_FINITE', 'AGENTD182')]
    if os.name != 'nt':
        cmd.append('-fPIC')
    cmd.append(str(FIXTURE))
    info = dict(command=cmd, sources=sources(), fixture=sha(FIXTURE), compiler=version)
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    ext = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
    lib = OUT / ('fixture_' + key + ext)
    manifest = lib.with_suffix('.json')
    if manifest.is_file() and lib.is_file():
        if json.loads(manifest.read_text('utf8'))['sha256'] != sha(lib):
            raise RuntimeError('fixture checksum mismatch')
        return lib
    with lib.with_suffix('.log').open('wb') as log:
        subprocess.run([*cmd, '-o', str(lib)], cwd=OUT, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if sources() != info['sources'] or sha(FIXTURE) != info['fixture']:
        raise RuntimeError('source change during fixture compilation')
    manifest.write_text(json.dumps(dict(info, sha256=sha(lib)), indent=2), encoding='utf8')
    return lib


def layout(final=31, first=31):
    """Services 0 and 7 have two phases each. Use singleton legal placements."""
    x = np.zeros((22, 32), dtype=np.uint8)
    x[:, first] = 1
    x[[1, 21], first] = 0
    x[[1, 21], final] = 1
    return x


class TestPooledEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = compile_fixture()
        cls.results = {}

    @classmethod
    def tearDownClass(cls):
        if len(cls.results) == 11:
            info = dict(fixture=cls.dll.name, tests_sha256=sha(Path(__file__)), cases=cls.results)
            (OUT / 'check.json').write_text(json.dumps(info, indent=2), encoding='utf8')

    def world(self, case, periods=1):
        table = np.ones((32, 8))
        if case == 3:
            table[0, 1] = .5
        return World(self.dll, case, periods, table=table)

    def step(self, w, x):
        y = w.step(x)
        z = y['boundary_dwell']
        ordinary = np.c_[z[:704].reshape(22, 32), z[704:2992].reshape(22, 104)]
        np.testing.assert_allclose(y['served'] + y['queue'], ordinary, rtol=0., atol=TOL)
        self.assertGreaterEqual(y['queue'].min(), -TOL)
        self.assertGreaterEqual(y['served'].min(), -TOL)
        self.assertAlmostEqual(y['cost'], z.sum()+y['tail'], delta=TOL)
        return y

    def resource(self, y, stage, r, served, extra):
        np.testing.assert_allclose([y['served'][stage, r], y['queue'][stage, r]],
                                   [served, extra], rtol=0., atol=TOL)

    def census(self, case, w, count, expected):
        m = w.metrics()
        self.assertEqual((m['done'], m['arrived'], m['completed'], m['pending']), (True, count, count, 0))
        self.assertAlmostEqual(m['delay'], expected, delta=TOL)
        self.assertAlmostEqual(m['area'], expected, delta=TOL)
        self.assertEqual(sum(w.latencies()['histogram'].values()), count)
        self.assertEqual(int(w.fingerprint()[2]), 2*count)
        self.results[case] = dict(expected=expected, delay=m['delay'], area=m['area'],
                                  end=m['time'], completed=count)

    def test_exclusive_pooled_rate_and_last_compute(self):
        # One request sees all 8 Gcycles/s. Upload and first hop take 1 s each.
        with self.world(1) as w:
            y = self.step(w, layout())
            self.resource(y, 0, 31, 1., 0.)
            self.resource(y, 1, 31, .5, 0.)
            self.assertAlmostEqual(y['dwell'][2992:].sum(), 1., delta=TOL)
            self.assertAlmostEqual(y['dwell'][704:2992].sum(), 1., delta=TOL)
            self.census(1, w, 1, 2.+1.+.5)

    def test_equal_weight_concurrency_and_coincident_departures(self):
        # 13 equal requests, node total 12. All finish phase 0 at t=15,
        # then share phase 1 up to t=21.5, without a 12-request cutoff.
        with self.world(2) as w:
            y = self.step(w, layout())
            self.resource(y, 0, 31, 13., 13.*12)
            self.resource(y, 1, 31, 6.5, 6.5*12)
            self.assertEqual(y['completed_stage'][0, 31], 13)
            self.assertEqual(y['completed_stage'][1, 31], 13)
            self.assertEqual(len(w.latencies()['histogram']), 1)
            self.census(2, w, 13, 13*21.5)

    def test_host_adjusted_cpu_weight_and_redistribution(self):
        # Both reach the CPU at 2 s. Actual work 4 and 8+w0 gives weights
        # 2:1. A consumes 4 in .75 s, B consumes 2 and then the full pool.
        with self.world(3) as w:
            y = self.step(w, layout(30))
            self.resource(y, 0, 31, .5, .25)
            self.resource(y, 20, 31, (8.+W0)/8., .5)
            self.resource(y, 1, 30, .25, 0.)
            a, b = 2.+.75+.5, 2.+.75+(6.+W0)/8.+.5
            self.census(3, w, 2, a+b)

    def test_late_cpu_arrival_uses_entry_weight(self):
        # At 2.5 A has only 4 left. Both originally entered with 8, so
        # they still split equally; A and B leave at 3.5 and 4 seconds.
        with self.world(4) as w:
            y = self.step(w, layout(30))
            for i in (0, 20):
                self.resource(y, i, 31, 1., .5)
            self.census(4, w, 2, 3.5+.25+4.+.25-.5)

    def test_square_root_link_weights(self):
        # 300 and 1200 Mbit reach 31->30 at t=4. At 200:100 Mbit/s
        # A spends 1.5 s, B spends 1.5+1050/300=5 s before phase 1.
        with self.world(5) as w:
            y = self.step(w, layout(30))
            self.resource(y, 1, 32+61, 1., .5)
            self.resource(y, 21, 32+61, 4., 1.)
            self.census(5, w, 2, 6.+9.5)

    def test_equal_uplink_sharing_for_unequal_sizes(self):
        # Both at AP 31. 300/900 Mbit finish at 2 and 4 s under equal
        # sharing. Both stages use local CPU, with no downlink or return.
        with self.world(6) as w:
            y = self.step(w, layout())
            self.assertAlmostEqual(y['dwell'][2992+31], 6., delta=TOL)
            self.assertAlmostEqual(y['dwell'][704:2992].sum(), 0., delta=TOL)
            self.census(6, w, 2, 3.+5.)

    def test_handoff_rate_change_new_layout_and_fork(self):
        with self.world(7, 2) as w:
            y0 = self.step(w, layout(30))
            self.assertEqual((y0['age'], y0['pending']), (4.5, 2))
            self.resource(y0, 0, 31, 1., 0.)
            s = w.observe()
            self.assertEqual(s['nodes'][31, 0], 16.)
            self.assertEqual(s['stages'][0, 3], 100.)
            # A has 16 remaining, B has .5 s of first hop and then 24.
            for i, r, expect in [(0, 31, [1, 1, 0, 0]), (20, 31, [0, 0, 1, 1.5]),
                                 (20, 32+2, [1, .5, 0, 0])]:
                np.testing.assert_allclose(s['carry'][i, r], expect, rtol=0., atol=TOL)
            with w.fork() as twin:
                y = self.step(w, layout(29, 29))
                repeat = self.step(twin, layout(29, 29))
                for key in y:
                    np.testing.assert_array_equal(y[key], repeat[key], err_msg=key)
                np.testing.assert_array_equal(w.fingerprint(), twin.fingerprint())
                self.assertEqual(w.latencies(), twin.latencies())
            # A still has its 24-unit admission weight at B's arrival.
            # Pool speed 16. CPU completions +1.5 and +2.5; final stage
            # uses the new site but original 75 Mbit and 4 Gcycles.
            self.resource(y, 0, 31, 1., .5)
            self.resource(y, 20, 31, 1.5, .5)
            for i in (0, 20):
                self.assertEqual(y['completed_stage'][i, 31], 1.)
                self.assertEqual(y['od'][i+1, 31, 29], 1.)
                self.resource(y, i+1, 29, .25, 0.)
            self.census(7, w, 2, 4.5+2.+3.)

    def test_natural_tail_keeps_last_frame_and_deployment(self):
        # Same first period as case 7. At rate 8, the two first stages
        # leave at +3.5/+5. Last transfer+CPU takes .25+.5 s each.
        with self.world(8) as w:
            y = self.step(w, layout(30))
            self.assertEqual(y['boundary_pending'], 2)
            self.assertEqual(y['completed_stage'].sum(), 0.)
            self.assertAlmostEqual(y['boundary_dwell'].sum(), 4.5, delta=TOL)
            self.assertAlmostEqual(y['tail'], 10., delta=TOL)
            self.assertAlmostEqual(y['time'], 7205.75, delta=TOL)
            self.census(8, w, 2, 14.5)

    def test_link_and_destination_survive_boundary(self):
        with self.world(9, 2) as w:
            y0 = self.step(w, layout(30))
            self.resource(y0, 1, 32+61, 2./3, 1./3)
            self.resource(y0, 21, 32+61, 1./3, 2./3)
            s = w.observe()
            for i, left in [(1, 1./3), (21, 11./3)]:
                np.testing.assert_allclose(s['carry'][i, 32+61], [1, left, 0, 0], rtol=0., atol=TOL)
                np.testing.assert_allclose(s['carry'][i, 30], [0, 0, 1, .25], rtol=0., atol=TOL)
            y = self.step(w, layout(29, 29))
            self.assertEqual(y['od'].sum(), 0.)
            self.assertEqual(y['completed_stage'][:, 30].sum(), 2.)
            self.resource(y, 1, 32+61, 1./3, 1./6)
            self.resource(y, 21, 32+61, 11./3, 1./3)
            self.census(9, w, 2, 10.+.75+4.25)

    def test_left_closed_dispatch_boundary(self):
        # A CPU finishing at t=7200 still belongs to the live inventory
        # before stepping. Its next stage is dispatched under the new layout.
        with self.world(10, 2) as w:
            y0 = self.step(w, layout())
            self.assertEqual(y0['boundary_pending'], 1)
            self.assertEqual(y0['completed_stage'].sum(), 0.)
            self.assertEqual(y0['od'].sum(), 1.)
            y = self.step(w, layout(30, 30))
            self.assertEqual(y['od'][1, 31, 30], 1.)
            self.census(10, w, 1, 3.+1.+.25)

    def test_late_wired_arrival_keeps_original_weight(self):
        # First 1200 Mbit hop at t=3, second at 4.5. The former has 750
        # remaining at 4.5 but still gets exactly half until 9.5.
        with self.world(11) as w:
            y = self.step(w, layout(30))
            for i in (1, 21):
                self.resource(y, i, 32+61, 4., 2.5)
            self.census(11, w, 2, 10.+11.5-1.5)


if __name__ == '__main__':
    unittest.main()
