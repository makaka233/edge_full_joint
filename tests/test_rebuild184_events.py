"""Analytical clocks for the production REBUILD184 event loop with a test tape.

Run from the project root: python -B -m unittest tests.test_rebuild184_events -v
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

from simulation.build184 import DEFINES, NATIVE, ROOT, SRC
from training.flow184 import World


OUT = ROOT / 'events'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'rebuild184_events.cpp'
REPLY = 128 * 8 / 1e6 / 300  # one 128-byte hop, seconds
TABLE = np.ones((32, 8))


def compile_fixture():
    OUT.mkdir(parents=True, exist_ok=True)
    zig = 'zig.exe' if os.name == 'nt' else 'zig'
    tool = ROOT.parent / 'REBUILD173' / 'toolchain' / 'ziglang' / zig
    cc = os.environ.get('CXX') or (str(tool) if tool.is_file() else None) or shutil.which(zig) or shutil.which('g++')
    if not cc:
        raise RuntimeError('C++17 compiler required')
    command = [cc] + (['c++'] if Path(cc).name in ('zig', 'zig.exe') else [])
    version = subprocess.check_output([*command, '--version'], text=True)
    command += ['-std=c++17', '-O3', '-DNDEBUG', '-shared', '-I', str(NATIVE)]
    command += ['-D' + d for d in (*DEFINES, 'AGENTD174', 'AGENTD175', 'AGENTD179',
                                  'REBUILD160_LATENCY_AUDIT', 'AGENTD181', 'AGENTD181_FINITE', 'AGENTD182')]
    if os.name != 'nt':
        command.append('-fPIC')
    paths = sorted([FIXTURE, SRC / 'engine.cpp', *SRC.glob('*.hpp'), *NATIVE.glob('*.hpp')])
    info = dict(command=command, sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                compiler=version)
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    ext = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
    lib = OUT / ('fixture_' + key + ext)
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(OUT / 'zig-local'),
               ZIG_GLOBAL_CACHE_DIR=str(OUT / 'zig-cache'))
    manifest = lib.with_suffix('.json')
    if not (manifest.exists() and lib.exists() and
            json.loads(manifest.read_text('utf8'))['sha256'] == hashlib.sha256(lib.read_bytes()).hexdigest()):
        with lib.with_suffix('.log').open('wb') as log:
            subprocess.run([*command, str(FIXTURE), '-o', str(lib)], cwd=OUT,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        info['sha256'] = hashlib.sha256(lib.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(info, indent=2), encoding='utf8')
    return lib


def on(node):
    x = np.zeros((22, 32), np.uint8)
    x[:, node] = 1
    return x


class TestEventClocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = compile_fixture()
        cls.records = {}

    @classmethod
    def tearDownClass(cls):
        if len(cls.records) == 7:
            (OUT / 'check.json').write_text(json.dumps(dict(fixture=cls.dll.name, cases=cls.records),
                                                       indent=2), encoding='utf8')

    def census(self, case, world, expected, count):
        m = world.metrics()
        self.assertEqual((m['done'], m['arrived'], m['completed'], m['pending']), (True, count, count, 0))
        self.assertAlmostEqual(m['delay'], expected, delta=1e-9)
        self.assertAlmostEqual(m['area'], expected, delta=1e-9)
        self.assertEqual(sum(world.latencies()['histogram'].values()), count)
        self.records[case] = dict(expected=expected, delay=m['delay'], area=m['area'],
                                  end=m['time'], completed=count)

    def test_m_plus_one(self):
        # m+1 simultaneous jobs enter the same node at 2 s. With two stages
        # both on that node, first completions are m-1 at 4 s and two at 5 s.
        for case, m in [(1, 8), (2, 12)]:
            with self.subTest(m=m), World(self.dll, case, 1, table=TABLE) as w:
                y = w.step(on(31))
                for i in (0, 1):
                    self.assertEqual(y['completed_stage'][i, 31], m+1)
                    self.assertAlmostEqual(y['queue'][i, 31], 1.)
                    self.assertAlmostEqual(y['served'][i, 31], (m+1)/m)
                    self.assertAlmostEqual(y['dwell'][i*32+31], m+2)
                self.assertAlmostEqual(y['dwell'][2992:].sum(), (m+1)*(1+REPLY))
                self.census(case, w, 4*(m-1)+2*5+2*(m+1)*REPLY, m+1)

    def test_short_job_releases_worker_first(self):
        # Seven 4 s jobs and two 1 s jobs enter at 2 s. The short worker
        # finishes at 3,4,4.25,4.50. The other seven finish at 6.25.
        with World(self.dll, 3, 1, table=TABLE) as w:
            y = w.step(on(31))
            self.assertEqual(y['queue'][0, 31], 0.)
            self.assertEqual(y['queue'][20, 31], 1.)
            self.assertEqual(y['queue'][21, 31], 1.25)
            self.assertEqual(y['served'][20, 31]*8, 2.)
            self.census(3, w, 7*6.25+4.25+4.50+18*REPLY, 9)

    def test_handoff_and_fork(self):
        # Eight running, one queued and one on link 18. Old jobs retain
        # arrival-frame work. Their speeds double in period 2. Stage 0 is
        # pinned to 31, while all subsequent dispatches must target 30.
        with World(self.dll, 4, 2, table=TABLE) as w:
            y0 = w.step(on(31))
            self.assertEqual((y0['age'], y0['pending'], y0['cost']), (28.5, 10, 28.5))
            self.assertEqual((y0['queue'][0, 31], y0['served'][0, 31]), (1., 1.))
            s = w.observe()
            np.testing.assert_array_equal(s['carry'][0, 31], [9, 14, 1, 2])
            np.testing.assert_array_equal(s['carry'][0, 32+18], [1, .5, 0, 0])
            self.assertEqual(s['nodes'][31, 0], 16.)
            self.assertEqual(s['stages'][0, 3], 100.)
            with w.fork() as twin:
                y = w.step(on(30))
                replay = twin.step(on(30))
                for key in y:
                    np.testing.assert_array_equal(y[key], replay[key], err_msg=key)
                np.testing.assert_array_equal(w.fingerprint(), twin.fingerprint())
                self.assertEqual(w.latencies(), twin.latencies())
            self.assertEqual(y['od'][1, 31, 30], 10.)
            self.assertEqual(y['completed_stage'][0, 31], 10.)
            self.assertEqual(y['completed_stage'][1, 30], 10.)
            self.assertEqual((y['queue'][0, 31], y['served'][0, 31]), (2.5, 2.))
            # Link 61 (31->30): first eight wait 0..7 s, then 6 and 7 s.
            self.assertEqual(y['queue'][1, 32+61], 41.)
            self.assertEqual(y['served'][1, 32+61], 10.)
            self.assertAlmostEqual(y['served'][1, 32+60], 10*REPLY, delta=1e-10)
            self.census(4, w, 28.5+sum(range(3, 13))+30*REPLY, 10)

    def test_last_cpu_completion_exactly_at_boundary(self):
        with World(self.dll, 5, 1, table=TABLE) as w:
            y = w.step(on(31))
            self.assertEqual(y['boundary_pending'], 1)
            self.assertEqual(y['boundary_dwell'].sum(), 4.)
            self.assertAlmostEqual(y['tail'], 2*REPLY, delta=1e-10)
            self.assertAlmostEqual(y['time'], 7200+2*REPLY, delta=1e-10)
            self.assertAlmostEqual(y['dwell'][704+104+1], REPLY, delta=1e-10)
            self.assertAlmostEqual(y['dwell'][2992], 1+REPLY, delta=1e-10)
            self.census(5, w, 4.+2*REPLY, 1)

    def test_reply_crosses_boundary(self):
        with World(self.dll, 6, 2, table=TABLE) as w:
            y = w.step(on(31))
            self.assertEqual(y['completed_stage'][1, 31], 1.)
            self.assertEqual(y['completed'], 0)
            carry = w.observe()['carry']
            self.assertEqual(carry[:, :32].sum(), 0.)
            np.testing.assert_allclose(carry[1, 32+1], [1, REPLY-1.e-6, 0, 0], atol=1e-10)
            z = w.step(on(30))
            self.assertEqual(z['od'].sum(), 0.)
            self.assertAlmostEqual(z['cost'], 2*REPLY-1.e-6, delta=1e-10)
            self.census(6, w, 4.+2*REPLY, 1)

    def test_full_tail_freezes_resources(self):
        # Same first period as case 4. With no further arrivals or change of
        # frame, CPU completions are six at +4, two at +5, two at +8 s.
        with World(self.dll, 7, 1, table=TABLE) as w:
            y = w.step(on(31))
            self.assertEqual(y['boundary_pending'], 10)
            self.assertEqual(y['boundary_dwell'].sum(), 28.5)
            self.assertEqual(y['completed_stage'].sum(), 0.)
            self.assertAlmostEqual(y['tail'], 50.+20*REPLY, delta=1e-9)
            self.assertAlmostEqual(y['time'], 7208.+2*REPLY, delta=1e-10)
            self.census(7, w, 78.5+20*REPLY, 10)


if __name__ == '__main__':
    unittest.main()
