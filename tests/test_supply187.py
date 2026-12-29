"""Independent supply and GPS checks, without requests from a training stream.

Run with python -B -m unittest tests.test_supply187 -v at the repository root.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic
import unittest

from simulation.build187 import DEFINES, NATIVE, ROOT, sha, sources

OUT = ROOT / 'supply_checks'
CPP = Path(__file__).with_name('check_supply187.cpp').resolve()


def compile_audit():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(OUT/'zig-cache'),
               ZIG_LOCAL_CACHE_DIR=str(OUT/'zig-local'), TEMP=str(OUT), TMP=str(OUT), TMPDIR=str(OUT))
    zig = 'zig.exe' if os.name == 'nt' else 'zig'
    tool = ROOT.parent/'REBUILD173'/'toolchain'/'ziglang'/zig
    cc = os.environ.get('CXX') or (str(tool) if tool.is_file() else None) or shutil.which(zig) or shutil.which('g++')
    if not cc:
        raise RuntimeError('C++17 compiler required')
    cmd = [cc]+(['c++'] if Path(cc).name in ('zig', 'zig.exe') else [])
    version = subprocess.check_output([*cmd, '--version'], text=True, env=env)
    cmd += ['-std=c++17', '-O3', '-DNDEBUG', '-I', str(NATIVE)]
    cmd += ['-D'+d for d in (*DEFINES, 'AGENTD174', 'AGENTD175', 'AGENTD179',
                             'REBUILD160_LATENCY_AUDIT', 'AGENTD181', 'AGENTD181_FINITE', 'AGENTD182')]
    cmd.append(str(CPP))
    meta = dict(command=cmd, version=version, source=sha(CPP), physical=sources())
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    exe = OUT/('check_'+key+('.exe' if os.name=='nt' else ''))
    manifest = exe.with_suffix('.json')
    if exe.exists() and manifest.exists():
        if sha(exe)!=json.loads(manifest.read_text('utf8'))['exe_sha256']:
            raise RuntimeError('unexpected executable checksum')
        return exe
    with exe.with_suffix('.log').open('wb') as log:
        subprocess.run([*cmd, '-o', str(exe)], env=env, cwd=OUT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    if sha(CPP)!=meta['source'] or sources()!=meta['physical']:
        raise RuntimeError('source change during compilation')
    manifest.write_text(json.dumps(dict(meta, exe_sha256=sha(exe)), indent=2), encoding='utf8')
    return exe


class SupplyTest(unittest.TestCase):
    def test_budget_and_events(self):
        t0 = monotonic()
        exe = compile_audit()
        t1 = monotonic()
        p = subprocess.run([str(exe)], cwd=OUT, text=True, capture_output=True)
        t2 = monotonic()
        self.assertEqual(p.returncode, 0, p.stderr+p.stdout)
        records = [json.loads(line) for line in p.stdout.splitlines()]
        self.assertEqual(len(records), 8)
        profiles, handoff, tail, checks = records[:4], records[4:6], records[6], records[7]
        self.assertEqual([r['mode'] for r in profiles], [8, 10, 11, 12])
        for p, mean in zip(profiles, (0., 2., 10., 30.)):
            self.assertEqual(p['profiles'], 2*4*32)
            self.assertLess(p['max_integral_error_Gcycles'], 1.e-5)
            self.assertAlmostEqual(p['mean_low_seconds'], mean, delta=.1)
        self.assertEqual([r['handoff_mode'] for r in handoff], [8, 11])
        self.assertNotEqual(handoff[0]['remaining_Gcycles'], handoff[1]['remaining_Gcycles'])
        self.assertGreater(tail['end_s'], 14400.)
        self.assertTrue(checks['passed'])
        result = dict(binary=exe.name, runner=sha(Path(__file__)), build_s=t1-t0, run_s=t2-t1,
                      profiles=profiles, hand_calculated_cases=3, handoff=handoff, drain=tail, **checks)
        (OUT/'check.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    unittest.main()
