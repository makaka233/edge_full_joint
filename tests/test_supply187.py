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
import numpy as np

from simulation.build187 import DEFINES, NATIVE, ROOT, sha, sources

OUT = ROOT / 'supply_checks_mixed_keys'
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


def key_panel(rows):
    """Finite deterministic panel. Statistical sanity check, not a proof of independence."""
    def mix(x):
        x = (x ^ (x >> 30))*np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> 27))*np.uint64(0x94d049bb133111eb)
        return x ^ (x >> 31)

    def correlation(a, b):
        # Contract indicators, or per-period counts. Avoid a large float stack.
        x, y = a.astype(float, copy=False), b.astype(float, copy=False)
        return float(((x*y).mean()-x.mean()*y.mean())/(x.std()*y.std()))

    seeds = np.r_[187000:187128, 187800:187928].astype(np.uint64)
    salt = np.uint64(0x173a431b59a1cfdd)
    coord = (np.arange(168, dtype=np.uint64)[:, None]*np.uint64(0x9e3779b97f4a7c15)
             + np.arange(32, dtype=np.uint64)[None, :])
    keys = mix(seeds+salt)[:, None, None] ^ coord
    collisions = keys.size - np.unique(keys).size
    if collisions:
        raise AssertionError('duplicate contract keys')
    draw = mix(keys) >> 61
    details = {}
    for row in rows:
        mode = row['panel_mode']
        variable = draw < (1 if mode==15 else 2)
        if row['draws'] != variable.size or row['variable'] != variable.sum():
            raise AssertionError('C++ and NumPy panel disagree')
        p = .125 if mode==15 else .25
        z = float((variable.mean()-p)/np.sqrt(p*(1.-p)/variable.size))
        # Do not treat the gap between the two seed panels as an adjacent pair.
        a = variable.reshape(2, 128, 168, 32)
        adjacent = dict(seed=correlation(a[:, 1:], a[:, :-1]),
                        node=correlation(a[..., 1:], a[..., :-1]),
                        period=correlation(a[:, :, 1:], a[:, :, :-1]),
                        seed_node_count=correlation(a[:, 1:].sum(-1), a[:, :-1].sum(-1)))
        if abs(z)>6 or max(abs(adjacent[k]) for k in ('seed','node','period'))>.007 or abs(adjacent['seed_node_count'])>.035:
            raise AssertionError((mode, z, adjacent))
        details[mode] = dict(**row, observed=float(variable.mean()), expected=p, z=z, adjacent=adjacent)
    old, pairs = (seeds ^ salt)[:, None, None] ^ coord, []
    for x,y in ((187101,187102),(187921,187922),(187922,187923)):
        i,j = np.searchsorted(seeds,[x,y])
        def overlap(k):
            return int((k[i, :, :, None] == k[j, :, None, :]).sum())
        def equal_counts(k):
            c = ((mix(k[[i,j]]) >> 61)<2).sum(-1)
            return int((c[0]==c[1]).sum())
        pairs.append(dict(seeds=[x,y], positions=168*32, prior_overlap=overlap(old), overlap=overlap(keys),
                          prior_matched_counts=equal_counts(old), matched_counts=equal_counts(keys)))
    return dict(panel='187000..187127 and 187800..187927, 168 periods per seed, 32 nodes',
                distinct_keys=keys.size, duplicate_keys=collisions, per_mode=details, pairs=pairs)


class SupplyTest(unittest.TestCase):
    def test_budget_and_events(self):
        t0 = monotonic()
        exe = compile_audit()
        t1 = monotonic()
        p = subprocess.run([str(exe)], cwd=OUT, text=True, capture_output=True)
        t2 = monotonic()
        self.assertEqual(p.returncode, 0, p.stderr+p.stdout)
        records = [json.loads(line) for line in p.stdout.splitlines()]
        self.assertEqual(len(records), 20)
        profiles, handoff, tail, checks = records[:7], records[7:12], records[12:16], records[-1]
        self.assertEqual([r['panel_mode'] for r in records[16:19]], [13,14,15])
        keys = key_panel(records[16:19])
        self.assertEqual([r['mode'] for r in profiles], [8, 10, 11, 12, 13, 14, 15])
        for p, mean in zip(profiles, (0., 2., 10., 30., 10., 30., 30.)):
            self.assertEqual(p['profiles'], 2*4*32)
            self.assertLess(p['max_integral_error_Gcycles'], 1.e-5)
            # At most half a low interval of rounding per active node.
            rounding = .5 * mean * p['variable'] / max(1, p['low_segments'])
            self.assertAlmostEqual(p['mean_low_seconds'], mean, delta=rounding+1.e-6)
        self.assertEqual(profiles[4]['variable'], profiles[5]['variable'])
        self.assertTrue(0 < profiles[6]['variable'] < profiles[5]['variable'] < 256)
        self.assertEqual([r['handoff_mode'] for r in handoff], [8, 11, 13, 14, 15])
        self.assertNotEqual(handoff[0]['remaining_Gcycles'], handoff[1]['remaining_Gcycles'])
        self.assertEqual([r['tail_mode'] for r in tail], [11, 13, 14, 15])
        for row in tail:
            self.assertGreater(row['end_s'], 14400.)
            self.assertAlmostEqual(row['end_s'], row['expected_s'], delta=2.e-7)
            if row['tail_mode'] >= 13:
                self.assertGreater(abs(row['end_s']-row['redraw_contract_s']),1.e-6)
        self.assertTrue(checks['passed'])
        result = dict(binary=exe.name, runner=sha(Path(__file__)), build_s=t1-t0, run_s=t2-t1,
                      profiles=profiles, hand_calculated_cases=3, handoff=handoff, drain=tail,
                      contract_keys=keys, **checks)
        (OUT/'check.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    unittest.main()
