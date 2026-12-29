"""Audit only external mode-8 traffic, without stepping an agent or serving jobs.

python -B research/REBUILD186/traffic.py --run traffic
Repeat with --eval-runs NAME [NAME ...] to compare already saved period rows.
Every independent seed runs serially. Use --periods 1 --run traffic_probe for
a short check. FINAL evaluations must use their original horizon and seeds.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from simulation.build185 import DEFINES, NATIVE, sha, sources
from simulation.catalog185 import table185

BASE = ROOT / 'runs/results/REBUILD186'
CPP = Path(__file__).with_suffix('.cpp')


def folder(name):
    path = (BASE/name).resolve()
    if path.parent != BASE.resolve():
        raise ValueError('expected a direct REBUILD186 run name')
    return path


def build(out):
    zig = 'zig.exe' if os.name == 'nt' else 'zig'
    tool = BASE.parent/'REBUILD173'/'toolchain'/'ziglang'/zig
    cc = os.environ.get('CXX') or (str(tool) if tool.is_file() else None) or shutil.which(zig) or shutil.which('g++')
    if not cc:
        raise RuntimeError('C++17 toolchain required')
    cmd = [cc] + (['c++'] if Path(cc).name in ('zig', 'zig.exe') else [])
    flags = ['-std=c++17', '-O3', '-DNDEBUG', '-I', str(NATIVE)]
    flags += ['-D'+d for d in (*DEFINES, 'AGENTD174', 'AGENTD175', 'AGENTD179',
                                'REBUILD160_LATENCY_AUDIT', 'AGENTD181', 'AGENTD181_FINITE', 'AGENTD182')]
    if os.name != 'nt':
        flags.append('-pthread')
    exe = out/('traffic.exe' if os.name == 'nt' else 'traffic')
    env = dict(os.environ, TMP=str(out), TEMP=str(out), TMPDIR=str(out),
               ZIG_LOCAL_CACHE_DIR=str(out/'zig-local'), ZIG_GLOBAL_CACHE_DIR=str(out/'zig-cache'))
    args = [*cmd, *flags, str(CPP), '-o', str(exe)]
    with (out/'build.log').open('wb') as log:
        subprocess.run(args, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return exe, dict(command=args, version=subprocess.check_output([*cmd, '--version'], text=True, env=env),
                     sha256=sha(exe))


def load(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f]


def summarize(path, seed, periods, rows):
    if len(rows) != periods:
        raise ValueError(f'incomplete traffic file {path}')
    prev, n, windows = None, 0, []
    inventory = np.asarray(rows[0]['device_inventory_ap_service_5_to_7'])
    np.testing.assert_array_equal(inventory.sum(0), [136, 96, 228])
    for i, r in enumerate(rows):
        n += r['arrived']
        if (r['seed'], r['index'], r['mode'], r['cumulative_arrivals'], len(r['windows'])) != (seed, i, 8, n, 8):
            raise ValueError(f'invalid period {i}')
        np.testing.assert_array_equal(inventory, r['device_inventory_ap_service_5_to_7'])
        np.testing.assert_array_equal(np.sum([w['ap_service'] for w in r['windows']], axis=0), r['ap_service'])
        for w in r['windows']:
            if prev is not None and w['start'] != prev:
                raise ValueError('discontinuous census')
            prev = w['end']
            population, active = w['start']['population_by_origin'], w['start']['active_by_origin']
            x = np.asarray(w['ap_service'])
            by_ap = x.sum(1)
            regions = by_ap.reshape(4, 8).sum(1)
            by_service = x.sum(0)
            if (by_service[:5].sum(), by_service[5:].sum(), x.sum()) != (
                    w['human_requests'], w['device_requests'], w['arrived']):
                raise ValueError('inconsistent service or AP counts')
            windows.append(dict(seed=seed, period=i, start_s=w['start_s'], end_s=w['end_s'],
                                population_start=sum(population), active_start=sum(active),
                                human_requester_ids=w['human_requester_ids'], device_inventory=int(inventory.sum()),
                                device_requester_ids=w['device_requester_ids'], human_requests=w['human_requests'],
                                device_requests=w['device_requests'], arrived=w['arrived'], requests_per_s=w['arrived']/900,
                                hot_ap=int(by_ap.argmax()), hot_ap_count=int(by_ap.max()),
                                hot_region=int(regions.argmax()), hot_region_count=int(regions.max()),
                                **{f'population_origin_{k}': v for k, v in enumerate(population)},
                                **{f'active_origin_{k}': v for k, v in enumerate(active)},
                                **{f'requests_region_{k}': int(v) for k, v in enumerate(regions)},
                                **{f'requests_service_{k}': int(v) for k, v in enumerate(by_service)}))
    with path.with_suffix('.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(windows[0]))
        writer.writeheader()
        writer.writerows(windows)
    keys = ('population_start', 'active_start', 'human_requester_ids', 'device_requester_ids', 'requests_per_s')
    return dict(seed=seed, file=path.name, sha256=sha(path), requests=n, fingerprint=rows[-1]['fingerprint'],
                human_requester_ids_full_flow=rows[-1]['cumulative_human_requester_ids'],
                device_requester_ids_full_flow=rows[-1]['cumulative_device_requester_ids'],
                window_range={k:[min(w[k] for w in windows),max(w[k] for w in windows)] for k in keys},
                hottest_region_changes=sum(a['hot_region']!=b['hot_region'] for a,b in zip(windows,windows[1:])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='traffic')
    p.add_argument('--seeds', type=int, nargs='+', default=[186921,186922,186923])
    p.add_argument('--periods', type=int, default=168)
    p.add_argument('--eval-runs', nargs='*', default=[])
    a = p.parse_args()
    if not 1<=a.periods<=168 or not all(0<=s<2**64 for s in a.seeds) or len(a.seeds)!=len(set(a.seeds)):
        p.error('invalid horizon or seed')
    out = folder(a.run)
    out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    info = dict(mode=8, periods=a.periods, physical=sources(), traffic=sha(CPP), runner=sha(Path(__file__)),
                catalog=sha(ROOT/'simulation/catalog185.py'))
    meta = out/'manifest.json'
    table = out/'table.txt'
    if not meta.exists():
        if any(out.iterdir()):
            raise FileExistsError('choose an empty output directory or a previous traffic run')
        np.savetxt(table, table185(), fmt='%.17g')
        exe, compiler = build(out)
        meta.write_text(json.dumps(dict(info, build=compiler, table=sha(table)), indent=2), encoding='utf8')
    saved = json.loads(meta.read_text('utf8'))
    if any(saved[k]!=v for k,v in info.items()) or saved['table']!=sha(table):
        raise RuntimeError('source or profile changed, use another --run')
    results, checks = [], []
    for seed in a.seeds:
        path = out/f'm8_s{seed}.jsonl'
        if not path.exists():
            exe = out/('traffic.exe' if os.name=='nt' else 'traffic')
            if not exe.is_file() or saved['build']['sha256']!=sha(exe):
                raise RuntimeError('missing or changed audit binary')
            tmp = path.with_suffix('.partial')
            with tmp.open('wb') as f:
                subprocess.run([str(exe),str(seed),str(a.periods),str(table)], cwd=out, stdout=f, check=True)
            tmp.replace(path)
        rows = load(path)
        result = summarize(path,seed,a.periods,rows)
        results.append(result)
        for label in a.eval_runs:
            reference = folder(label)/path.name
            if reference==path:
                raise ValueError('cannot self-verify')
            actual = load(reference)
            if len(actual)!=len(rows):
                raise ValueError(f'wrong evaluation horizon {reference}')
            for r, e in zip(rows,actual):
                if any(e[k]!=r[k] for k in ('seed','mode','index','fingerprint')) or e['arrived']!=r['cumulative_arrivals']:
                    raise ValueError(f"external stream mismatch in {reference} at {r['index']}")
            checks.append(dict(run=label, seed=seed, verified_periods=len(rows), evaluation_sha256=sha(reference)))
        print(json.dumps(result), flush=True)
    report = dict(periods=a.periods, mode=8, seconds=monotonic()-start, records=results,
                  units='Seconds. Region, service and AP IDs start at zero. CSV timestamps delimit 900 s windows.',
                  census='Instantaneous origin-region population and active counts, before AP remapping.',
                  requesters='Distinct emitting IDs per interval. These counts are not additive across windows.',
                  hotspot='Maximum actual request count after remapping. Lowest index breaks ties.')
    (out/'summary.json').write_text(json.dumps(report,indent=2), encoding='utf8')
    if checks:
        (out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
