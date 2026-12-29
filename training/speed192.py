"""Isolated REBUILD192 single-resident processor verification and replay timing."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from simulation import world192 as baseline
from simulation.catalog192 import draw, key, provision
from simulation.world192 import OUT, SRC, STEP
from training.management192 import config
from training.run192 import start, write


HEADER = SRC/'experimental'/'solo.hpp'
BUILDS = OUT/'speed_native'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text('utf8'))


def sources():
    paths = sorted(p for p in SRC.iterdir() if p.suffix in ('.hpp', '.cpp'))
    return {p.relative_to(SRC).as_posix(): sha(p) for p in paths + [HEADER]}


def build(probe=None):
    """Never build into the normal cache. Incomplete builds are retained."""
    zig = OUT.parent/'REBUILD173/toolchain/ziglang/zig.exe'
    compiler = [str(zig), 'c++'] if zig.is_file() else [os.getenv('CXX') or shutil.which('g++')]
    flags = ['-O3', '-std=c++17', '-DNDEBUG']
    name = 'probe.exe' if os.name == 'nt' else 'probe'
    if probe is None:
        flags += ['-shared'] if os.name == 'nt' else ['-shared', '-fPIC']
        name = 'solo.dll' if os.name == 'nt' else 'solo.so'
    flags += ['-include', str(HEADER)]
    files = sources()
    info = dict(files=files, compiler=compiler, flags=flags,
                version=subprocess.check_output(compiler+['--version'], text=True),
                probe=hashlib.sha256(probe.encode()).hexdigest() if probe else None)
    token = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:20]
    BUILDS.mkdir(exist_ok=True, parents=True)
    for manifest in sorted(BUILDS.glob(token+'_*/manifest.json')):
        binary = manifest.parent/name
        meta = read(manifest)
        if meta['inputs'] != info or sha(binary) != meta['sha']:
            raise ArithmeticError('independent build fingerprint')
        return binary
    dest = Path(tempfile.mkdtemp(dir=BUILDS, prefix=token+'_'))
    binary = dest/name
    if probe is None:
        units = [str(SRC/f) for f in files if f.endswith('.cpp')]
    else:
        src = dest/'probe.cpp'
        src.write_text(probe, encoding='utf8')
        units = [str(src)]
    cmd = compiler+flags+units+['-o', str(binary)]
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(BUILDS/'local'),
               ZIG_GLOBAL_CACHE_DIR=str(BUILDS/'global'), TMP=str(dest),
               TEMP=str(dest), TMPDIR=str(dest))
    log = dest/'compile.log'
    with log.open('xb') as f:
        result = subprocess.run(cmd, cwd=dest, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(log.read_text('utf8', errors='replace')[-3000:])
    if sources() != files:
        raise ValueError('sources changed during compilation')
    write(dest/'manifest.json', dict(inputs=info, command=cmd, sha=sha(binary)))
    return binary


def independent():
    """Separate module globals and ctypes binding, no patching the active engine."""
    binary = build()
    spec = importlib.util.spec_from_file_location('_solo_world192', baseline.__file__)
    other = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(other)
    other.compile_lib = lambda: binary
    if other.load()._handle == baseline.load()._handle:
        raise ArithmeticError('expected two distinct libraries')
    return other


def equal(actual, expected, context='replay'):
    for k in expected:
        a, b = np.asarray(actual[k]), np.asarray(expected[k])
        if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
            raise ArithmeticError(f'{context}: {k} not bitwise identical')


def replay(engine, estate, external, matrices, *, management=None, neural=None, count=STEP):
    """Time only World.advance. Capture each observable boundary outside the timer."""
    elapsed = 0
    data = {k: [] for k in ('x', 'pins', 'residual', 'cached', 'digest', 'offered',
                             'step_resources', 'step_pairs')}
    with engine.World(estate, count*len(matrices), tape=external,
                      management=management, neural=neural) as w:
        for x in matrices:
            initial = w.residual[:, 1].copy()
            t = time.perf_counter_ns()
            w.advance(x, count)
            elapsed += time.perf_counter_ns()-t
            for k in ('pins', 'residual', 'cached', 'digest'):
                data[k].append(getattr(w, k).copy())
            data['x'].append(w.previous.copy())
            data['step_resources'].append(w.last[0])
            data['step_pairs'].append(w.last[1])
            capacity = w.caps[w.t-count:w.t].sum(0)*900.
            data['offered'].append(np.stack((initial, w.last[0][:, 1], capacity)))
        result = {k: np.stack(v) for k, v in data.items()}
        result.update(history=w.history, frames=w.out, hist=w.hist, pulls=np.asarray(w.pulls),
                      resources=w.resources_sum, pairs=w.pairs_sum, exposure=np.asarray(w.exposure))
        a, b, c = result['offered'].transpose(1, 0, 2)
        result['measured'] = ((a+b)/c)[:, :estate.n+estate.edges]
        equal(result, dict(x=matrices), 'execution')
        return result, elapsed, w.summary()


PHYSICAL = ('x', 'history', 'frames', 'hist', 'pulls', 'resources', 'pairs',
            'exposure', 'measured', 'offered')


def fingerprint(arrays):
    return {k: hashlib.sha256(np.asarray(a).tobytes()).hexdigest() for k, a in arrays.items()}


def check_summary(row, saved):
    for name, value in row.items():
        if value != saved[name]:
            raise ArithmeticError(f'physical summary differs: {name}')


def archived(folder, source, group, other):
    """Check the fixed H3-160 deployment records without reselecting actions."""
    expected = read(source/'summary.json')['results'][group]
    if expected['cases'] != 12:
        raise ValueError('incomplete archive')
    requests = 0
    with (folder/'archive.jsonl').open('x', encoding='utf8') as log:
        for i in range(12):
            path = source/f'{i}_{group}_0.npz'
            row = read(source/f'{i}.json')[group][0]
            if (row['split'], row['index'], row['arm'], row['steps']) != ('dev', i, 0, 12):
                raise ValueError('unexpected archive identity')
            s = provision(draw('dev', i))
            tape = s.exogenous(row['steps']*STEP)
            with np.load(path, allow_pickle=False) as z:
                saved = {k: z[k] for k in PHYSICAL}
            a, old_ns, old = replay(baseline, s, tape, saved['x'], management=config(s, 100.))
            b, new_ns, new = replay(other, s, tape, saved['x'], management=config(s, 100.))
            equal(a, saved, path.name)
            equal(b, a, 'alternate '+path.name)
            check_summary(old, row)
            check_summary(new, row)
            requests += old['requests']
            record = dict(file=path.name, sha=sha(path), original_ns=old_ns,
                          solo_ns=new_ns, physical=old, replay_hashes=fingerprint(a))
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print('archive verified', i, old['requests'], flush=True)
    if requests != expected['requests']:
        raise ArithmeticError('archive request sum differs')
    return dict(files=12, requests=requests, fields=list(PHYSICAL))


def benchmark(folder, other, policy, args):
    from training.learn192 import rollout
    actor, forecast, response, factor, _ = policy
    rows = []
    with (folder/'timings.jsonl').open('x', encoding='utf8') as log:
        for offset in range(args.systems):
            i = args.first+offset
            s = provision(draw('audit', i))
            external = s.exogenous(args.steps*STEP)
            control = SimpleNamespace(seed=key('audit', i, 'eval'), steps=args.steps, factor=factor)
            # Frozen inference with the original engine supplies one fixed
            # action sequence per audit system. No fitting or optimization.
            e = rollout(s, external, actor, forecast, response, None, 0, control)
            saved = {k: e.tape[k] for k in PHYSICAL}
            with (folder/f'audit_{i}.npz').open('xb') as f:
                np.savez_compressed(f, **e.tape)
            write(folder/f'audit_{i}.json', dict(row=e.row, external=fingerprint(
                {'cdf': external[0], 'capacity': external[1]})))
            full = None
            for repeat in range(args.repeats):
                order = [('original', baseline), ('solo', other)]
                if (offset+repeat) % 2:
                    order.reverse()
                times = {}
                for name, engine in order:
                    result, ns, summary = replay(engine, s, external, saved['x'],
                                                 management=config(s, 100.))
                    check_summary(summary, e.row)
                    equal(result, saved, f'audit {i} vs generated')
                    if full is None:
                        full = result
                    else:
                        equal(result, full, f'audit {i} vs first pass')
                    times[name] = ns
                row = dict(index=i, repeat=repeat, first=order[0][0], ns=times,
                           speedup=times['original']/times['solo'], requests=e.row['requests'],
                           hash=e.row['hash'], backlog=e.row['backlog'], delay=e.row['delay'],
                           replay_hashes=fingerprint(full))
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print('verified pair', i, repeat, order[0][0], times, round(row['speedup'], 4), flush=True)
    return rows


def summarize(rows):
    a = sum(r['ns']['original'] for r in rows)
    b = sum(r['ns']['solo'] for r in rows)
    requests = sum(r['requests'] for r in rows)
    return dict(pairs=len(rows), repeated_requests_per_engine=requests,
                seconds=[a/1e9, b/1e9], ns_per_request=[a/requests, b/requests],
                speedup=a/b, wall_reduction=1.-b/a,
                median_pair_speedup=float(np.median([r['speedup'] for r in rows])),
                solo_faster=sum(int(r['speedup'] > 1.) for r in rows))


def main(argv):
    if argv and argv[0]=='pipeline':
        from training.pipeline192 import main as pipeline
        return pipeline(argv[1:])
    import torch
    from training.validate192 import get
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    # Fixed verification workload. This command never selects a production kernel.
    for arg, value in (('source', 'h3_dev_0_160'), ('group', 'h3_duration-160-base'),
                       ('first', 19215001), ('systems', 4), ('steps', 12), ('repeats', 3)):
        parser.add_argument('--'+arg, default=value, type=type(value), choices=[value])
    args = parser.parse_args(argv)
    source = OUT/args.source
    orig = Path(baseline.load()._name)
    old_run = read(source/'run.json')
    if old_run['dll'] != orig.name or any(
            old_run['hashes'][k] != v for k, v in sources().items() if '/' not in k):
        raise ArithmeticError('archived physical version differs from current default')
    before = time.perf_counter()
    folder = start(args)
    alternate = independent()
    binary = Path(alternate.load()._name)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = get('h3_duration', 160, 'base', snapshot=True)
    if read(source/'sources.json')[args.group] != policy[-1]:
        raise ArithmeticError('unexpected checkpoint fingerprint')
    write(folder/'build.json', dict(default=orig.name, default_sha=sha(orig),
        solo=str(binary.relative_to(OUT)), manifest=read(binary.parent/'manifest.json'),
        checkpoint_sha=policy[-1], archive_revision=old_run['revision'],
        args=vars(args), timer='sum of World.advance wall ns, excludes generation and I/O'))
    archive = archived(folder, source, args.group, alternate)
    rows = benchmark(folder, alternate, policy, args)
    if Path(baseline.load()._name) != orig or sources() != read(binary.parent/'manifest.json')['inputs']['files']:
        raise ArithmeticError('physical version changed during measurement')
    system = {str(i): summarize([r for r in rows if r['index'] == i])
              for i in range(args.first, args.first+args.systems)}
    order = {k: summarize([r for r in rows if r['first'] == k]) for k in ('original', 'solo')}
    overall = summarize(rows)
    write(folder/'summary.json', dict(archive=archive, systems=system, first=order,
          timing=overall, all_bitwise_equal=True, elapsed_s=time.perf_counter()-before))
    print('verified speed', overall, flush=True)
