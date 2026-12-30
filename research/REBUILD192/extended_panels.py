"""Frozen H7 from-zero extension. Offline plan/check, no training entry point.

python -B -m research.REBUILD192.extended_panels --source ext_full_1 --out queue_ext_full_1
The parent launches training separately. New queues share an OS advisory
reservation. Legacy E-H do not cooperate; check them at each launch.
"""
import argparse
from contextlib import contextmanager
import ctypes as C
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from .panels import ROOT, OUT, sha
from .paired_runs import inspect, require
import numpy as np


LOCK = '98a3661a1e8005f0bcadbc859e657843536b5236'
DLL = '9a84bd4bcb3fb0518a67.dll'
DLL_SHA = '423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54'
ENTRY = 'training/deployment.py'
BUDGET = 3072
SEEDS = {f'ext_{kind}_{i}': 1931000+i for i in range(1, 4) for kind in ('full', 'simple')}
SOURCES = tuple(SEEDS)
SHORT = (0, 8, 24, 48, 96, 160, 256, 384, 512, 640, 768, 896, 960, 992,
         1000, 1024, 1152, 1280, 1408, 1536, *range(1664, BUDGET+1, 128))
LONG = (48, 512, 1000, 1536, 2048, 2560, BUDGET)
PANELS = {19401000: (12, 12, SHORT), 19401100: (12, 12, SHORT), 19401200: (8, 336, LONG)}
PEERS = tuple('queue_'+c for c in 'abcdefgh') + tuple('queue_'+s for s in SOURCES)
WAIT = 6*3600
MIN_RAM = 2800000*1024
MIN_DISK = 2*1024**3


def driver(source):
    require(source in SOURCES, 'unregistered source')
    return 'admission' if source.startswith('ext_full_') else 'loginlinear'


def train_args(source):
    return ['study192', driver(source), 'learn', '--run', source, '--seed', str(SEEDS[source]),
            '--steps', '12', '--pairs', '2', '--updates', str(BUDGET), '--workers', '4']


def plan(source=None):
    """Every label appears once per panel. Initial and 992 bundles match H7."""
    for src in SOURCES if source is None else (source,):
        module = driver(src)
        for u in SHORT:
            for first, (size, steps, grid) in PANELS.items():
                if u not in grid or u in (0, 8, 24, 992):
                    continue
                at = {48: [0, 8, 24, 48], 1000: [992, 1000]}.get(u, [u]) if steps == 12 else [u]
                name = f'{src}_dev_{first}_{u}'
                cmd = [sys.executable, '-B', '-m', 'training.deployment', 'study192', module,
                       'validate', '--run', name, '--source', src, '--first', str(first),
                       '--systems', str(size), '--steps', str(steps), '--workers', '2', '--at', *map(str, at)]
                yield dict(src=src, name=name, first=first, systems=size, steps=steps,
                           at=at, update=u, cmd=cmd)


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def git(*args, data=None):
    return subprocess.check_output(['git', '--no-replace-objects', *args], input=data, cwd=ROOT)


def route(locked, current):
    """Only independent lazy branches may precede the pinned study192 routes."""
    def section(s):
        a, sep, _ = s.replace(b'\r\n', b'\n').partition(b'        return study192(entry[1:])\n')
        require(sep, 'study192 boundary')
        return a
    base, now = section(locked), section(current)
    start, sep, tail = base.partition(b'        if entry[1:2] == ["loginchannels"]:\n')
    require(sep and now.startswith(start) and now.endswith(sep+tail), 'changed study192 entry')
    extra = now[len(start):-len(sep+tail)]
    seen = set()
    while extra:
        m = re.match(rb'        if entry\[1:2\] == \["([a-z][a-z0-9_]*)"\]:\n', extra)
        require(m and m[0] not in base and m[0] not in seen, 'shadowed route')
        seen.add(m[0])
        k = m[1]+b'192'
        branch = m[0]+b'            from training.'+k+b' import main as '+k+b'\n            return '+k+b'(entry[2:])\n'
        require(extra.startswith(branch), 'non-lazy routing change')
        extra = extra[len(branch):]
    return digest(now)


@lru_cache(maxsize=32)
def version(rev):
    require(re.fullmatch('[a-f0-9]{40}', rev), 'revision')
    paths = git('ls-tree', '-r', '--name-only', rev, '--', 'training', 'simulation').decode().splitlines()
    keep = re.compile(r'training/[^/]+192\.py|simulation/(catalog192\.py|world192\.py|edge192/[^/]+\.(hpp|cpp))')
    names = [ENTRY]+[p for p in paths if keep.fullmatch(p)]
    data = io.BytesIO(git('cat-file', '--batch', data=''.join(f'{rev}:{p}\n' for p in names).encode()))
    files = {}
    for p in names:
        header = data.readline().split()
        require(len(header) == 3 and header[1] == b'blob', 'missing blob '+p)
        files[p] = data.read(int(header[2]))
        require(data.read(1) == b'\n', 'truncated blob')
    entry = files.pop(ENTRY)
    return entry, {Path(p).name: digest(b) for p, b in files.items()}


def live_hashes():
    src = ROOT/'simulation/edge192'
    files = [*src.glob('*.cpp'), *src.glob('*.hpp'), *(ROOT/'training').glob('*192.py'),
             ROOT/'simulation/catalog192.py', ROOT/'simulation/world192.py']
    return {f.name: sha(f) for f in files}


def metadata(meta, cmd, prior=None):
    require(meta['argv'][1:] == cmd and meta['dll'] == DLL and not meta.get('world_dll'),
            'command or physical binary')
    base, pinned = version(LOCK)
    entry, files = version(meta['revision'])
    require(meta['hashes'] == files and all(files.get(k) == v for k, v in pinned.items()),
            'source locks or Git blobs')
    if prior is not None:
        require(all(files.get(k) == v for k, v in prior['hashes'].items()), 'changed training input')
    return route(base, entry)


def training_source(source):
    data = (OUT/source/'run.json').read_bytes()
    meta = json.loads(data)
    metadata(meta, train_args(source))
    require(sha(OUT/'native'/DLL) == DLL_SHA, 'changed DLL')
    return meta, digest(data)


def snapshot():
    """Only start a child at a committed source snapshot, not during another edit."""
    head = git('rev-parse', 'HEAD').decode().strip()
    base, locked = version(LOCK)
    entry, files = version(head)
    require(files == live_hashes() and all(files.get(k) == v for k, v in locked.items()), 'dirty 192 source')
    require(route(base, entry) == route(base, (ROOT/ENTRY).read_bytes()), 'uncommitted dispatcher')
    require(sha(OUT/'native'/DLL) == DLL_SHA, 'changed native library')
    return head


def committed(raw, u):
    """Return False on an incomplete write. Never parse beyond the requested prefix."""
    stream = io.BytesIO(raw)
    for i in range(1, u+1):
        line = stream.readline()
        if not line.endswith(b'\n'):
            return False
        r = json.loads(line)
        require(r['update'] == i and 0 < r['delta'] < math.inf and len(r['pair']) == 2
                and all(0 <= p['max_error'] <= 1.e-7 for p in r['pair']), f'bad update {i}')
    if u == BUDGET:
        require(not stream.read(), 'unexpected updates')
    return True


def pending_json(path):
    try:
        return read(path)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, PermissionError):
        return None


def ready(job):
    src, u = OUT/job['src'], job['update']
    if not all((src/f'w{v:05d}.pt').is_file() for v in job['at']):
        return False
    try:
        if not committed((src/'updates.jsonl').read_bytes(), u):
            return False
    except (FileNotFoundError, PermissionError):
        return False
    if u == BUDGET:
        summary = pending_json(src/'summary.json')
        if summary is None:
            return False
        require((summary['updates'], summary['episodes'], summary['deployments']) ==
                (BUDGET, BUDGET*4, BUDGET*48), 'incomplete final training ledger')
    return True


def eval_seed(i):
    return int.from_bytes(hashlib.sha256(f'192-v1/dev/{i}/eval'.encode()).digest()[:8], 'little')


def physical(path, row):
    """Verify terminal inventory, intervals, component costs and every deployed path."""
    _, history = inspect(row, path)
    n, steps, total = row['nodes'], row['steps'], row['total']
    with np.load(path, allow_pickle=False) as z:
        require(all(np.isfinite(z[k]).all() for k in z.files), 'nonfinite tape')
        f, x, paths, counts = (z[k] for k in ('frames', 'x', 'paths', 'count'))
        require(z['history'].shape == (8*steps, 32, 8) and z['opening'].shape == (32, 8, 2)
                and (z['opening'] >= 0).all() and (z['history'] >= 0).all(), 'observations')
        require(np.array_equal(f[:, 18], 900*np.arange(1, steps*8+1))
                and np.array_equal(f[:-1, 18], f[:-1, 19])
                and np.array_equal(f[:-1, 4], f[:-1, 23])
                and np.array_equal((f[:, 0]-f[:, 1]).cumsum(), f[:, 23])
                and f[-1, 23] == 0 and f[-1, 4] == row['drain'] and f[:, 5].max() == row['peak']
                and f[:, 6].sum() == row['decisions'] and f[:, 7].sum() == row['free'], 'inventory')
        require(np.allclose(f[:, 3].cumsum(), f[:, 21], rtol=2.e-8, atol=1.e-7)
                and np.allclose(f[:, 2].cumsum(), f[:, 20], rtol=2.e-8, atol=1.e-7)
                and np.allclose([*f[-1, 20:23], z['exposure'].sum(),
                                 z['resources'][:, 2].sum()+z['exposure'][:, -1].sum(),
                                 (sum(row['cpu_wire_radio'])+row['startup'])*row['requests']],
                                total, rtol=2.e-8, atol=1.e-7), 'cost conservation')
        require(x.shape == (steps, 22, n) and np.isin(x, (0, 1)).all() and x.any(2).all()
                and counts.shape == (steps,) and np.array_equal(x.sum((1, 2))+1, counts)
                and paths.shape == z['logp'].shape == (counts.sum(),)
                and (z['logp'] <= 1.e-10).all() and math.isclose(x.sum()/steps, row['copies']),
                'deployment inventory')
        off = 0
        for length, action in zip(counts, x, strict=True):
            end = off+int(length)
            require(paths[end-1] == action.size and
                    np.array_equal(np.sort(paths[off:end-1]), np.flatnonzero(action)), 'STOP or matrix')
            off = end
        return history, digest(z['opening'].tobytes())


def check(job, train=None):
    src = job['src']
    require(job in plan(src) and ready(job), 'job registration or checkpoint')
    if train is None:
        train, _ = training_source(src)
    else:
        metadata(train, train_args(src))
    dest = OUT/job['name']
    info, summary = read(dest/'run.json'), read(dest/'summary.json')
    metadata(info, job['cmd'][4:], train)
    keys = {f'{src}-{u}-base': u for u in job['at']}
    refs = {k: sha(OUT/src/f'w{u:05d}.pt') for k, u in keys.items()}
    require(read(dest/'sources.json') == refs and summary['results'].keys() == keys.keys(), 'checkpoints')
    expected = {'run.json', 'summary.json', 'sources.json'}
    rows = {k: [] for k in keys}
    external = {}
    for i in range(job['first'], job['first']+job['systems']):
        data = read(dest/f'{i}.json')
        expected.add(f'{i}.json')
        require(data.keys() == keys.keys() and all(len(v) == 1 for v in data.values()), 'missing system or arm')
        witness = set()
        for label, (r,) in data.items():
            path = dest/f'{i}_{label}_0.npz'
            expected.add(path.name)
            require((r['index'], r['split'], r['arm'], r['steps'], r['seed'], r['update'], r['observations']) ==
                    (i, 'dev', 0, job['steps'], eval_seed(i), None, 2*keys[label])
                    and 0 <= r['integration_error'] <= 1.e-7, 'wrong validation keys')
            witness.add((r['hash'], r['requests'], *physical(path, r)))
            rows[label].append(r)
        require(len(witness) == 1, 'different external input within bundle')
        external[str(i)] = list(witness.pop())
    require({f.name for f in dest.iterdir()} == expected, 'extra or missing panel evidence')
    for label, cases in rows.items():
        r = summary['results'][label]
        n = sum(x['requests'] for x in cases)
        require(r['cases'] == len(cases) and r['requests'] == n > 0
                and r['peak'] == max(x['backlog'] for x in cases)
                and r['severe'] == sum(x['backlog'] > 10000 for x in cases)
                and math.isclose(r['delay'], math.fsum(x['total'] for x in cases)/n, rel_tol=1.e-12)
                and math.isclose(r['median'], np.median([x['delay'] for x in cases]), rel_tol=1.e-12)
                and math.isclose(r['copies'], np.mean([x['copies'] for x in cases]), rel_tol=1.e-12),
                'panel summary')
    hashes = {f: sha(dest/f) for f in sorted(expected)}
    return dict(results=summary['results'], sha=hashes['summary.json'], seconds=summary['wall'],
                files=hashes, external=external)


def last_event(raw, job_name=None):
    """A partial tail reserves a slot. For status only published rows count."""
    if job_name is None and raw and not raw.endswith(b'\n'):
        return {'event': 'partial'}
    for line in reversed(raw.splitlines(keepends=True)):
        if not line.endswith(b'\n'):
            continue
        r = json.loads(line)
        if job_name is None or r['job'] == job_name:
            return r
    return None


def panel_files(job):
    files = {'run.json', 'sources.json', 'summary.json'}
    for i in range(job['first'], job['first']+job['systems']):
        files.add(f'{i}.json')
        files.update(f"{i}_{job['src']}-{u}-base_0.npz" for u in job['at'])
    return files


def complete(job):
    """Offline receipt. A just-written summary without a finished event is not complete."""
    try:
        src = job['src']
        d = OUT/job['name']
        record = last_event((OUT/('queue_'+src)/'events.jsonl').read_bytes(), job['name'])
        if not record or record['event'] not in ('checked', 'finished'):
            return False
        receipt = record['files']
        return (job in plan(src) and ready(job) and set(receipt) == panel_files(job)
                and record['sha'] == receipt['summary.json']
                and {f.name for f in d.iterdir()} == set(receipt)
                and all(sha(d/name) == value for name, value in receipt.items()))
    except (OSError, KeyError, ValueError, TypeError):
        return False

def free_memory():
    if os.name != 'nt':
        return os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    class Status(C.Structure):
        _fields_ = [('length', C.c_uint32), ('load', C.c_uint32),
                    ('total', C.c_uint64), ('available', C.c_uint64), ('rest', C.c_uint64*5)]
    memory = Status()
    memory.length = C.sizeof(memory)
    if not C.WinDLL('kernel32').GlobalMemoryStatusEx(C.byref(memory)):
        raise OSError('cannot establish available memory')
    return memory.available


def running(pid, stamp):
    """Conservative on access errors. Windows PID reuse is not a live reservation."""
    if type(pid) is not int or not 0 < pid < 2**32:
        return True
    if os.name != 'nt':
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except (PermissionError, OverflowError):
            return True
    api = C.WinDLL('kernel32', use_last_error=True)
    api.OpenProcess.restype = C.c_void_p
    raw = api.OpenProcess(0x101000, 0, C.c_uint32(pid))  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not raw:
        return C.get_last_error() != 87
    handle = C.c_void_p(raw)
    times = [C.c_uint64() for _ in range(4)]
    try:
        if api.WaitForSingleObject(handle, 0) == 0:
            return False
        if stamp and api.GetProcessTimes(handle, *map(C.byref, times)):
            born = times[0].value/1.e7 - 11644473600.
            return born <= stamp+2
        return True
    finally:
        api.CloseHandle(handle)


def busy(record):
    if not record or record.get('event') in ('finished', 'failed', 'checked', 'waiting'):
        return False
    if record.get('event') == 'started':
        return running(record.get('pid'), record.get('time'))
    return True  # partial write or ambiguous launch


def occupied(queue):
    try:
        return busy(last_event((OUT/queue/'events.jsonl').read_bytes()))
    except FileNotFoundError:
        return False
    except (ValueError, OSError, KeyError, TypeError):
        return True


def capacity(peers, ram, disk):
    return sum(peers) < 2 and ram >= MIN_RAM and disk >= MIN_DISK


@contextmanager
def reservation():
    """Kernel-owned lock covers peer observation through publishing child PID."""
    file = OUT/'extended_dispatch.lock'
    require(not file.is_symlink() and file.resolve().parent == OUT.resolve(), 'unexpected lock path')
    try:
        fd = os.open(file, os.O_CREAT | os.O_RDWR, 0o600)
    except PermissionError:
        yield False
        return
    try:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            yield False
        else:
            yield True
    finally:
        os.close(fd)  # also released if the queue dies. Never unlink a peer's lock.


def overlap(args):
    if '--first' not in args or '--systems' not in args:
        return False
    start = int(args[args.index('--first')+1])
    stop = start+int(args[args.index('--systems')+1])
    return any(start < i+n and i < stop for i, (n, _, _) in PANELS.items())


def domains():
    """Block prior panel reuse outside this exact registered six-unit comparison."""
    allowed = {j['name']: j['cmd'][4:] for j in plan()}
    seen = 0
    for p in OUT.glob('*/run.json'):
        meta = pending_json(p)
        if meta is None:
            # A peer may be in start(). Retry rather than accepting missing evidence.
            raise BlockingIOError('partial run metadata '+str(p))
        args = meta.get('argv', [])
        if overlap(args):
            require(allowed.get(p.parent.name) == args[1:], 'validation range already used '+str(p))
        if '--seed' in args and args[args.index('--seed')+1] in {str(v) for v in SEEDS.values()}:
            require(p.parent.name in SOURCES and args[1:] == train_args(p.parent.name),
                    'training seed previously used '+str(p))
        seen += 1
    return seen


def put(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, allow_nan=False, indent=2)


def wait_source(source):
    deadline = time.monotonic()+600
    while time.monotonic() < deadline:
        if pending_json(OUT/source/'run.json') is not None and (OUT/source/'w00000.pt').is_file():
            try:
                return training_source(source), snapshot(), domains()
            except BlockingIOError:
                pass
        time.sleep(5)
    raise TimeoutError('source or version metadata unavailable')


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--source', required=True, choices=SOURCES)
    cli.add_argument('--out', required=True)
    args = cli.parse_args(argv)
    source, dest = args.source, OUT/args.out
    require(Path.cwd() == ROOT and args.out == 'queue_'+source and not dest.exists(),
            'project root and unused canonical queue name required')
    (train, stamp), head, seen = wait_source(source)
    jobs = list(plan(source))
    require(not any((OUT/j['name']).exists() for j in jobs), 'panel name already occupied')
    dest.mkdir()
    script = sha(Path(__file__))
    started = time.monotonic()
    put(dest/'plan.json', dict(source=source, jobs=jobs, pid=os.getpid(), revision=head,
         script=script, training=stamp, training_revision=train['revision'], domain_records=seen,
         locked=LOCK, dll_sha256=DLL_SHA, peers=PEERS, min_memory_bytes=MIN_RAM,
         min_disk_bytes=MIN_DISK, wait_s=WAIT, created=time.time()))

    def log(job, event, **data):
        r = dict(job=job['name'], event=event, time=time.time(), **data)
        with (dest/'events.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(r, allow_nan=False)+'\n')
        print(job['name'], event, data.get('pid', ''), data.get('error', ''), flush=True)

    def unchanged():
        require(sha(OUT/source/'run.json') == stamp and sha(Path(__file__)) == script,
                'training provenance or queue changed')

    def launch(job):
        deadline = time.monotonic()+WAIT
        last, reason = '', 'checkpoint pending'
        while time.monotonic() < deadline:
            unchanged()
            if ready(job):
                with reservation() as acquired:
                    reason = 'external reservation'
                    if acquired:
                        peers = [q for q in PEERS if q != args.out and occupied(q)]
                        ram = free_memory()
                        disk = shutil.disk_usage(OUT).free
                        reason = f'active={peers} free_mib={ram//2**20} disk_gib={disk//2**30}'
                        if capacity([True]*len(peers), ram, disk):
                            try:
                                before = snapshot()
                            except ValueError as exc:
                                reason = str(exc)
                            else:
                                require(not (OUT/job['name']).exists(), 'unexpected existing panel')
                                current = version(before)[1]
                                require(all(current.get(k) == v for k, v in train['hashes'].items()),
                                        'training inputs changed')
                                log(job, 'launching', revision=before, peers=peers, ram=ram, disk=disk)
                                with (dest/(job['name']+'.log')).open('xb') as stream:
                                    child = subprocess.Popen(job['cmd'], cwd=ROOT, stdout=stream,
                                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                                log(job, 'started', pid=child.pid)
                                return child
            if reason != last:
                log(job, 'waiting', reason=reason)
                last = reason
            time.sleep(15)
        raise TimeoutError('waiting for '+reason)

    external = {}
    for job in jobs:
        child = None
        try:
            child = launch(job)
            code = child.wait()  # no deadline or cancellation during natural settlement
            require(code == 0, f'evaluation exit {code}')
            unchanged()
            result = check(job, train)
            for key, value in result['external'].items():
                require(external.setdefault(key, value) == value, 'external input changed across checkpoints')
            log(job, 'finished', **result)
        except Exception as exc:
            # A live child still owns its reservation even if the controller failed.
            if child is None or child.poll() is not None:
                log(job, 'failed', error=str(exc))
            raise
    put(dest/'finished.json', dict(count=len(jobs), seconds=time.monotonic()-started,
                                   events=sha(dest/'events.jsonl'), plan=sha(dest/'plan.json')))


if __name__ == '__main__':
    main()
