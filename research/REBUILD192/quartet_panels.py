"""H10 development panels. Only validate checkpoints from the registered quartet run.

python -B -m research.REBUILD192.quartet_panels --source h10_quartet --out queue_h10_quartet

One independent fit system per update, four stochastic arms. The six recorded
comparisons are three matchings of these same arms. They share one external
source and do not constitute six independent samples. Development is paired
with ext_full_1 and may not be treated as blind evaluation.
"""
import argparse
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from . import extended_panels as ep
from .panels import ROOT, OUT, sha
from .paired_runs import require
import numpy as np


SOURCE = 'h10_quartet'
QUEUE = 'queue_'+SOURCE
REFERENCE = 'ext_full_1'
SEED = 1931001
BUDGET = 1536
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
SHORT = tuple(u for u in ep.SHORT if u <= BUDGET)
LONG = tuple(u for u in ep.LONG if u <= BUDGET)
DEPENDENCIES = ('four_variance', 'paired_runs', 'learning_curves')
SCRIPTS = ('quartet_panels', 'extended_panels', 'panels', *DEPENDENCIES)
BRANCH = (b'        if entry[1:2] == ["quartet"]:\n'
          b'            from training.quartet192 import main as quartet192\n'
          b'            return quartet192(entry[2:])\n')


def train_args(source=SOURCE):
    require(source == SOURCE, 'unregistered training source')
    return ['study192', 'quartet', 'learn', '--run', source, '--seed', str(SEED),
            '--steps', '12', '--pairs', '2', '--updates', str(BUDGET), '--workers', '4']


def plan(source=SOURCE):
    """Keep the registered H7 bundling, ordering, horizons and evaluation keys."""
    require(source == SOURCE, 'unregistered source')
    for template in ep.plan(REFERENCE):
        if template['update'] <= BUDGET:
            name = template['name'].replace(REFERENCE, source, 1)
            aliases = {REFERENCE: source, template['name']: name, 'admission': 'quartet'}
            cmd = [aliases.get(token, token) for token in template['cmd']]
            yield dict(template, name=name, src=source, cmd=cmd)


@lru_cache(maxsize=96)
def tracked(revision, rel):
    return ep.digest(ep.git('show', revision+':'+rel))


def metadata(meta, args, prior=None):
    ep.metadata(meta, args, prior)
    entry, files = ep.version(meta['revision'])
    require('quartet192.py' in files and BRANCH in entry.replace(b'\r\n', b'\n'),
            'missing committed quartet driver')
    # run192.start only hashes production modules. Pin the research imports too.
    for name in DEPENDENCIES:
        rel = f'research/REBUILD192/{name}.py'
        require(sha(ROOT/rel) == tracked(meta['revision'], rel), 'quartet dependency '+rel)


def training_source(source=SOURCE):
    args = train_args(source)
    raw = (OUT/source/'run.json').read_bytes()
    train = json.loads(raw)
    metadata(train, args)
    require(sha(OUT/'native'/ep.DLL) == ep.DLL_SHA, 'physical binary')
    return train, ep.digest(raw)


def script_hashes(revision=None):
    result = {}
    for name in SCRIPTS:
        path = Path(__file__).resolve().with_name(name+'.py')
        rel = path.relative_to(ROOT).as_posix()
        result[rel] = sha(path)
        if revision:
            require(result[rel] == tracked(revision, rel),
                    'uncommitted queue source '+rel)
    return result


def domains():
    """Allow the intentional reuse of the extension dev grid and fit seed."""
    allowed = {j['name']: j['cmd'][4:] for j in (*ep.plan(), *plan())}
    trains = {src: ep.train_args(src) for src in ep.SOURCES}
    trains[SOURCE] = train_args()
    seen = 0
    for p in OUT.glob('*/run.json'):
        data = ep.pending_json(p)
        if data is None:
            raise BlockingIOError('partial run metadata '+str(p))
        # Independent offline reports also use run.json, without a study192 argv.
        args = data.get('argv', [])
        if ep.overlap(args):
            require(allowed.get(p.parent.name) == args[1:], 'unregistered dev overlap '+str(p))
        if '--seed' in args and args[args.index('--seed')+1] == str(SEED):
            require(trains.get(p.parent.name) == args[1:], 'unregistered fit overlap '+str(p))
        seen += 1
    return seen


def estate(u):
    # Same key as the first system in the corresponding ext_full_1 update.
    raw = f"192-v1/fit/{SEED}/{('estate', u, 0)}".encode()
    return int.from_bytes(bytes.fromhex(ep.digest(raw))[:8], 'little')


def committed(updates, episodes, u):
    """Audit the published prefix, ignoring only future rows. Return None while writing."""
    require(1 <= u <= BUDGET, 'checkpoint range')
    a, b = io.BytesIO(updates), io.BytesIO(episodes)
    zero = []
    for i in range(1, u+1):
        line = a.readline()
        if not line.endswith(b'\n'):
            return None
        r = json.loads(line)
        require(r['update'] == i and type(r['delta']) in (int, float) and 0 <= r['delta'] < math.inf
                and len(r['pair']) == len(PAIRS), f'bad update {i}')
        if r['delta'] == 0:
            zero.append(i)
        require(r['changed'] == i-len(zero), 'nonzero update count')
        for pair, (left, right) in zip(r['pair'], PAIRS, strict=True):
            require(pair['arms'] == [left, right] and 0 <= pair['max_error'] <= 1.e-7,
                    f'bad matching or replay {i}')
        witness = set()
        index = estate(i)
        for arm in range(4):
            line = b.readline()
            if not line.endswith(b'\n'):
                return None
            e = json.loads(line)
            require((e['seed'], e['steps'], e['split'], e['index'], e['update'], e['arm'],
                     e['observations']) == (SEED, 12, 'fit', index, i, arm, i-1)
                    and e['requests'] > 0 and type(e['hash']) is int and e['source_count'] == 1
                    and 0 <= e['integration_error'] <= 1.e-7, f'wrong fit episode {i}/{arm}')
            witness.add((e['hash'], e['requests'], e['nodes']))
        require(len(witness) == 1, f'fit source mismatch {i}')
    if u == BUDGET:
        require(not a.read() and not b.read(), 'unexpected extra training rows')
    return dict(updates=u, nonzero=u-len(zero), zero_updates=zero,
                systems=u, episodes=4*u, deployments=48*u,
                updates_sha=ep.digest(updates[:a.tell()]), episodes_sha=ep.digest(episodes[:b.tell()]))


def ledger(job):
    src, u = OUT/SOURCE, job['update']
    if not all((src/f'w{v:05d}.pt').is_file() for v in job['at']):
        return None
    try:
        result = committed((src/'updates.jsonl').read_bytes(), (src/'episodes.jsonl').read_bytes(), u)
    except (FileNotFoundError, PermissionError):
        return None
    if result is not None and u == BUDGET:
        summary = ep.pending_json(src/'summary.json')
        if summary is None:
            return None
        require(summary['changed'] == result['nonzero'] and all(
                summary[k] == result[k] for k in ('updates', 'episodes', 'deployments', 'systems')),
                'final training counts')
    return result


def ready(job):
    return job in plan() and ledger(job) is not None


def reference(job, external):
    """Compare the same estate, history, opening counts and full arrival fingerprint."""
    name = job['name'].replace(SOURCE, REFERENCE, 1)
    path = OUT/('queue_'+REFERENCE)/'events.jsonl'
    if not path.is_file():
        return None
    event = ep.last_event(path.read_bytes(), name)
    if not event or event['event'] not in ('finished', 'checked'):
        return None
    require(external == event['external'], 'different dev inputs from '+name)
    return dict(name=name, summary=event['sha'])


def check(job, train=None):
    """Verify every arm and inventory against the production settlement ledger."""
    require(job in plan(), 'unregistered panel')
    batch = ledger(job)
    require(batch is not None, 'unpublished checkpoint')
    if train is None:
        train, _ = training_source()
    else:
        metadata(train, train_args())
    dest = OUT/job['name']
    expected = ep.panel_files(job)
    require({p.name for p in dest.iterdir()} == expected, 'panel inventory')
    metadata(ep.read(dest/'run.json'), job['cmd'][4:], train)
    keys = {f'{SOURCE}-{u}-base': u for u in job['at']}
    refs = {label: sha(OUT/SOURCE/f'w{u:05d}.pt') for label, u in keys.items()}
    summary = ep.read(dest/'summary.json')
    require(ep.read(dest/'sources.json') == refs and summary['results'].keys() == keys.keys()
            and 0 <= summary['wall'] < math.inf, 'checkpoint or summary mismatch')
    rows = {k: [] for k in keys}
    external = {}
    for i in range(job['first'], job['first']+job['systems']):
        data = ep.read(dest/f'{i}.json')
        require(data.keys() == keys.keys() and all(len(v) == 1 for v in data.values()),
                'missing system or arm')
        witness = set()
        for label, (r,) in data.items():
            require((r['index'], r['split'], r['arm'], r['steps'], r['seed'], r['update'],
                     r['observations']) == (i, 'dev', 0, job['steps'], ep.eval_seed(i), None, keys[label])
                    and 0 <= r['integration_error'] <= 1.e-7, 'validation keys or number of systems')
            path = dest/f'{i}_{label}_0.npz'
            witness.add((r['hash'], r['requests'], *ep.physical(path, r)))
            rows[label].append(r)
        require(len(witness) == 1, 'external inputs differ across checkpoints')
        external[str(i)] = list(witness.pop())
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
                files=hashes, external=external, ledger=batch, reference=reference(job, external))


def complete(job):
    """Require the published result and its unchanged files, including training provenance."""
    try:
        r = ep.last_event((OUT/QUEUE/'events.jsonl').read_bytes(), job['name'])
        if not r or r['event'] not in ('finished', 'checked'):
            return False
        return all(r[k] == v for k, v in check(job).items() if k != 'reference')
    except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError):
        return False


def wait_source():
    deadline = time.monotonic()+600
    while time.monotonic() < deadline:
        if ep.pending_json(OUT/SOURCE/'run.json') is not None and (OUT/SOURCE/'w00000.pt').is_file():
            try:
                return training_source(), ep.snapshot(), domains()
            except BlockingIOError:
                pass
        time.sleep(5)
    raise TimeoutError('training run or metadata not ready')


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--source', default=SOURCE, choices=[SOURCE])
    cli.add_argument('--out', required=True, choices=[QUEUE])
    cli.parse_args(argv)
    dest = OUT/QUEUE
    require(Path.cwd() == ROOT and not dest.exists(), 'project root and unused queue required')
    (train, stamp), head, seen = wait_source()
    jobs = list(plan())
    require(not any((OUT/j['name']).exists() for j in jobs), 'occupied evaluation directory')
    hashes = script_hashes(head)
    dest.mkdir()
    started = time.monotonic()
    ep.put(dest/'plan.json', dict(source=SOURCE, jobs=jobs, pid=os.getpid(), revision=head,
        scripts=hashes, script=sha(Path(__file__)), training=stamp, training_revision=train['revision'],
        quartet_sha=train['hashes']['quartet192.py'], locked=ep.LOCK, dll_sha256=ep.DLL_SHA,
        domain_records=seen, reference=REFERENCE, development_only=True, pairs=PAIRS,
        systems_per_update=1, peers=ep.PEERS, min_memory_bytes=ep.MIN_RAM,
        min_disk_bytes=ep.MIN_DISK, wait_s=ep.WAIT, created=time.time()))

    def unchanged():
        require(sha(OUT/SOURCE/'run.json') == stamp and script_hashes() == hashes,
                'training provenance or queue changed')

    def log(job, event, **data):
        r = dict(job=job['name'], event=event, time=time.time(), **data)
        with (dest/'events.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(r, allow_nan=False)+'\n')
        print(job['name'], event, data.get('pid', ''), data.get('error', ''), flush=True)

    def run(job):
        deadline = time.monotonic()+ep.WAIT
        last, reason = '', 'checkpoint pending'
        while time.monotonic() < deadline:
            unchanged()
            prefix = ledger(job)
            if prefix is not None:
                # The old extended queues cannot see H10. Keep their shared lock
                # through child exit so another one cannot claim our live slot.
                with ep.reservation() as acquired:
                    reason = 'external reservation'
                    if acquired:
                        peers = [q for q in ep.PEERS if ep.occupied(q)]
                        ram, disk = ep.free_memory(), shutil.disk_usage(OUT).free
                        reason = f'active={peers} free_mib={ram//2**20} disk_gib={disk//2**30}'
                        if ep.capacity([True]*len(peers), ram, disk):
                            try:
                                before = ep.snapshot()
                            except ValueError as exc:
                                reason = str(exc)
                            else:
                                require(not (OUT/job['name']).exists(), 'occupied panel')
                                live = ep.version(before)[1]
                                require(all(live.get(k) == v for k, v in train['hashes'].items()),
                                        'training sources changed')
                                log(job, 'launching', revision=before, peers=peers, ram=ram, disk=disk)
                                with (dest/(job['name']+'.log')).open('xb') as stream:
                                    with subprocess.Popen(job['cmd'], cwd=ROOT, stdout=stream,
                                            stderr=subprocess.STDOUT, creationflags=getattr(
                                                subprocess, 'CREATE_NO_WINDOW', 0)) as child:
                                        log(job, 'started', pid=child.pid)
                                        require(child.wait() == 0, f'evaluation exit {child.returncode}')
                                return prefix
            if reason != last:
                log(job, 'waiting', reason=reason)
                last = reason
            time.sleep(15)
        raise TimeoutError('waiting for '+reason)

    witnesses = {}
    for job in jobs:
        try:
            prefix = run(job)
            unchanged()
            result = check(job, train)
            require(result['ledger'] == prefix, 'training prefix changed during evaluation')
            for i, value in result['external'].items():
                require(witnesses.setdefault(i, value) == value, 'changed external input')
            log(job, 'finished', **result)
        except Exception as exc:
            log(job, 'failed', error=str(exc))
            raise
    ep.put(dest/'finished.json', dict(count=len(jobs), seconds=time.monotonic()-started,
        events=sha(dest/'events.jsonl'), plan=sha(dest/'plan.json'), ledger=prefix))


if __name__ == '__main__':
    main()
