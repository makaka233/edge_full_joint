"""Inventory exact duplicate results; never runs physics or removes files.

Deletion is a separate, manifest-driven PowerShell operation. The initial scan
used a conservative protection list. The user subsequently authorized removal
of historical large files; the final manifest protects all EXP114/EXP115 data.
"""
from pathlib import Path
import collections
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'runs/results'
OUT = RESULTS / 'STORAGE_CLEANUP_20261204'
PROTECTED = {'EXP093', 'EXP100', 'EXP100_JOINT', 'EXP112_FINAL'} | {
    f'EXP{n:03}' for n in range(107, 116)
}


def rel(p):
    return p.relative_to(ROOT).as_posix()


def safe(p):
    p = p.absolute()
    if not p.resolve(strict=True).is_relative_to(RESULTS.resolve()):
        raise ValueError(f'Outside results: {p}')
    for q in [p, *p.parents]:
        if q == ROOT:
            break
        if q.is_symlink() or getattr(q.stat(), 'st_file_attributes', 0) & 0x400:
            raise ValueError(f'Reparse point: {q}')
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    path = OUT / name
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def scan():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'inventory.json').exists():
        raise RuntimeError('Inventory already exists; do not overwrite audit evidence')
    tracked = set(subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0'))
    rows = []
    by_size = collections.defaultdict(list)
    for p in RESULTS.rglob('*'):
        if not p.is_file() or p.is_relative_to(OUT):
            continue
        safe(p)
        s = p.stat()
        experiment = p.relative_to(RESULTS).parts[0]
        row = dict(path=rel(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns,
                   tracked=rel(p) in tracked, protected=experiment in PROTECTED)
        rows.append(row)
        if s.st_size >= 2**20:
            by_size[s.st_size].append(p)
    write('inventory.json', rows)
    write('source_identity.json', dict(
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        branch=subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT).decode().strip(),
        status=subprocess.check_output(['git', 'status', '--porcelain=v1'], cwd=ROOT).decode('utf-8'),
        protected_experiments=sorted(PROTECTED),
        result_bytes=sum(x['bytes'] for x in rows), minimum_duplicate_scan_bytes=2**20,
        remote_recovery='origin/exp115-matched-service-training verified via GitHub API at a8927602861fb3f58a47387d6c1a2ff368f39bdf',
        remote_limitation='Git recovery does not back up ignored models or complete request ledgers.',
        started=time.strftime('%Y-%m-%d %H:%M:%S')))
    # Cheap sample filtering cannot authorize deletion. Every matched group is
    # subsequently hashed in full and must pass byte comparison before removal.
    sample_groups = collections.defaultdict(list)
    for size, files in by_size.items():
        if len(files) < 2:
            continue
        for p in files:
            with p.open('rb') as f:
                sample = f.read(65536)
                f.seek(max(0, size - 65536))
                sample += f.read(65536)
            sample_groups[(size, hashlib.sha256(sample).hexdigest())].append(p)
    duplicates = []
    hashed = 0
    for (size, _), files in sample_groups.items():
        if len(files) < 2:
            continue
        full = collections.defaultdict(list)
        for p in files:
            full[sha(p)].append(rel(p))
            hashed += size
        for digest, paths in full.items():
            if len(paths) > 1:
                duplicates.append(dict(bytes=size, sha256=digest, paths=paths))
    write('exact_duplicates.json', sorted(duplicates, key=lambda x: x['bytes'] * (len(x['paths']) - 1), reverse=True))
    models = {}
    for row in rows:
        if row['protected'] and Path(row['path']).suffix == '.pt':
            models[row['path']] = dict(bytes=row['bytes'], sha256=sha(ROOT / row['path']))
    write('protected_model_hashes.json', models)
    print(json.dumps(dict(files=len(rows), GiB=sum(x['bytes'] for x in rows)/2**30,
        duplicate_groups=len(duplicates), duplicate_excess_GiB=sum(x['bytes']*(len(x['paths'])-1) for x in duplicates)/2**30,
        protected_models=len(models), full_hash_GiB=hashed/2**30)), flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if sys.argv[1:] != ['scan']:
        raise SystemExit('Usage: python -B scripts/storage_cleanup_20261204.py scan')
    scan()
