"""Compare legacy text restore, frozen-source restore and untouched continuation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import json
import subprocess

import numpy as np
from comparison.d06_physical import State, connect
from comparison.env_acceptance import arrivals
from comparison.env_mix import layouts
from simulation.demand_mix import MixDemand, H

root = Path('runs/results/D08_IMPL01')
out = root/'verify-fork02'
out.mkdir(exist_ok=True)
records = {}
first_demand = MixDemand(126510)
first = arrivals(first_demand.read(0, 2), 0)
first['t'] = H-.0001
nextrows = arrivals(first_demand.read(2, 32), len(first))
nextrows['t'] += H-2
layout = layouts()

def equal(a, b):
    assert a[1] == b[1]
    np.testing.assert_array_equal(a[2], b[2])
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(x, y)

previous = None
for run in ('run02', 'run05'):
    folder = root/run
    library = folder/'physical.dll'
    lib = C.CDLL(str(library.resolve()))
    connect(lib)
    source = State(lib)
    source.deploy(layout['A'])
    source.step(first, H)
    snap = out/(run+'.snap')
    identity = source.save(snap)
    def finish(child):
        child.deploy(layout['B'])
        child.step(nextrows, H+60)
        assert not child.stopped
        return child.stat(), str(lib.review_hash(child.handle)), child.ages(2)
    def advance_one(k):
        child = source.fork(snap)
        try:
            return finish(child)
        finally:
            child.close()
    expected = advance_one(-1)
    def restore_many():
        for j in range(100):
            child = source.fork(snap)
            child.close()
        return 100
    with ThreadPoolExecutor(9) as pool:
        jobs = [pool.submit(advance_one, j) for j in range(8)]
        loop = pool.submit(restore_many)
        for job in jobs:
            equal(job.result(), expected)
        count = loop.result()
    if previous is not None:
        equal(previous, expected)
    previous = expected
    rejected = None
    if run == 'run05':
        corrupted = bytearray(snap.read_bytes())
        assert 48 <= corrupted[-1] <= 57
        corrupted[-1] = 48+(corrupted[-1]-48+1)%10
        bad = out/'changed-rng.snap'
        bad.write_bytes(corrupted)
        try:
            child = source.fork(bad)
        except RuntimeError:
            rejected = True
        else:
            child.close()
            raise AssertionError('changed RNG was accepted')
    equal(finish(source), expected)
    source.close()
    records[run] = dict(run_sha=json.loads((folder/'manifest.json').read_text())['sha'],
        dll_sha=hashlib.sha256(library.read_bytes()).hexdigest(),snapshot=identity,
        branches=8,restore_only=count,physical_seconds_each=60,
        same_untouched_source=True,same_parallel=True,same_cohorts=True,same_statistics=True,
        rejected_changed_rng=rejected,dispatch_hash=expected[1])
report = dict(review_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    old_requests=len(first),new_requests=len(nextrows),
    exact_legacy_default_vs_frozen_source=True,records=records)
(out/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(report)
