"""Policy-independent 28-day service bounds from archived H3 request populations.

python -B -m research.REBUILD192.cap_bound --out cap_bound_a

A request born in frame f either takes at least 900 s, or every service it
uses receives at most max(C_f, C_{f+1}) pointwise. The final frame's capacity
continues through drain. At these optimistic rates unit_seconds minimizes a
serial service path over all hosts per stage, preserving actual AP ingress,
directed routing, service work, and return. No deployment is generated.
The multiplier is common to all stages, so it factors out of the minimum.
Check that even 1.5 times each minimum is below 900 before summing by mark.

The resulting lower bound need not be attainable. Each request receives full
capacity independently. Cross-request resource contention, deployment, RAM,
disk, previous placements and activation are relaxed. Simultaneous individual
resource peaks may never occur. The actual-minus-bound gap only upper-bounds
possible improvement. No queue, learned model, optimizer or rollout is run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

from simulation.catalog192 import AP, B, BUS, FIRST, M, draw, key, provision
from training.bound192 import unit_seconds


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/results/REBUILD192'
SOURCES = {}
UPDATES = (48, 512)
FRAMES = 28*96
DURATION = 900.
WORD = np.uint64(0x9e3779b97f4a7c15)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(path):
    digest = sha(path.read_bytes())
    SOURCES[path.relative_to(ROOT).as_posix()] = digest
    return digest


def read(path):
    record(path)
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, allow_nan=False, indent=2, default=lambda x: x.tolist())


def mix(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return x ^ (x >> np.uint64(31))


def uniform(x):
    return ((mix(x) >> np.uint64(12)).astype(float)+.5)*2.**-52


def recover(s, history, cdf):
    """Use actual counts, not reconstructed interarrival times.

    In each frame, odd random words give interarrival gaps, even words
    select AP and business. Global request IDs determine work multipliers.
    Check every cell against the saved population. Compare archived arrival
    digests across policies separately, without asserting a new time digest.
    """
    source = np.uint64(key(s.split, s.index, 'arrival'))
    first = 0
    mass = np.zeros_like(history, dtype=float)
    for f, counts in enumerate(history):
        count = int(counts.sum())
        ix = np.arange(count, dtype=np.uint64)
        start = source ^ mix(np.array([f+31], dtype=np.uint64))[0]
        z = uniform(start+(2*ix+2)*WORD)*cdf[f, -1]
        marks = np.searchsorted(cdf[f], z, side='right')
        if not np.array_equal(np.bincount(marks, minlength=AP*B), counts.ravel()):
            raise ValueError(f'mark counts disagree in frame {f}')
        scale = .5+uniform(source ^ mix(ix+np.uint64(first+877)))
        mass[f] = np.bincount(marks, weights=scale, minlength=AP*B).reshape(AP, B)
        first += count
    assert first == history.sum()
    assert np.all((mass >= .5*history) & (mass <= 1.5*history))
    return mass


def ledger(s, u):
    label = f'h3_duration-{u}-base'
    folder = BASE/f'h3_dev_36_{u}'
    row = read(folder/f'{s.index}.json')[label][0]
    assert (row['index'], row['split'], row['steps'], row['arm'], row['nodes']) == (
        s.index, 'dev', FRAMES//8, 0, s.n)
    path = folder/f'{s.index}_{label}_0.npz'
    record(path)
    with np.load(path, allow_pickle=False) as z:
        return row, {k: z[k] for k in ('history', 'resources', 'frames', 'exposure',
                                        'pairs', 'offered', 'hist')}


def validate(s, row, a, cap, radio_work):
    f, res, hist = a['frames'], a['resources'], a['history']
    area, offered, pairs = a['exposure'], a['offered'], a['pairs']
    count = row['requests']
    assert count == hist.sum() == f[:, 1].sum() == a['hist'].sum()
    np.testing.assert_array_equal(hist.sum((1, 2)), f[:, 0])
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    assert f[-1, 23] == 0 and f[-1, 4] == row['drain']
    assert f[-1, 19] == row['elapsed_physical'] >= FRAMES*DURATION
    np.testing.assert_array_equal(res[:, 0], res[:, 5])
    np.testing.assert_array_equal(res[-AP:, 0], 2*hist.sum((0, 2)))
    np.testing.assert_array_equal(pairs[:, :, 0].sum(0), res[:s.n, 0])
    np.testing.assert_array_equal(pairs[:, :, 0].sum(1), hist.sum((0, 1))[BUS])
    assert res[:s.n, 0].sum() == f[:, 6].sum() == row['decisions']
    np.testing.assert_array_equal(offered[:, 2], cap)
    assert not offered[0, 0].any()
    work = offered[:, 1].sum(0)
    np.testing.assert_allclose(work, res[:, 1], rtol=1.e-11, atol=1.e-9)
    np.testing.assert_allclose(radio_work, res[-AP:, 1], rtol=1.e-10, atol=1.e-9)
    np.testing.assert_allclose(pairs[:, :, 1].sum(0), res[:s.n, 2], rtol=2.e-8, atol=1.e-6)
    frame_area = f[:, 3].reshape(-1, 8).sum(1)
    np.testing.assert_allclose(area.sum(1), frame_area, rtol=2.e-8, atol=1.e-7)
    exposure = area[:, :-1].sum(0)
    np.testing.assert_allclose(exposure, res[:, 2], rtol=2.e-8, atol=1.e-6)
    physical = np.add.reduceat(res[:, 2], [0, s.n, s.n+s.edges])
    np.testing.assert_allclose(physical, f[:, 8:11].sum(0), rtol=2.e-8)
    np.testing.assert_allclose(physical/count, row['cpu_wire_radio'], rtol=2.e-8)
    activation = area[:, -1].sum()
    checks = [area.sum(), f[:, 2].sum(), frame_area.sum(), physical.sum()+activation,
              f[-1, 20], f[-1, 21], f[-1, 22], row['delay']*count]
    np.testing.assert_allclose(checks, row['total'], rtol=2.e-8)
    q = dict(delay=row['delay'], total_area=row['total'], cpu_wire_radio=physical/count,
             startup=activation/count, pre_drain=int(f[-1, 4]), final=int(f[-1, 23]),
             drain_s=f[-1, 19]-f[-1, 18], visits=np.add.reduceat(res[:, 0], [0, s.n, s.n+s.edges]),
             max_radio_work_relative_error=np.max(abs(radio_work-res[-AP:, 1])/np.maximum(1., radio_work)),
             max_step_area_error=np.max(abs(area.sum(1)-frame_area)),
             max_resource_area_error=np.max(abs(exposure-res[:, 2])),
             max_total_relative_error=np.max(abs(np.array(checks)/row['total']-1.)))
    # Per-resource starts, completions, work from resource and step ledgers,
    # residency from completions, residency from time-integrated exposure.
    records = np.column_stack((res[:, 0], res[:, 5], res[:, 1], work, res[:, 2], exposure))
    return q, records


def audit(i):
    s = provision(draw('dev', i))
    runs = {u: ledger(s, u) for u in UPDATES}
    row, data = runs[512]
    history = data['history']
    count = row['requests']
    assert history.shape == (FRAMES, AP, B)
    assert row['hash'] == runs[48][0]['hash'] and row['seed'] == runs[48][0]['seed']
    np.testing.assert_array_equal(history, runs[48][1]['history'])
    cdf, caps = s.exogenous(FRAMES)
    capacity = caps.reshape(-1, 8, caps.shape[1]).sum(1)*DURATION
    mass = recover(s, history, cdf)
    traffic = s.mb[FIRST[:-1]]+s.mb[M:]
    radio_work = mass.sum(0)@traffic
    actual, detail = {}, dict(frame_counts=history.sum(1), frame_mass=mass.sum(1),
                              radio_work=radio_work)
    for u in UPDATES:
        actual[u], detail[f'resources_{u}'] = validate(s, *runs[u], capacity, radio_work)
    global_unit = unit_seconds(s, caps.max(0))
    peak = np.maximum(caps, np.vstack((caps[1:], caps[-1:])))
    local_unit = np.stack([unit_seconds(s, p) for p in peak])
    assert np.all(local_unit >= global_unit-1.e-12)
    assert 1.5*local_unit.max() < DURATION
    # Radio is mandatory. The residual is a coupled CPU and path lower
    # bound. Minimizing each stage's CPU alone yields a weaker comparison.
    radio = (mass*traffic/peak[:, -AP:, None]).sum((1, 2))
    cpu = (s.work[None, :, :]/peak[:, None, :s.n]).min(2)
    cpu_only = (np.add.reduceat(cpu, FIRST[:-1], axis=1)*mass.sum(1)).sum(1)
    joint = (mass*local_unit).sum(1)
    global_area = (mass*global_unit).sum(1)
    detail.update(frame_lower_by_business=joint, frame_global_by_business=global_area,
                  frame_radio=radio, frame_cpu_only=cpu_only)
    assert np.all(joint.sum(1)+1.e-8 >= radio+cpu_only)
    for u in UPDATES:
        y = np.array(actual[u]['cpu_wire_radio'])*count
        assert y[0] >= cpu_only.sum() and y[2] >= radio.sum()
        assert y[:2].sum() >= joint.sum()-radio.sum()
        assert actual[u]['total_area'] >= joint.sum()
    by_business = history.sum((0, 1))
    lower = dict(global_peak=global_area.sum()/count, two_frame=joint.sum()/count,
                 radio=radio.sum()/count, joint_cpu_wire=(joint.sum()-radio.sum())/count,
                 cpu_alone=cpu_only.sum()/count)
    row = dict(index=i, nodes=s.n, directed_links=s.edges, requests=count,
               arrival_digest=row['hash'], history_sha=sha(history.tobytes()),
               frame_mass_sha=sha(mass.tobytes()), supply_sha=sha(caps.tobytes()),
               max_relaxed_request_s=1.5*local_unit.max(), lower=lower, actual=actual,
               requests_by_business=by_business,
               lower_by_business=[x/n if n else None for x, n in zip(joint.sum(0), by_business)])
    return row, detail


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--out', required=True)
    name = parser.parse_args().out
    if not name.startswith('cap_bound_') or Path(name).name != name:
        raise ValueError('use a new cap_bound_* directory')
    dst = BASE/name
    if dst.exists():
        raise FileExistsError(dst)
    start = time.perf_counter()
    record(Path(__file__).resolve())
    versions = {}
    for u in UPDATES:
        folder = BASE/f'h3_dev_36_{u}'
        meta = read(folder/'run.json')
        weights = read(folder/'sources.json')
        for path in ('training/bound192.py', 'simulation/catalog192.py',
                     'simulation/edge192/engine.cpp', 'simulation/edge192/processor.hpp'):
            assert record(ROOT/path) == meta['hashes'][Path(path).name]
        assert record(BASE/f'h3_duration/w{u:05d}.pt') == weights[f'h3_duration-{u}-base']
        versions[u] = dict(dll=meta['dll'], revision=meta['revision'], weights=weights)
    assert versions[48]['dll'] == versions[512]['dll']
    rows, arrays = [], {}
    for i in range(36, 44):
        row, evidence = audit(i)
        rows.append(row)
        arrays.update({f's{i}_{k}': v for k, v in evidence.items()})
        print(i, row['requests'], row['lower']['global_peak'], row['lower']['two_frame'],
              row['actual'][512]['delay'], flush=True)
    count = sum(r['requests'] for r in rows)
    summary = dict(
        requests=count, versions=versions, systems=rows,
        lower={k: sum(r['requests']*r['lower'][k] for r in rows)/count for k in rows[0]['lower']},
        delay={u: sum(r['actual'][u]['total_area'] for r in rows)/count for u in UPDATES},
        checks='48 and 512 share archived arrival hashes and identical per-frame AP/business counts. '
               'Even random words reproduce every mark count and actual size multipliers reproduce '
               'individual AP work. No independent interarrival timestamp hash is claimed. '
               'All integrated capacity records agree exactly. Full drain and area checks passed.',
        limits=__doc__, units='Seconds per request, except raw counts, seconds of accumulated area, '
                              'physical drain seconds, service work and dimensionless errors.',
        evidence='Per system, frame arrays index arrivals by business where applicable. Resources '
                 'are CPU, directed wire, AP. Columns: visits, completions, work, step-ledger work, '
                 'sum of residence durations, integrated exposure.',
        seconds=time.perf_counter()-start)
    dst.mkdir()
    np.savez_compressed(dst/'evidence.npz', **arrays)
    write(dst/'sources.json', SOURCES)
    write(dst/'summary.json', summary)
    print(dst, count, summary['lower'], summary['delay'], summary['seconds'])


if __name__ == '__main__':
    main()
