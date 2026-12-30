"""REBUILD199 empty-site bound. Run from the project root with
python -B -m simulation.cold199

Only a 900 s warm engine prefix is used to authenticate the arrival replay.
The cold bound is independent of the warm arm and uses no simulated delays.
All artifacts are private, initially absent, and share the last link of bw.
Order businesses by the time at which every stage of each has been downloaded
at least once. By that point the ingress has served at least the sum of one
copy of each prefix artifact. Even with preemption, parallelism and perfect
foresight, each request must respect both its own service floor and that
prefix release. Minimize the excess over the floor across all prefix orders.
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, permutations
import argparse
import ctypes
import json
import math
from pathlib import Path
import struct

import numpy as np

from simulation.control199 import choose
from simulation.world199 import make
from training.physical199 import Engine, ROOT, observation, revision, save

SEED = 1994101
ORIGIN = 'd7d02844ce93b357518d1353d8c8ed10f26887c0'
MASK = (1 << 64) - 1
US = 1_000_000
OUT = ROOT / 'cold_port'


def _get_fma():
    # The frozen x86-64 Zig -O3 DLL contracts multiply-adds. Three upload
    # timestamps in this prefix differ if the two upload expressions are
    # evaluated with separate rounded operations. Mirror the build exactly.
    if hasattr(math, 'fma'):
        return math.fma
    import os
    lib = ctypes.CDLL('ucrtbase' if os.name == 'nt' else None)
    fn = lib.fma
    fn.argtypes = (ctypes.c_double,) * 3
    fn.restype = ctypes.c_double
    return fn


fma = _get_fma()


class SplitMix:
    def __init__(self, seed):
        self.x = seed & MASK

    def u(self):
        self.x = (self.x + 0x9e3779b97f4a7c15) & MASK
        z = self.x
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
        z ^= z >> 31
        return ((z >> 12) + .5) * (2.0 ** -52)


def replay(w, end):
    rng = SplitMix(SEED * 29 + 17)
    work = (w['work'].min(axis=1) / w['p']).tolist()
    inputs = w['inputs'].tolist()
    offsets = w['offset'].tolist()
    digest = 0
    chunks = []
    for start in range(0, end, 900):
        # Match the engine's ordered, scalar cumulative sum and discard
        # the exponential overshoot at each external 900 s change.
        dist = list(accumulate(w['demand'][start // 900].ravel().tolist()))
        rate = dist[-1]
        t = float(start)
        while rate > 0:
            t -= math.log(rng.u()) / rate
            if t >= min(start + 900, end):
                break
            slot = bisect_right(dist, rng.u() * rate)
            b = slot % 8
            u = rng.u()
            size = .5 + math.sqrt(.5*u) if u < .5 else 1.5 - math.sqrt(.5*(1-u))
            eps, factors = [], []
            for _ in range(3):
                eps.append(fma(.3, rng.u(), .85))
                factors.append(fma(.4, rng.u(), .8))
            payload = size * inputs[b]
            upload = fma(.008, rng.u(), .004) + payload*(8.*1048576.e-6)/fma(80., rng.u(), 40.)
            stamp = t + upload
            lower = upload
            for k, i in enumerate(range(offsets[b], offsets[b+1])):
                lower = fma(work[i] * size, eps[k], lower)
            bits = struct.unpack('<Q', struct.pack('<d', stamp))[0]
            digest = ((digest ^ bits ^ slot ^ rng.x) * 0x100000001b3) & MASK
            chunks.append((t, slot, size, eps, factors, upload, stamp, lower))
        if start == 0:
            check = dict(hash_hi=digest >> 32, hash_lo=digest & 0xffffffff,
                         requests=len(chunks))
    data = np.array(chunks, dtype=[('arrival_s', '<f8'), ('slot', '<i4'),
                                  ('size', '<f8'), ('eps', '<f8', 3), ('factor', '<f8', 3),
                                  ('upload_s', '<f8'), ('stamp_s', '<f8'), ('floor_s', '<f8')])
    return data, check


def engine_check(w, dll, reuse):
    path = OUT / f'engine_{SEED}.json'
    fingerprint = sha256(dll.read_bytes()).hexdigest()
    if reuse:
        info = json.loads(path.read_text(encoding='utf8'))
        if info['dll_sha256'] != fingerprint or info['seed'] != SEED:
            raise ValueError('incompatible reference engine')
        return info
    if path.exists():
        raise FileExistsError(f'{path} already exists. Use --reuse-check.')
    h = Engine(w, SEED * 29 + 17, dll)
    try:
        rec = h.run(choose('speed', observation(w)), 900, warm=True, drain=False)
        check = dict(hash_hi=int(rec['meta'][6]), hash_lo=int(rec['meta'][7]),
                     requests=int(rec['stats'][:, 0].sum()))
        info = dict(seed=SEED, sha=revision(), dll_sha256=fingerprint, check=check,
                    arm='speed', seconds=900, warm=True, drain=False,
                    seen=rec['seen'].astype(int).tolist(),
                    floor_s=rec['stats'][:, 23].tolist(), upload_s=rec['stats'][:, 3].tolist())
        save(path, info)
        return info
    finally:
        h.close()


def releases(w):
    routes = w['routes']
    if not (np.all(routes[-1, :, -1] == 1) and np.all(routes[:-1, :, -1] == 0)):
        raise ValueError('artifact path must consume the external ingress')
    if w['nominal_bw'][-1] != 25e9 / (8 * 2**20):
        raise ValueError('expected one nominal 25 Gbit/s ingress')
    offsets = w['offset'].tolist()
    by_business = [sum(map(Fraction, w['s'][i:j].tolist())) * 1024
                   for i, j in zip(offsets, offsets[1:])]
    assert len(by_business) == 8 and offsets[0] == 0 and offsets[-1] == len(w['s'])
    caps = list(map(Fraction, w['bw'][:4, -1].tolist()))
    earliest_us = [0]
    for mask in range(1, 256):
        remaining = sum(v for i, v in enumerate(by_business) if mask & (1 << i))
        for frame, cap in enumerate(caps):
            if remaining <= 300 * cap:
                # Treat stored binary64 capacities and sizes as exact inputs.
                earliest_us.append(math.floor((300 * frame + remaining / cap) * US))
                break
            remaining -= 300 * cap
        else:
            # Truncating the time cannot increase the bound.
            earliest_us.append(1200 * US)
    return earliest_us, [float(v) for v in by_business], [float(v) for v in caps]


def costs(data, release):
    # Round completion floors up, releases down. Add an extra microsecond
    # per request for floating-point evaluation of its service floor.
    deadline = np.ceil(np.nextafter((data['arrival_s'] + data['floor_s']) * US,
                                    np.inf)).astype(np.int64) + 1
    table = [[0] * 8 for _ in release]
    counts = [[0] * 8 for _ in release]
    for b in range(8):
        d = np.sort(deadline[data['slot'] % 8 == b])
        sums = np.r_[np.int64(0), d.cumsum(dtype=np.int64)]
        for m, tau in enumerate(release):
            k = int(np.searchsorted(d, tau, side='left'))
            counts[m][b] = k
            table[m][b] = k * tau - int(sums[k])
    return table, counts


def optimize(table):
    best = [0] * 256
    last = [-1] * 256
    for m in range(1, 256):
        best[m], last[m] = min((best[m ^ (1 << b)] + table[m][b], b)
                               for b in range(8) if m & (1 << b))
    order, m = [], 255
    while m:
        b = last[m]
        order.append((m, b))
        m ^= 1 << b
    order.reverse()
    # Exhaustively check the subset recurrence with all 40,320 orders.
    def evaluate(perm):
        s = mask = 0
        for b in perm:
            mask |= 1 << b
            s += table[mask][b]
        return s
    if min(map(evaluate, permutations(range(8)))) != best[-1]:
        raise ArithmeticError('subset recurrence failed')
    return best, order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-check', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    w = make(SEED, 14)
    reference = engine_check(w, ROOT / 'physical199.dll', args.reuse_check)
    release, size, caps = releases(w)
    end = max(900, math.ceil(release[-1] / US))
    data, check = replay(w, end)
    print('prefix', check, 'engine', reference['check'], flush=True)
    if check != reference['check']:
        raise ValueError('prefix digest mismatch')
    prefix = data[data['arrival_s'] < 900]
    seen = np.bincount(prefix['slot'], minlength=8*len(w['ram'])).reshape(-1, 8)
    np.testing.assert_array_equal(seen, reference['seen'])
    for key in ('floor_s', 'upload_s'):
        total = np.bincount(prefix['slot'] % 8, weights=prefix[key], minlength=8)
        np.testing.assert_allclose(total, reference[key], rtol=1e-12, atol=1e-10)
    table, counts = costs(data, release)
    best, order = optimize(table)
    result = dict(seed=SEED, arrival_seed=SEED * 29 + 17, origin=ORIGIN, sha=revision(),
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  dll_sha256=reference['dll_sha256'], check_900s=check,
                  verified=['upload_digest', 'counts_by_slot', 'floor_by_business', 'upload_by_business'],
                  replay_seconds=end, replay_requests=len(data),
                  prefix_counts=np.bincount(data['slot'] % 8, minlength=8).tolist(),
                  ingress_mib_s=caps, frame_s=300, one_set_mib=size,
                  all_one_set_mib=sum(size), all_release_lower_s=release[-1]/US,
                  dp_exhaustive_orders=40320, extra_request_us=best[-1],
                  extra_request_s=best[-1]/US,
                  full_mean_floor_ms='1000 * (sum_of_all_request_floor_s + extra_request_s) / all_requests',
                  scope='Empty site at first arrival epoch. One private copy per stage via the shared ingress. '
                        'Additional bound over service floor, not a difference from measured warm delay.',
                  witness=[dict(mask=m, business='ABCDEFGH'[b], release_lower_s=release[m]/US,
                                contributing_requests=counts[m][b], extra_request_s=table[m][b]/US)
                           for m, b in order])
    np.savez_compressed(OUT / f'prefix_{SEED}.npz', requests=data, release_us=release,
                        excess_us=table, counts=counts, best_us=best)
    save(OUT / f'bound_{SEED}.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
