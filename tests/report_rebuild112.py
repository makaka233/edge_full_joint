"""Static REBUILD112 audit. No environment creation, rollout or policy."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import comb, prod
from pathlib import Path
import json
import runpy
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.environment import CURRENT_ENGINE, load_library, read_catalog, read_routes
import report_rebuild99 as history

QUOTAS = runpy.run_path("tests/verify_rebuild111.py")["QUOTAS"]
CAPS = tuple(QUOTAS)


def combinations(n):
    for g in combinations_with_replacement(range(len(CAPS)), n):
        if all(g.count(i) <= QUOTAS[CAPS[i]] for i in set(g)):
            yield g


def usage(amounts, types):
    return tuple(sum(a*d[j] for a, d in zip(amounts, types)) for j in range(2))


def fits(a, b):
    return all(x <= y for x, y in zip(a, b, strict=True))


@lru_cache(None)
def total(g):
    return tuple(sum(CAPS[i][j] for i in g) for j in range(2))


def group_checks(need):
    types = sorted(set(need), reverse=True)
    sizes = tuple(need.count(t) for t in types)
    assert sizes == (2, 3, 3, 2, 3, 3, 6) and types[-1] == (2, 4)
    full = usage(sizes, types)
    patterns = []
    for cap in CAPS:
        limits = [range(1+min(s, cap[0]//r, cap[1]//d)) for s, (r, d) in zip(sizes, types)]
        feasible = [p for p in product(*limits) if fits(usage(p, types), cap)]
        patterns.append(sorted(feasible, key=lambda p: (sum(p[:-1]), sum(p)), reverse=True))
    maxima = [max(sum(p[:-1]) for p in ps) for ps in patterns]

    @lru_cache(None)
    def possible(g, left):
        if not any(left):
            return True
        if not g or not fits(usage(left, types), total(g)):
            return False
        if sum(left[:-1]) > sum(maxima[i] for i in g):
            return False
        return any(possible(g[1:], tuple(x-y for x, y in zip(left, p)))
                   for p in patterns[g[0]] if fits(p, left))

    def signature(g):
        # Number of hosts for S2 verification, S4 chain, S2 chain.
        return (total(g), *(sum(fits(t, CAPS[i]) for i in g)
                            for t in [(8, 296), (26, 254), (30, 322)]))

    stats = {}
    for n in (2, 4, 8):
        groups = list(combinations(n))
        classes = []
        for length in range(1, 5):
            indexes = defaultdict(list)
            for g in groups:
                indexes[signature(g)[:length]].append(g)
            mixed = sum(len({possible(g, sizes) for g in bucket}) > 1
                        for bucket in indexes.values()) if n == 8 else None
            classes.append(dict(unique=len(indexes), mixed=mixed))
        assert classes[-1]["unique"] == len(groups)
        stats[n] = dict(groups=len(groups), compressed=classes)

    weighted, distinct = Counter(), Counter()
    for g in combinations(8):
        weight = prod(comb(QUOTAS[CAPS[i]], g.count(i)) for i in set(g))
        key = ("short" if not fits(full, total(g)) else
               "fits" if possible(g, sizes) else "fragmented")
        distinct[key] += 1
        weighted[key] += weight
    assert sum(weighted.values()) == comb(32, 8)
    good = (0, 0, 0, 1, 2, 2, 2, 6)
    bad = (0, 1, 1, 1, 2, 2, 3, 7)
    assert signature(good)[:2] == signature(bad)[:2]
    assert possible(good, sizes) and not possible(bad, sizes)
    witness, left = [], sizes
    for j, i in enumerate(good):
        for p in patterns[i]:
            if not fits(p, left):
                continue
            rem = tuple(x-y for x, y in zip(left, p))
            if possible(good[j+1:], rem):
                witness.append(p)
                left = rem
                break
    assert len(witness) == 8 and not any(left)
    assert tuple(map(sum, zip(*witness))) == sizes
    assert all(fits(usage(p, types), CAPS[i]) for i, p in zip(good, witness))
    # 16 hosts: reserve five 384+ disks for large V, three others for
    # small V, another eight for I, and co-host one P with six of the V.
    assert sum(n for (r, d), n in QUOTAS.items() if d < 384) <= 16-5
    assert all(r >= 22 and d >= 236 and (d == 256 or d >= 384) for r, d in CAPS)
    assert fits((10, 332), (24, 384))
    return dict(types=types, sizes=sizes, capacity=CAPS, maxima=maxima, stats=stats,
                distinct=distinct, weighted=weighted, good=good, bad=bad,
                total=total(good), witness=witness, root=3**22)


def path_checks(cat, routes):
    links = cat.links
    assert np.isin(routes, [0, 1]).all()
    assert np.isin(links[:, 2], [2000, 4000, 8000]).all()
    ticks = routes @ (8000/links[:, 2]).astype(int)
    need = cat.stages[:, 6:].astype(int)
    # A feasible static assignment of quotas, not a simulated trajectory.
    caps = np.array([c for c, n in QUOTAS.items() for _ in range(n)])
    def graph(targets):
        x = np.zeros((22, 32), dtype=int)
        free = sorted(set(range(32)) - {26, 29, 31, 30, 25, 27, 0, 1, 2, 3, 4, 6})
        for k, v in targets.items():
            x[k, v] = 1
        for k in sorted(set(range(22))-set(targets), key=lambda i: -need[i, 1]):
            v = next(j for j in free if (need[k] <= caps[j]).all())
            free.remove(v)
            x[k, v] = 1
        assert (x.sum(1) == 1).all() and (x.T @ need <= caps).all()
        return x

    def grouped(x, width):
        return x.reshape(22, -1, width).max(-1)
    def shared(i, j, k, v):
        return np.flatnonzero(routes[i, j]*routes[k, v]).tolist()

    corners = [graph({0: 26, 1: c, 20: 30, 21: d})
               for c, d in product((29, 31), (25, 27))]
    for x in corners:
        assert np.array_equal(grouped(x, 4), grouped(corners[0], 4))
    assert np.array_equal(corners[0]+corners[3], corners[1]+corners[2])
    cross = [[shared(26, c, 30, d) for d in (25, 27)] for c in (29, 31)]
    assert cross == [[[87], []], [[], [90]]]
    assert ticks[26, 29] == ticks[26, 31] == 8 and ticks[30, 25] == ticks[30, 27] == 6
    # Exchange equal-size verification rows. This preserves the complete
    # vector of occupancy on every node, including RAM and SSD.
    a, b = [graph({0: 3, 1: c, 20: 6, 21: 1-c, 9: 2, 10: 4}) for c in (0, 1)]
    assert np.array_equal(a.T @ need, b.T @ need) and np.array_equal(a.sum(0), b.sum(0))
    assert np.array_equal(grouped(a, 2), grouped(b, 2))
    assert (ticks[[3, 6], :2] == 6).all()
    clash = [[shared(3, c, 2, 4), shared(6, 1-c, 2, 4),
              shared(3, c, 6, 1-c)] for c in (0, 1)]
    assert clash == [[[18], [], []], [[], [], []]]
    paths = {}
    for u, v in [(26, 29), (26, 31), (30, 25), (30, 27),
                 (3, 0), (3, 1), (6, 1), (6, 0), (2, 4)]:
        ids = np.flatnonzero(routes[u, v])
        first = next(i for i in ids if links[i, 0] == u)
        last = next(i for i in ids if links[i, 1] == v)
        assert len(ids) == 2 and links[first, 1] == links[last, 0]
        paths[f"{u}-{v}"] = [int(first), int(last), int(ticks[u, v])]
    return dict(paths=paths, cross=cross, swap=clash, memberships=int(routes.sum()),
                max_hops=int(routes.sum(-1).max()), layouts=6)


def temporal():
    root = history.src.ROOT
    manifest = root/"manifest.json"
    hashes = {manifest.name: sha256(manifest.read_bytes()).hexdigest()}
    valid_counts, changes = Counter(), Counter()
    starts, frames, scenes = set(), set(), {}
    for seed, cfg in json.loads(manifest.read_bytes())["design"].items():
        path = root/f"{seed}-B.jsonl"
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        lane = [cfg["start"]]+[r["end"] for r in history.src.src.rows(path)]
        layout = np.array(cfg["B"], dtype=float)
        n = 0
        for j in range(min(168, len(lane))):
            if history.src.stopped(lane[j]):
                break
            obs = history.obs(lane, j, layout)
            n += 1
            valid = 8*min(j, 3)
            valid_counts[valid] += 1
            a, q = [obs[k].reshape(-1, 32, 8) for k in ("arrivals", "occupancy")]
            assert a.shape == q.shape == (valid, 32, 8)
            assert len(obs["resource"]) == 157 and len(obs["residual"]) == 168
            if not j:
                starts.add(lane[j]["observation"])
                frames.add(obs["resource"].tobytes())
                continue
            prev = np.array(lane[j-1]["frame"])
            curr = obs["resource"]
            changes["cpu"] += int(not np.array_equal(prev[:32], curr[:32]))
            changes["work"] += int(not np.array_equal(prev[112:134], curr[112:134]))
            changes["history_work"] += int(any(
                not np.array_equal(curr[112:134], lane[i]["frame"][112:134])
                for i in range(max(0, j-3), j)))
            changes["both_cpu_terms"] += int(np.any((obs["residual"][:32] > 1e-8) &
                                                    (obs["residual"][32:64] > 1e-8)))
        scenes[seed] = n
    return dict(valid=valid_counts, changes=changes, starts=len(starts),
                initial_frames=len(frames), scenes=scenes, inputs=hashes)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    engine = sha256(CURRENT_ENGINE.read_bytes()).hexdigest()
    assert engine == "3b6c3633dd11c191914e28bfaea718643b6d1845c8042b4791f82059b57e072d"
    dll = load_library()
    catalog = read_catalog(dll)
    need = list(map(tuple, catalog.stages[:, 6:].astype(int).tolist()))
    print(json.dumps(dict(analysis_sha=sha, engine=engine,
                          groups=group_checks(need), routes=path_checks(catalog, read_routes(dll).astype(int)),
                          history=temporal() if sys.argv[1:] != ["--static-only"] else None),
                     indent=2, sort_keys=True, allow_nan=False))
