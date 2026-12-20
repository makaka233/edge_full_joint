"""Static proofs for REBUILD107. No environment or policy calls."""
from collections import Counter
from itertools import product
from math import comb, prod
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess

NATIVE = Path("simulation/native")
MANIFEST = Path("runs/results/REBUILD94/r1/manifest.json")


def catalog():
    files = [NATIVE/"scenario.hpp", NATIVE/"resource_profile.hpp", MANIFEST]
    digests = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert digests[MANIFEST.as_posix()] == "2be13bf97a71e85789e01fb048236c6c7225447da36eafe4990c682a8c72badf"
    data = json.loads(MANIFEST.read_bytes())
    source = files[0].read_text(encoding="utf-8")
    def field(name):
        values = source.split(f"STAGE_{name}[STAGE_COUNT] = {{", 1)[1].split("}", 1)[0]
        return [int(i) for i in values.split(",") if i.strip()]
    need = list(zip(field("RAM"), field("SSD"), strict=True))
    assert len(need) == 22 and need == list(map(tuple, data["quota_cost"]))
    block = files[1].read_text(encoding="utf-8").split("#ifdef REBUILD47_CAPACITY", 1)[1].split("#else", 1)[0]
    groups = [tuple(map(int, x)) for x in re.findall(r"\{(\d+),(\d+),(\d+)\}", block)]
    caps = [(r, s) for n, r, s in groups for _ in range(n)]
    assert len(caps) == 32 and len(groups) == 7 and len(data["design"]) == 4
    for d in data["design"].values():
        f = d["start"]["frame"]
        assert Counter(zip(f[32:64], f[64:96])) == Counter(caps)
    return need, caps, digests


def fits(x, b):
    return x[0] <= b[0] and x[1] <= b[1]


def used(col, need):
    return tuple(sum(need[k][i] for k in col) for i in (0, 1))


def subsets(need, cap, k=0, picked=()):
    yield picked
    for j in range(k, len(need)):
        if fits(need[j], cap):
            yield from subsets(need, (cap[0]-need[j][0], cap[1]-need[j][1]), j+1, picked+(j,))


def vectors(counts):
    return product(*(range(a+1) for a in counts))


def count(need, caps):
    types = sorted(Counter(need))
    sizes = tuple(need.count(t) for t in types)
    groups = Counter(caps)
    choices = list(vectors(sizes))
    loads = {v: tuple(sum(a*t[i] for a, t in zip(v, types)) for i in (0, 1)) for v in choices}
    profile = []
    unrestricted = [1]*len(choices)
    for cap, n in groups.items():
        allowed = [v for v in choices if fits(loads[v], cap)]
        # Separable binomial transform. After the last axis, tab[a] counts
        # legal subsets restricted to a labelled pool of type counts a.
        tab = {v: int(v in allowed) for v in choices}
        for axis in range(len(sizes)):
            tab = {v: sum(comb(v[axis], k)*tab[v[:axis]+(k,)+v[axis+1:]]
                          for k in range(v[axis]+1)) for v in choices}
        cols = list(subsets(need, cap))
        assert tab[sizes] == len(cols) and tab[tuple(0 for _ in types)] == 1
        max_size = max(map(len, cols))
        assert all(len(x)+sum(need[k][0] == 22 for k in x) <= max_size for x in cols)
        # Remove common entries from both columns. A maximum difference
        # therefore has disjoint choices of stage identities.
        dist = max(sum(a)+sum(b) for a in allowed for b in allowed
                   if all(x+y <= z for x, y, z in zip(a, b, sizes)))
        profile.append(dict(cap=cap, nodes=n, column_count=len(cols), max_size=max_size,
                            max_difference=dist, type_vectors=len(allowed)))
        for j, a in enumerate(choices):
            unrestricted[j] *= tab[a]**n
    total = sum((-1)**(len(need)-sum(a))*prod(comb(m, k) for m, k in zip(sizes, a))*w
                for a, w in zip(choices, unrestricted))
    assert 0 < total <= unrestricted[-1]
    return dict(types=types, sizes=sizes, states=len(choices), columns=profile, legal=total,
                without_coverage=unrestricted[-1], bits=total.bit_length(),
                compatible=[sum(fits(t, b) for b in caps) for t in types],
                col_max=sum(t["nodes"]*t["max_size"] for t in profile),
                dist_max=sum(t["nodes"]*t["max_difference"] for t in profile))


def valid(cols, need, caps):
    assert set().union(*cols) == set(range(len(need)))
    assert all(fits(used(c, need), b) for c, b in zip(cols, caps, strict=True))


def witnesses(need, caps, stats):
    small = [k for k, (r, _) in enumerate(need) if r == 2]
    verify = [k for k, (r, _) in enumerate(need) if r == 8]
    index = sorted((k for k, (r, _) in enumerate(need) if r >= 18), key=lambda k: need[k])
    dense, pair = [], [[], []]
    for i, cap in enumerate(caps):
        c = set(small)
        if 3 <= i < 9:
            c.add(index[i-3])
        elif 9 <= i < 12:
            c.update((index[6+(i-9)%2] if i < 11 else index[0], verify[0]))
            if i < 11:
                c.remove(small[-1])
        elif 16 <= i < 28:
            c.add(verify[(i-16) % 8])
        elif i >= 28:
            c.update((index[0], verify[0]))
        dense.append(c)
        for side in (0, 1):
            offset = 3*((i+side) % 2)
            d = set(small[offset:offset+3])
            if i < 3:
                d.add(index[(i+side)%3])
            elif i < 9:
                d.add(index[3+(i-3+side)%5])
            elif i < 12:
                d.update((index[side], verify[side]))
            elif i < 24:
                d.add(verify[(i+side)%8])
            else:
                d.update((verify[2*side], verify[2*side+1]))
                if i >= 28:
                    d.add(index[side])
            pair[side].append(d)
    for cols in [dense, *pair]:
        valid(cols, need, caps)
    assert sum(map(len, dense)) == stats["col_max"]-2
    assert sum(len(x^y) for x, y in zip(*pair)) == stats["dist_max"]
    totals = []
    seen = set()
    for col in dense:
        for k in list(col):
            if k in seen:
                totals.append(sum(map(len, dense)))
                col.remove(k)
                valid(dense, need, caps)
            seen.add(k)
    assert totals == list(range(222, 22, -1))
    return pair


def trace(start, end, need, caps):
    """Translate the constructive path proof into checked single-bit steps."""
    valid(start, need, caps)
    valid(end, need, caps)
    cols = list(map(set, start))
    def single(layout):
        return [next(i for i, c in enumerate(layout) if k in c) for k in range(len(need))]
    here, goal = single(start), single(end)
    steps = Counter()
    def flip(i, k, label):
        cols[i] ^= {k}
        valid(cols, need, caps)
        steps[label] += 1
    for i, col in enumerate(cols):
        for k in list(col):
            if here[k] != i:
                flip(i, k, "reduce")
    def move(k, i, label):
        assert here[k] != i
        flip(i, k, label)
        flip(here[k], k, label)
        here[k] = i
    def free(k):
        return next((i for i, c in enumerate(cols) if not c and fits(need[k], caps[i])), None)
    hard = {k for k, (r, _) in enumerate(need) if r == 22}
    assert len(hard) == 2 and len({goal[k] for k in hard}) == 2
    for k in sorted(hard):
        i = goal[k]
        for j in list(cols[i]):
            if goal[j] == i:
                continue
            vacant = free(j)
            if vacant is None:
                assert j in hard
                vacant = next(n for n, c in enumerate(cols)
                              if fits(need[j], caps[n]) and len(c) == 1 and not c & hard)
                u = next(iter(cols[vacant]))
                move(u, free(u), "vacate")
            move(j, vacant, "clear")
        if here[k] != i:
            move(k, i, "hard")
    while here != goal:
        todo = [j for j in range(22) if here[j] != goal[j]]
        assert not set(todo) & hard
        direct = next((j for j in todo if fits(used(cols[goal[j]] | {j}, need), caps[goal[j]])), None)
        if direct is not None:
            move(direct, goal[direct], "direct")
        else:
            i = goal[todo[0]]
            j = next(j for j in cols[i] if goal[j] != i)
            n = free(j)
            assert n not in goal
            move(j, n, "unblock")
    for i, target in enumerate(end):
        for k in target-cols[i]:
            flip(i, k, "expand")
    assert cols == end and steps["clear"] <= 32 and steps["vacate"] <= 2
    assert steps["unblock"] <= 40 and steps["direct"] <= 40 and steps["hard"] <= 4
    return dict(flips=sum(steps.values()), by_reason=dict(steps))


def report():
    if not __debug__:
        raise ValueError("assertions required")
    need, caps, hashes = catalog()
    stats = count(need, caps)
    assert stats["compatible"] == [32, 23, 23, 23, 28, 28, 20]
    pair = witnesses(need, caps, stats)
    # Independent small check of inclusion-exclusion.
    nn, cc = [need[k] for k in (2, 5, 0, 1)], [caps[k] for k in (0, 10, 17)]
    exact = sum(len(set().union(*a)) == len(nn) for a in product(*(subsets(nn, b) for b in cc)))
    assert count(nn, cc)["legal"] == exact
    # All 20 possible temporary hosts of a 22 GiB stage are occupied.
    hosts = [i for i, b in enumerate(caps) if b[0] >= 22]
    start = [set() for _ in caps]
    ids = (0, 3, 6, 9, 12, 15, 18, 20, 2, 1, 4, 7, 10, 13, 16, 19, 21, 5, 8, 11, 14, 17)
    for i, k in zip(hosts+[12, 13], ids, strict=True):
        start[i].add(k)
    end = list(map(set, start))
    end[2], end[4] = end[4], end[2]
    swap = trace(start, end, need, caps)
    assert swap["by_reason"]["vacate"] == 2
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                inputs=hashes, full=stats, small=exact, swap=swap, forward=trace(*pair, need, caps),
                reverse=trace(*reversed(pair), need, caps))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
