"""Check the current deployment catalog and native validator at time zero."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from training.environment import Environment, load_library, read_catalog, read_routes

PREVIOUS = Path("tests/fixtures/rebuild62/engine.dll")
ENGINE = Path("tests/fixtures/rebuild110/engine.dll")
ROOT = Path("runs/results/REBUILD110")
SEED = 90000001
QUOTAS = {(24, 192): 3, (32, 256): 6, (40, 384): 3, (16, 384): 4,
          (20, 448): 8, (24, 640): 4, (40, 640): 4}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rejected(fn, arg):
    try:
        fn(arg)
    except RuntimeError as exc:
        if str(exc) != "simulation DLL error -1":
            raise
        return
    raise AssertionError("expected native rejection")


def check_placements(env, caps, stages, quotas=QUOTAS, expected=(17, 7, 7, 13, 7, 7, 7, 17)):
    demands = stages[:, 6:].astype(int)
    chains = [np.flatnonzero(stages[:, 0] == s) for s in range(8)]
    eligible = []
    for node in range(32):
        # Cover the remaining stages on separate hosts. The test node is empty.
        free = set(range(32)) - {node}
        base = np.zeros((22, 32), dtype=np.uint8)
        for k in sorted(range(22), key=lambda i: -demands[i, 1]):
            host = next(j for j in sorted(free) if np.all(demands[k] <= caps[j]))
            free.remove(host)
            base[k, host] = 1
        env.validate_layout(base)
        choices = []
        for s, rows in enumerate(chains, 1):
            q = base.copy()
            q[rows, node] = 1
            if np.all(demands[rows].sum(0) <= caps[node]):
                env.validate_layout(q)
                choices.append(s)
            else:
                rejected(env.validate_layout, q)
        eligible.append(choices)
    assert tuple(sum(s in g for g in eligible) for s in range(1, 9)) == expected
    assert sum(map(bool, eligible)) == expected[0]
    for quota in quotas:
        assert len({tuple(g) for c, g in zip(caps, eligible) if tuple(c) == quota}) == 1
    for bit in (0, 2):
        broken = base.copy()
        broken[0] *= bit
        rejected(env.validate_layout, broken)
    return [dict(ram=r, ssd=s, nodes=n, services=eligible[next(
        j for j in range(32) if tuple(caps[j]) == (r, s))]) for (r, s), n in quotas.items()]


def check_restore(old, new, root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name, dll, other in (("old", old, new), ("new", new, old)):
            path = Path(tmp)/name
            with Environment(dll, SEED, 168) as env:
                env.save(path)
                expected = env.resources()
            with Environment(dll, SEED, 168) as same:
                same.restore(path)
                np.testing.assert_array_equal(expected, same.resources())
            with Environment(other, SEED, 168) as different:
                rejected(different.restore, path)


def main():
    if not __debug__ or sys.argv[1:] != ["rebuild110"]:
        raise ValueError("use python -B -m training.deployment rebuild110")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    assert digest(PREVIOUS) == "6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f"
    old, new = load_library(PREVIOUS), load_library(ENGINE)
    assert old.rebuild60_version() == new.rebuild60_version() == 600
    a, b = read_catalog(old), read_catalog(new)
    np.testing.assert_array_equal(a.nodes, b.nodes)
    np.testing.assert_array_equal(a.links, b.links)
    np.testing.assert_array_equal(read_routes(old), read_routes(new))
    expected = a.stages.copy()
    expected[[0, 9, 20], 6:] = [16, 18]
    expected[[1, 10, 21], 6:] = [8, 232]
    np.testing.assert_array_equal(b.stages, expected)
    changed = np.flatnonzero((a.stages != b.stages).any(axis=1)).tolist()
    assert changed == [0, 1, 9, 10, 20, 21]
    total = b.stages[:, 6:].sum(0).astype(int).tolist()
    assert total == [228, 2432]
    with Environment(old, SEED, 168) as ref, Environment(new, SEED, 168) as env:
        frame = env.resources()
        np.testing.assert_array_equal(frame, ref.resources())
        caps = frame[32:96].reshape(2, 32).T
        assert Counter(map(tuple, caps)) == QUOTAS
        before = env.observe()
        groups = check_placements(env, caps, b.stages)
        np.testing.assert_array_equal(frame, env.resources())
        np.testing.assert_array_equal(before[0], env.observe()[0])
        assert before[1] == env.observe()[1] == 0
        assert env.report() == ref.report() and env.report().time == 0
    check_restore(old, new)
    print(json.dumps(dict(source_commit=sha, engine=digest(ENGINE), previous=digest(PREVIOUS),
                          seed=SEED, changed=changed, per_stage_total=total, groups=groups,
                          full_chain_checks=256, checkpoint_isolation=True, periods_advanced=0),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
