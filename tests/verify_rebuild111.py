"""Check per-node full service eligibility without stepping the simulator."""
from collections import Counter
from pathlib import Path
import json
import runpy
import shutil
import subprocess
import sys

import numpy as np

from training.environment import CURRENT_ENGINE, Environment, load_library, read_catalog, read_routes

prior = runpy.run_path("tests/verify_rebuild110.py")
ROOT = Path("runs/results/REBUILD111")
QUOTAS = {(24, 256): 3, (26, 256): 6, (32, 384): 3, (24, 384): 4,
          (24, 424): 8, (24, 640): 4, (36, 640): 1, (40, 640): 3}
EXPECTED = (32, 7, 7, 13, 7, 7, 7, 32)


def count_stage_sets(stages, ram, ssd):
    # Each row can occur at most once on the same node. Count the empty set too.
    states = Counter({(0, 0): 1})
    for r, s in stages[:, 6:].astype(int).tolist():
        states.update({(x+r, y+s): n for (x, y), n in states.items()
                       if x+r <= ram and y+s <= ssd})
    return sum(states.values())


def compare_frames(old, new, stages):
    a, b = old.resources(), new.resources()
    np.testing.assert_array_equal(a[:32], b[:32])
    np.testing.assert_array_equal(a[96:], b[96:])
    old_caps, caps = (x[32:96].reshape(2, 32).T for x in (a, b))
    assert Counter(map(tuple, old_caps)) == prior["QUOTAS"]
    assert Counter(map(tuple, caps)) == QUOTAS
    for limits in (old_caps, caps):
        np.testing.assert_array_equal(limits.sum(0), [864, 13504])
    np.testing.assert_array_equal(np.maximum(caps-old_caps, 0).sum(0), [64, 192])
    demand = np.array([stages[stages[:, 0] == i, 6:].sum(0) for i in range(8)])
    before, after = ((demand <= x[:, None, :]).all(2) for x in (old_caps, caps))
    assert not (before & ~after).any()
    assert before.any(1).sum() == 17 and after.any(1).all()
    assert Counter(after.sum(1)) == {2: 19, 3: 6, 8: 7}
    assert tuple(after.sum(0)) == EXPECTED
    return caps


def check_limits(env, caps, stages):
    # Cover the 22 stages away from the two target nodes.
    cheap = next(i for i, c in enumerate(caps) if tuple(c) == (26, 256))
    large_disk = next(i for i, c in enumerate(caps) if tuple(c) == (24, 640))
    q = np.zeros((22, 32), dtype=np.uint8)
    hosts = [j for j, c in enumerate(caps) if c[1] >= 384 and j != large_disk]
    assert len(hosts) >= 22
    q[np.arange(22), hosts[:22]] = 1
    env.validate_layout(q)
    # S2 verification fits in RAM but exceeds 256 GiB SSD. Two indices
    # fit on the old 32/256 host but exceed the new RAM cap independently.
    for node, rows, reason in ((cheap, [4], [False, True]),
                               (cheap, [0, 9], [True, False]),
                               (large_disk, [8, 9, 10], [True, False])):
        test = q.copy()
        test[rows, node] = 1
        assert (stages[rows, 6:].sum(0) > caps[node]).tolist() == reason
        prior["rejected"](env.validate_layout, test)
    # Both targets can still hold their largest eligible entire chain.
    q[[8, 9, 10], cheap] = 1
    q[[0, 1], large_disk] = 1
    env.validate_layout(q)


def main():
    if not __debug__ or sys.argv[1:] != ["rebuild111"]:
        raise ValueError("use python -B -m training.deployment rebuild111")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    digest = prior["digest"]
    previous = prior["ENGINE"]
    assert digest(previous) == "e0318c68742f2e06a7239166ac45dd22577f106a515531cfac8cb79758bdb927"
    old, new = load_library(previous), load_library()
    assert old.rebuild60_version() == new.rebuild60_version() == 600
    a, b = read_catalog(old), read_catalog(new)
    for orig, now in [(a.stages, b.stages), (a.nodes, b.nodes), (a.links, b.links),
                      (read_routes(old), read_routes(new))]:
        np.testing.assert_array_equal(orig, now)
    with Environment(old, prior["SEED"], 168) as ref, Environment(new, prior["SEED"], 168) as env:
        caps = compare_frames(ref, env, b.stages)
        before, valid = env.observe()
        groups = prior["check_placements"](env, caps, b.stages, QUOTAS, EXPECTED)
        for group in groups:
            group["sets"] = count_stage_sets(b.stages, group["ram"], group["ssd"])
        assert len({group["sets"] for group in groups}) == 7
        assert count_stage_sets(b.stages, 24, 448) == count_stage_sets(b.stages, 24, 424)
        check_limits(env, caps, b.stages)
        np.testing.assert_array_equal(caps, compare_frames(ref, env, b.stages))
        np.testing.assert_array_equal(before, env.observe()[0])
        assert valid == env.observe()[1] == 0
        assert env.report() == ref.report() and env.report().time == 0
    prior["check_restore"](old, new, ROOT)
    print(json.dumps(dict(source_commit=sha, engine=digest(CURRENT_ENGINE), previous=digest(previous),
                          seed=prior["SEED"], totals=[864, 13504], groups=groups,
                          eligible_nodes=EXPECTED, full_chain_checks=256, independent_limits=True,
                          checkpoint_isolation=True, periods_advanced=0), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
