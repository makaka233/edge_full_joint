"""Independent small examples and optional checks against archived physics records."""
from itertools import product
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simulation.catalog192 import AP, B, FIRST, M, draw, key
from training.bound192 import lower, request_mass, unit_seconds

ROOT = Path(__file__).resolve().parents[1] / "runs/results/REBUILD192"


def tiny():
    # 0 <-> 1 <-> 2, with unequal forward and backward serialisation times.
    paths = np.zeros((3, 3, 4))
    paths[0, 1, 0] = paths[1, 0, 1] = 1.
    paths[1, 2, 2] = paths[2, 1, 3] = 1.
    paths[0, 2, [0, 2]] = 1.
    paths[2, 0, [3, 1]] = 1.
    work = np.full((M, 3), 300.)
    work[np.arange(M), (np.arange(M)+2) % 3] = np.arange(1, M+1)
    return SimpleNamespace(n=3, edges=4, entry=np.arange(AP) % 3, paths=paths,
                           work=work, mb=1.+np.arange(M+B)/3,
                           split="audit", index=192503)


def enumerate_all(s, peak):
    result = np.zeros((AP, B))
    # Enumerate host sequences via explicit directed hops, not s.paths.
    def transmit(u, v, volume):
        if v>u:
            return sum(volume / peak[3+2*k] for k in range(u, v))
        return sum(volume / peak[4+2*k] for k in range(v, u))

    for a, origin in enumerate(s.entry):
        for b in range(B):
            stages = range(FIRST[b], FIRST[b+1])
            minimum = math.inf
            for order in product(range(3), repeat=len(stages)):
                value = s.mb[stages[0]]/peak[7+a]
                prev = origin
                for i, host in zip(stages, order):
                    value += transmit(prev, host, s.mb[i]) + s.work[i,host]/peak[host]
                    prev = host
                value += transmit(prev, origin, s.mb[M+b]) + s.mb[M+b]/peak[7+a]
                minimum = min(value, minimum)
            result[a,b] = minimum
    return result


def stream(s, flow):
    # Scalar Python replay, independent of the native implementation.
    mask = 2**64-1
    def mix(x):
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
        return x ^ (x >> 31)

    def uniform(x):
        return ((mix(x & mask) >> 12) + .5) / 2**52

    source = key(s.split, s.index, "arrival")
    job = digest = 0
    history = np.zeros((len(flow), AP, B), np.int32)
    mass = np.zeros((AP, B))
    for f, row in enumerate(flow):
        state = source ^ mix(f+31)
        t = 900.*f
        while row[-1]:
            state += 0x9e3779b97f4a7c15
            t -= math.log(uniform(state))/row[-1]
            if t >= 900*(f+1):
                break
            state += 0x9e3779b97f4a7c15
            value = row[-1]*uniform(state)
            mark = next(i for i,x in enumerate(row) if x>value)
            a,b = divmod(mark, B)
            history[f,a,b] += 1
            mass[a,b] += .5 + uniform(source ^ mix(job+877))
            digest = mix(digest ^ mix(job+mark) ^ mix(int(t*1e6)))
            job += 1
    return history, mass, digest


def test_route_enumeration_and_scale_replay():
    s = tiny()
    rng = np.random.default_rng(192)
    caps = rng.uniform(1., 40., (5, s.n+s.edges+AP))
    flow = np.cumsum(rng.uniform(0., .002, (5, AP*B)), axis=1)
    flow[2] = 0.
    hist, expected_mass, digest = stream(s, flow)
    assert hist.sum() > 500
    exact = enumerate_all(s, caps.max(axis=0))
    np.testing.assert_allclose(unit_seconds(s, caps.max(axis=0)), exact, rtol=2e-15)
    np.testing.assert_allclose(request_mass(s, hist, flow, digest), expected_mass, rtol=2e-15)
    result = lower(s, hist, digest, tape=(flow, caps))
    assert result == pytest.approx((expected_mass*exact).sum()/hist.sum(), rel=2e-15)
    with pytest.raises(ValueError, match="digest"):
        lower(s, hist, digest+1, tape=(flow, caps))
    hist[2,0,0] += 1
    with pytest.raises(ValueError, match="frame 2"):
        lower(s, hist, tape=(flow, caps))


def test_empty_and_invalid_tape():
    s = tiny()
    empty = np.zeros((1, AP, B), dtype=np.int32)
    flow = np.zeros((1, AP*B))
    caps = np.ones((1, s.n+s.edges+AP))
    with pytest.raises(ValueError, match="empty"):
        lower(s, empty, tape=(flow,caps))
    flow[0,10] = 1.
    with pytest.raises(ValueError, match="CDF"):
        request_mass(s, empty, flow)


def audit_record(path):
    summary = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    s = draw("physics", summary["index"])
    with np.load(path) as z:
        history = z["by_ap"]
        radio_work = z["resources"][-AP:, 1]
    assert int(history.sum()) == summary["requests"]
    tape = s.exogenous(len(history))
    value = lower(s, history, summary["hash"], tape=tape)
    mass = request_mass(s, history, tape[0], summary["hash"])
    # Every completed request must use the AP once in each direction. This
    # tests the reconstructed scale using actual, independently logged work.
    predicted = mass @ (s.mb[FIRST[:-1]] + s.mb[M:])
    np.testing.assert_allclose(predicted, radio_work, rtol=1e-10, atol=1e-10)
    assert 0. < value <= summary["delay"] + 1e-9
    return dict(case=str(path.relative_to(ROOT)), requests=summary["requests"],
                hash=summary["hash"], bound_s=value, actual_s=summary["delay"],
                radio_work_max_relative=float((np.abs(predicted-radio_work) /
                                               np.maximum(1., radio_work)).max()))


@pytest.mark.parametrize("i", [0, 5, 15])
def test_existing_record(i):
    path = ROOT / "physics_b" / f"{i:04d}_equal_0.npz"
    if not path.exists():
        pytest.skip("optional developer run not present")
    audit_record(path)
