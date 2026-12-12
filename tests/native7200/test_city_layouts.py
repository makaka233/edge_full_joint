"""Zero-GS checks of matched urban placement controls."""
import json

import numpy as np
import pytest

from edge_joint.native7200.validation.city_profile import profile
from edge_joint.native7200.validation.city_layouts import _scores, _start, layouts, resources
from edge_joint.native7200.validation.environment_b_build import routes


@pytest.fixture(scope="module")
def case():
    hw = profile()["hardware"]
    delay = routes(hw)[2]
    return hw, delay, layouts(hw, delay)


@pytest.mark.parametrize("n", (4, 5))
def test_matched_controls(case, n):
    hw, delay, controls = case
    size, cap = resources(hw)
    initial = _start(hw, n)
    ref = _scores(initial[None], hw, delay)[0]
    for mode in ("whole", "split"):
        x = controls[mode+str(n)]
        assert x.dtype == bool and x.shape == (28, 32) and x.flags.c_contiguous
        assert (x.T @ size <= cap).all()
        assert (x.sum(axis=1) == n).all()
        assert np.array_equal((x.T @ size).sum(0), n*size.sum(0))
        assert _scores(x[None], hw, delay)[0] <= ref
        together = all((x[s] == x[s[0]]).all() for s in hw["services"])
        assert together == (mode == "whole")


def test_no_data_dependency_or_aliasing(case):
    hw, delay, controls = case
    original = json.dumps(hw)
    repeat = layouts(hw, delay.copy())
    assert json.dumps(hw) == original
    assert set(controls) == {"whole4", "whole5", "split4", "split5", "chain"}
    chain = controls["chain"]
    size, cap = resources(hw)
    assert (chain.T @ size <= cap).all() and (chain.sum(1) == 5).all()
    for s in hw["services"]:
        k = max(s[1:], key=lambda j: hw["input_Mbit"][j])
        assert np.array_equal(chain[k-1], chain[k])
    for key, x in controls.items():
        assert np.array_equal(x, repeat[key])
        assert not any(np.shares_memory(x, other) for name, other in controls.items() if name != key)


def test_proxy_independent_sum(case):
    hw, delay, controls = case
    cpu = np.asarray(hw["cpu_CU_s"])
    for x in controls.values():
        load = np.zeros(32)
        tx = 0.
        for chain in hw["services"]:
            for j, k in enumerate(chain):
                p = np.where(x[k], cpu, 0.)/cpu[x[k]].sum()
                load += 2*hw["work_CU"][k]*p/cpu
                if not j:
                    seconds = sum(row @ p for row in delay)/32
                else:
                    common = np.minimum(previous, p)
                    left, right = previous-common, p-common
                    seconds = (left @ delay @ right)/left.sum() if left.sum() else 0.
                tx += seconds*hw["input_Mbit"][k]/10
                previous = p
        total = sum(sum(r**power for power in (1, 2, 3)) for r in load)/20
        size, cap = resources(hw)
        target = 10*(total + tx) + .08*2/32*np.sum(x.T @ size / cap)
        assert _scores(x[None], hw, delay)[0] == pytest.approx(target, abs=1e-10)


def test_invalid_routes(case):
    hw, delay, _ = case
    damaged = delay.copy()
    damaged[0, 1] = np.nan
    with pytest.raises(ValueError, match="route-delay"):
        layouts(hw, damaged)
