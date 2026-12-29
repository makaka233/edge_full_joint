"""Small actual-world checks in an isolated binary. No policy updates."""
import numpy as np
import pytest

from research.REBUILD192 import s_proof as p


@pytest.fixture(scope="module")
def engine():
    with p.single_core():
        yield p.independent(p.OUT/"s_proof_a")


@pytest.mark.parametrize("pressure", [False, True])
def test_s_paths_and_full_carry(engine, pressure):
    case = p.proof_case(engine, pressure)
    assert case["arm_action_differences"] > 0
    for arm in case["arms"]:
        score, audit = arm["score"], arm["replay"]
        assert audit["max_logp_error"] < 1e-10
        assert audit["relative"]["central_difference"] < 1e-6
        assert audit["relative"]["integral"] < 1e-8
        assert audit["decisions"] == arm["row"]["decisions"]
        assert score["max_probability_error"] < 1e-12
        assert score["trace_rows"] == audit["candidates"]
        if pressure:
            assert arm["early_score"]["drain_free"] and score["drain_free"]
            assert arm["row"]["cross"][0] > 0
            assert audit["forced"] > 0


def test_legacy_span_and_unrepresentable_cases(engine):
    # A local follow-up stage in the numerical stress workload.
    s, tape, x, _ = p.busy()
    net = np.zeros(64)
    net[4] = 1.
    net[7] = 64.
    result = p.measure(engine, (s, tape, x, net), "scored", capture=True)
    assert result["score"]["outside_legacy_span"] > 0
    assert result["score"]["max_gap"] > 41.
    p.replay((s, tape, x, net), 0, result)
    net[7] = 1200.
    with pytest.raises(ArithmeticError, match="probability underflow"):
        p.measure(engine, (s, tape, x, net), "scored")
    net[7] = 5000.
    with pytest.raises(RuntimeError, match="support failure"):
        p.measure(engine, (s, tape, x, net), "race")


def test_corrupted_actions_rejected(engine):
    data = p.busy()
    r = p.measure(engine, data, "scored", capture=True)
    x, _ = p.replay(data, 0, r)
    x[:] = -1
    with pytest.raises(RuntimeError, match="absent from deployment"):
        p.measure(engine, data, "playback", playback=x)
