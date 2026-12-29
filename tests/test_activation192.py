"""End-to-end image ingress checks through the REBUILD192 Python/native boundary."""
import numpy as np
import pytest

from simulation.catalog192 import AP, B, M, Estate
from simulation.world192 import World


# Independent scalar replay of the audit/192903 arrival stream. In frame 0
# the first two exponential intervals at 1/900 Hz are 30.5102867019569 s
# and 1904.8015002538227 s. The single job has the scale below.
BIRTH = 30.5102867019569
SCALE = 1.2374109189108529


def fixture(windows, stage_zero=2.0):
    # Three hosts, direct directed links ordered 01,02,10,12,20,21.
    # Unit capacities, AP 0 at host 0. Only telemetry arrives (stages 0,1).
    src, dst = np.where(~np.eye(3, dtype=bool))
    route = np.full((3, 3), -1, dtype="i")
    route[src, dst] = np.arange(6)
    footprint = np.full(M, 128, dtype="i")
    work = np.ones((M, 3))
    work[0, :] = stage_zero
    work[1, :] = 4.
    mb = np.ones(M+B)
    mb[1], mb[M] = 2., 3.
    s = Estate(split="audit", index=192903, n=3, xy=np.zeros((3, 2)),
               aps=np.zeros((AP, 2)), src=src.astype("i"), dst=dst.astype("i"),
               route=route, entry=np.zeros(AP, dtype="i"),
               ram=np.r_[footprint, [4096, 512, 512]].astype("i"),
               disk=np.r_[footprint, [4096, 256, 384]].astype("i"),
               work=work, mb=mb, rates=np.ones(9+AP),
               sources=np.ones((AP, B)), family=np.ones((3, 3)))
    x = np.zeros((M, 3), dtype=np.uint8)
    x[:, 0] = 1
    x[[0, 1, 2]] = np.eye(3, dtype=np.uint8)[[1, 2, 1]]
    layers = np.zeros(M)
    # Host 1: 100 and 200 Mbit share 1 Mbps until t=200, then the latter
    # owns the ingress until t=300. Host 2 downloads independently to t=500.
    layers[:3] = [200., 500., 100.]
    cdf = np.zeros((windows, AP*B))
    cdf[0] = 1./900
    caps = np.ones((windows, 9+AP))
    return s, x, (layers, np.ones(3)), (cdf, caps)


def settled(w):
    stats = w.summary()
    dt = np.sum(w.exposure, axis=0)
    np.testing.assert_allclose(dt[:-1], w.resources_sum[:, 2], rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose([dt.sum(), w.out[:, 3].sum(), w.out[:, 2].sum(),
                                w.out[:, 8:11].sum() + dt[-1], *w.out[-1, 20:23]],
                               stats["total"], rtol=1e-10, atol=1e-8)
    assert stats["startup"] * stats["requests"] == pytest.approx(dt[-1])
    assert stats["requests"] == w.hist.sum() == w.history.sum()
    assert not w.pins.any() and not w.residual.any()
    return stats


def test_two_cold_waits_against_no_transfer():
    s, x, management, tape = fixture(1)
    with World(s, 1, tape=tape) as base, World(s, 1, tape=tape, management=management) as cold:
        base.advance(x, 1)
        cold.advance(x, 1)
        a, b = settled(base), settled(cold)
        assert a["requests"] == b["requests"] == 1
        assert a["hash"] == b["hash"]
        assert a["pulls"] == a["pull_mbit"] == a["startup"] == 0
        assert b["pulls"] == 3 and b["pull_mbit"] == 800
        # Radio and link 01 precede the first wait. CPU 1 and link 12
        # consume four scale units between the two activation times.
        first = 300 - BIRTH - 2*SCALE
        second = 500 - 300 - 4*SCALE
        assert b["startup"] == pytest.approx(first + second, abs=1e-10)
        assert a["total"] == pytest.approx(16*SCALE, abs=1e-10)
        assert b["total"] == pytest.approx(500 + 10*SCALE - BIRTH, abs=1e-10)
        assert b["total"] - a["total"] == pytest.approx(first + second, abs=1e-10)
        expected = np.zeros(9 + AP)
        expected[:10] = SCALE * np.array([0, 2, 4, 1, 0, 0, 2, 3, 0, 4])
        for w in (base, cold):
            np.testing.assert_allclose(w.exposure[0][:-1], expected, rtol=0, atol=1e-10)
        print("single request", dict(baseline_s=a["total"], wait_s=b["startup"],
                                     expected_wait_s=first + second, cold_s=b["total"]))


def test_carry_pin_eviction_and_natural_drain():
    s, x, management, tape = fixture(3, stage_zero=800.)
    # A terminal one-frame run must finish the outstanding invocation.
    short = tuple(a[:1] for a in tape)
    with World(s, 1, tape=short, management=management) as end:
        end.advance(x, 1)
        early = settled(end)
        assert early["drain"] == 1
        assert early["elapsed_physical"] == pytest.approx(300 + 812*SCALE, abs=1e-9)
        assert early["startup"] == pytest.approx(300 - BIRTH - 2*SCALE, abs=1e-9)

    with World(s, 3, tape=tape, management=management) as w:
        w.advance(x, 1)
        assert w.pins.sum() == 1 and w.pins[0, 1]
        assert w.residual[1, 1] == pytest.approx(800*SCALE - 600, abs=1e-9)
        assert w.exposure[0][1] == pytest.approx(600., abs=1e-9)
        assert w.exposure[0].sum() == pytest.approx(900 - BIRTH, abs=1e-9)
        # Withdraw 0 and 2 from host 1. Its draining 0 cannot be evicted.
        y = x.copy()
        y[[0, 2, 3]] = np.eye(3, dtype=np.uint8)[[2, 0, 1]]
        invalid = y.copy()
        invalid[4] = (0, 1, 0)
        with pytest.raises(ValueError, match="physical capacity"):
            w.advance(invalid, 1)
        w.advance(y, 1)
        np.testing.assert_array_equal(w.previous, y)
        assert w.cached[0, 1] and w.cached[3, 1] and not w.cached[2, 1]
        assert not w.pins.any()
        assert w.exposure[1][1] == pytest.approx(800*SCALE - 600, abs=1e-9)
        assert w.exposure[1][-1] == 0
        z = y.copy()
        z[0] = (0, 1, 0)
        w.advance(z, 1)
        # Second boundary pulls 0 on host 2 and 2 on host 0 (200+100).
        # The third boundary reuses host 1's retained copy of 0.
        np.testing.assert_array_equal(w.pulls, [[3, 800], [2, 300], [0, 0]])
        assert w.pairs_sum[0, 1, 0] == 1 and w.pairs_sum[0, 2, 0] == 0
        stats = settled(w)
        assert stats["total"] == pytest.approx(early["total"], abs=1e-9)
        assert stats["hash"] == early["hash"]
        print("drain and carry", dict(first_s=w.exposure[0].sum(), second_s=w.exposure[1].sum(),
                                      settled_s=stats["total"], pulls=np.asarray(w.pulls).tolist()))


def test_idle_pull_has_no_request_cost_then_warm_cache_matches_baseline():
    s, x, management, tape = fixture(2)
    cdf, _ = tape
    cdf[0] = 0.
    cdf[1] = .02
    with World(s, 2, tape=tape) as base, World(s, 2, tape=tape, management=management) as warm:
        base.advance(x, 2)
        warm.advance(x, 1)
        assert not warm.exposure[0].any() and not warm.history.any()
        np.testing.assert_array_equal(warm.pulls[0], [3, 800])
        warm.advance(x, 1)
        a, b = settled(base), settled(warm)
        assert b["requests"] > 0 and b["startup"] == 0
        assert a["total"] == b["total"] and a["hash"] == b["hash"]
        np.testing.assert_array_equal(warm.pulls[1], [0, 0])
        np.testing.assert_array_equal(base.out, warm.out)
        print("warm cache", dict(requests=b["requests"], pulls=b["pulls"], startup_s=b["startup"]))


def test_identical_matrix_preserves_stream_across_splits():
    s, x, management, tape = fixture(6)
    rng = np.random.default_rng(192903)
    cdf, caps = tape
    cdf[:] = np.cumsum(rng.uniform(0., .0007, cdf.shape), axis=1)
    caps[:] = rng.uniform(1., 4., caps.shape)
    caps[0, 0] = .04  # Guarantee activity across the first boundary in this fixture.
    management[0][3:] = 8.
    with World(s, 6, tape=tape, management=management) as full, \
            World(s, 6, tape=tape, management=management) as split:
        full.advance(x, 6)
        for n in (1, 2, 3):
            split.advance(x.copy(), n)
            np.testing.assert_array_equal(split.cached, x)
            if split.t == 1:
                assert split.pins.any() and split.residual.any()
        a, b = settled(full), settled(split)
        assert a == b and a["startup"] > 0 and a["requests"] > 300
        assert a["pulls"] == M and a["pull_mbit"] == management[0].sum()
        np.testing.assert_array_equal(split.pulls[1:], np.zeros((2, 2)))
        for name in ("hist", "history", "digest", "pins", "residual", "cached", "previous", "out"):
            np.testing.assert_array_equal(getattr(full, name), getattr(split, name))
        # Floating sums across segment boundaries may have different associations.
        for name in ("resources_sum", "pairs_sum"):
            np.testing.assert_allclose(getattr(full, name), getattr(split, name),
                                       rtol=1e-11, atol=1e-9)
        delta = np.max(np.abs(full.exposure[0] - np.sum(split.exposure, axis=0)))
        assert delta < 1e-8
        print("split stream", dict(requests=a["requests"], pulls=a["pulls"], startup_s=a["startup"],
                                   max_exposure_error_s=delta))
