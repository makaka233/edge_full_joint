"""Small native oracles shared by the reference and city resource profiles."""
from contextlib import closing

import numpy as np
import pytest

from simulation.environment import ARRIVAL_DTYPE, Runner
from simulation.native.inputs import CITY, ENVIRONMENT, SERVICES
from simulation.reward import legal


def _layout(*, split=False):
    # One whole service per balanced site. Service 0 has two choices in the
    # co-hosted control or one fixed path 1 -> 0 -> 8 in the split case.
    x = np.zeros((28, 32), dtype=bool)
    for chain, node in zip(SERVICES['services'], (1, 5, 9, 12, 13, 17, 21, 25, 28, 29)):
        x[chain, node] = True
    if split:
        x[1:3, 1] = False
        x[1, 0] = x[2, 8] = True
    else:
        x[:3, 12] = True
    assert legal(x)
    return x


def _batch(n, *, t=0.25, access=5, service=0, start=81000):
    a = np.zeros(n, dtype=ARRIVAL_DTYPE)
    a['t'] = t
    a['id'] = start + np.arange(n)
    a['user'] = 2**36 + np.arange(n)
    a['access'] = access
    a['service'] = service
    return a


def _check_segments(rows):
    parts = np.stack([rows[k] for k in ('radio', 'first', 'inter', 'cpu')])
    assert (parts >= 0).all()
    np.testing.assert_allclose(parts.sum(0), rows['e2e'], rtol=0, atol=1e-11)


def test_effective_tables_and_single_request_exact_route():
    with closing(Runner()) as r:
        if CITY is not None:
            with pytest.raises(RuntimeError, match="legal city layout"):
                r.advance(1.)
            with pytest.raises(ValueError, match="storage"):
                r.set_layout(np.ones((28, 32), bool))
        cpu, work, inputs, outputs = r.physical_tables()
        np.testing.assert_array_equal(cpu, ENVIRONMENT['cpu'])
        np.testing.assert_array_equal(work, SERVICES['work'])
        np.testing.assert_array_equal(inputs, SERVICES['input'])
        for s, chain in enumerate(SERVICES['services']):
            np.testing.assert_array_equal(outputs[chain[:-1]], inputs[chain[1:]])
            terminal = SERVICES['terminal_output_bytes'][s] * 8e-6
            # The frozen C++ reference table retains three one-ULP differences.
            np.testing.assert_array_max_ulp(outputs[chain[-1]], terminal,
                                            maxulp=1 if CITY is None else 0)
        r.enable_metrics()
        r.set_layout(_layout(split=True))
        r.arrivals_array(_batch(1))
        r.advance(2.)
        rows = r.drain_metrics()
        assert len(rows) == 1 and not len(r.drain_metrics())
        row = rows[0]
        assert row['id'] == 81000 and row['arrival'] == .25 and row['service'] == 0
        assert not row['timeout'] and row['boundaries'] == 2 and row['colocated'] == 0
        # Directed hops from the YAML edge order: 5->1, 1->0, 0->8.
        assert row['radio'] == pytest.approx(inputs[0] / 300)
        assert row['first'] == pytest.approx(inputs[0] / 300)
        assert row['inter'] == pytest.approx(inputs[1] / 500 + inputs[2] / 200)
        assert row['cpu'] == pytest.approx(sum(work[:3] / cpu[[1, 0, 8]]))
        _check_segments(rows)
        assert r.verify()['code'] == 0
        expected = np.zeros(168)
        expected[[1, 0, 8]] = work[:3]
        expected[[32 + 13, 32 + 1, 32 + 6]] = inputs[:3]
        expected[136 + 5] = inputs[0]
        np.testing.assert_allclose(r.resource_totals(), expected, rtol=0, atol=1e-10)


def test_whole_chain_and_instrumentation_leave_physics_unchanged():
    with closing(Runner()) as observed, closing(Runner()) as plain:
        observed.enable_metrics()
        for r in (observed, plain):
            r.set_layout(_layout())
            r.set_whole_chain()
            with pytest.raises(RuntimeError):
                r.set_layout(_layout(split=True))
            r.arrivals_array(_batch(2))
            r.advance(2.)
            assert r.time == 2. and r.active() == 0
        rows = observed.drain_metrics()
        assert len(rows) == 2 and not len(plain.drain_metrics()) and not rows['timeout'].any()
        assert (rows['boundaries'] == 2).all()
        assert (rows['colocated'] == rows['boundaries']).all()
        assert (rows['inter'] == 0).all()
        _check_segments(rows)
        assert observed.statistics() == plain.statistics()
        assert observed.macro(0) == plain.macro(0)
        assert observed.verify() == plain.verify()
        np.testing.assert_array_equal(observed.resource_totals(), plain.resource_totals())


@pytest.mark.parametrize('service,access,segment', [(6, 5, 'radio'), (7, 25, 'cpu')])
def test_timeout_counts_partial_segment_but_charges_full_penalty(service, access, segment):
    # Synchronous, identical requests keep the first resource under equal sharing.
    # 128 lidar uploads exceed 1.5s. Telemetry clears the AP then saturates CPU 25.
    with closing(Runner()) as r:
        r.enable_metrics()
        r.set_layout(_layout())
        r.arrivals_array(_batch(128, access=access, service=service))
        r.advance(2.)
        rows = r.drain_metrics()
        assert len(rows) == 128 and rows['timeout'].all()
        assert (rows['e2e'] == 1.5).all() and (rows[segment] > 1.4).all()
        _check_segments(rows)
        assert r.macro(0)['timed_out'] == 128
        assert r.macro(0)['mean_penalized_s'] == 11.5
        assert r.active() == 0 and r.verify()['code'] == 0


@pytest.mark.parametrize('whole', [False, True])
def test_cross_gs_metrics_restore_and_reject_mismatched_scenario(tmp_path, whole):
    with closing(Runner()) as original, closing(Runner()) as resumed:
        original.enable_metrics()
        original.set_layout(_layout(split=not whole))
        original.set_whole_chain(whole)
        cpu, work, inputs, _ = original.physical_tables()
        # Save during the first inter-stage transfer, or during radio upload in
        # the pinned control. Prior resource segments must survive the snapshot.
        elapsed = inputs[0] / 600 if whole else (
            inputs[0] / 300 * 2 + work[0] / cpu[1] + inputs[1] / 1000)
        original.arrivals_array(_batch(1, t=7200. - elapsed))
        original.advance(7200.)
        assert not len(original.drain_metrics()) and original.active() == 1
        path = original.save_physical(tmp_path / 'inflight.bin')
        resumed.restore_physical(path)
        assert resumed.time == 7200. and resumed.active() == 1
        if whole:
            with pytest.raises(RuntimeError):
                resumed.set_layout(_layout(split=True))
        for r in (original, resumed):
            r.arrivals_array(_batch(1, t=7200.01, start=81001))
            r.advance(7202.)
            assert r.active() == 0 and r.verify()['code'] == 0
            assert r.macro(0)['completed'] == r.macro(1)['completed'] == 1
        rows = original.drain_metrics()
        np.testing.assert_array_equal(rows, resumed.drain_metrics())
        assert sorted(rows['id']) == [81000, 81001]
        if whole:
            assert (rows['inter'] == 0).all()
        else:
            assert (rows['inter'] > 0).all()
        _check_segments(rows)
        np.testing.assert_array_equal(original.resource_totals(), resumed.resource_totals())
        # Byte 16 begins the CPU table immediately after the schema header.
        for offset in (10, 16):
            data = bytearray(path.read_bytes())
            data[offset] ^= 1
            damaged = tmp_path / f'mismatch_{offset}.bin'
            damaged.write_bytes(data)
            with pytest.raises(RuntimeError):
                resumed.restore_physical(damaged)
