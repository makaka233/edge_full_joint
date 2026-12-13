"""Directed bandwidth, regional path readback and clock-free checkpoint tests."""
from contextlib import closing
import ctypes
import json

import numpy as np
import pytest

from simulation.city_budget import path_time
from simulation.native.configuration import _cpp_array
from simulation.native.paths import CONFIG, NATIVE


def test_usable_rate_changes_only_routes_crossing_the_directed_link():
    profile = json.loads((CONFIG/'environment.yaml').read_bytes())
    text = (NATIVE/'scenario.hpp').read_text(encoding='utf-8')
    initial = path_time(profile)
    np.testing.assert_allclose(initial, _cpp_array(text,'PATH_TIME'), rtol=1e-13, atol=0)
    links = [pair for a,b,_ in profile['edges'] for pair in ((a,b),(b,a))]
    target = links.index((0,8))
    assert profile['directed_bandwidth_mbps'][target] == 200
    profile['directed_bandwidth_mbps'][target] = 50
    via_target = (np.array(_cpp_array(text,'ROUTE')) == target).any(axis=2)
    observed = path_time(profile)
    np.testing.assert_allclose(observed - initial, via_target*(1/50-1/200), atol=1e-15)
    assert observed[0,8] == 1/50 and observed[8,0] == 1/200
    assert np.all(np.diag(observed) == 0)


@pytest.mark.parametrize('bad', [[1]*103, [0]*104, [np.nan]*104, [np.inf]*104])
def test_invalid_link_table_rejected(bad):
    with pytest.raises(ValueError):
        path_time({'directed_bandwidth_mbps': bad})


@pytest.mark.parametrize('key', ['16043', '16044'])
def test_ready_export_matches_frozen_inputs(tmp_path, key):
    import hashlib
    import subprocess
    import sys
    from simulation.native.paths import PROJECT, RESULTS
    out = tmp_path/'snapshot.json'
    if not out.resolve().is_relative_to(RESULTS.resolve()):
        pytest.skip('Use a --basetemp below runs/results for the launcher export test')
    subprocess.run([sys.executable, '-B', 'main.py', 'city-ready', '--city-key', key,
                    '--output', str(out)], cwd=PROJECT, check=True)
    report = json.loads(out.read_bytes())
    config = report['config']
    data = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert hashlib.sha256(data).hexdigest() == report['config_sha256']
    assert report['physical_gs'] == report['events'] == 0 and report['status'] == 'READY'
    assert config['city_resource'] == key and config['decision_seconds'] == 7200
    assert [c['seed'] for c in config['cases']] == [16041, 16042]
    for case in config['cases']:
        assert case['placement_shape'] == [28, 32, 39] and case['timing_shape'] == [74]
        for source in ('ENV_REGIONAL_20261213', 'ENV_COUPLING_20261213'):
            ref = RESULTS/source/f"d{case['seed']}_r{key}"/'identity.json'
            recorded = json.loads(ref.read_bytes())
            for field in ('demand_config', 'services', 'city_profile'):
                assert config[field] == recorded[field]
            for field, value in config['profile'].items():
                assert value == recorded['profile'][field]
            assert (case['plan'], case['start_day']) == (recorded['plan'], recorded['start_day'])
            for name, x in recorded['fixtures'].items():
                assert case['hosts_by_stage'][name] == [np.flatnonzero(row).tolist() for row in x]


def test_model_identity_separates_profiles_on_same_hardware(monkeypatch):
    from training import checkpoint, evaluation
    for mod in (checkpoint, evaluation):
        monkeypatch.setattr(mod, 'CITY_KEY', '16043')
        monkeypatch.setattr(mod, 'CITY_PROFILE', 'regional')
    before = checkpoint.code_identity()
    monkeypatch.setattr(checkpoint, 'CITY_PROFILE', 'compact')
    assert checkpoint.code_identity() != before
    for attrs in ({'city_profile': 'compact'}, {}):
        weights = dict(city_resource='16043', **attrs)
        monkeypatch.setattr(evaluation.torch, 'load', lambda *args, **kw: weights)
        with pytest.raises(ValueError, match='profile'):
            evaluation.evaluate('unused')


def test_native_link_isolation_and_snapshot_at_zero_clock(tmp_path):
    from simulation.environment import LIB, Runner
    from simulation.native.inputs import ENVIRONMENT
    ptr = ctypes.POINTER(ctypes.c_double)
    with closing(Runner()) as original, closing(Runner()) as fork:
        registered, rates = original.physical_routes()
        np.testing.assert_array_equal(rates, ENVIRONMENT['directed_bandwidth_mbps'])
        live, caps = original.effective_paths()
        np.testing.assert_allclose(registered, live, rtol=1e-13, atol=0)
        np.testing.assert_array_equal(caps, rates)
        changed = rates.copy()
        changed[6] /= 2
        assert LIB.fast_set_city_links(original.handle, changed.ctypes.data_as(ptr)) == 0
        paths, caps = original.effective_paths()
        np.testing.assert_array_equal(caps, changed)
        np.testing.assert_allclose(paths, path_time({'directed_bandwidth_mbps':changed}), rtol=1e-13)
        assert paths[0,8] == pytest.approx(2*live[0,8])
        np.testing.assert_array_equal(fork.effective_paths()[1], rates)
        invalid = changed.copy()
        invalid[0] *= .5
        invalid[-1] = 0.
        assert LIB.fast_set_city_links(original.handle, invalid.ctypes.data_as(ptr)) != 0
        np.testing.assert_array_equal(original.effective_paths()[1], changed)
        snapshot = original.save_physical(tmp_path/'zero_links.bin')
        with pytest.raises(RuntimeError, match='checkpoint'):
            fork.restore_physical(snapshot)
        original.restore_physical(snapshot)
        np.testing.assert_array_equal(original.effective_paths()[1], changed)
        assert original.time == 0 and original.statistics()['events'] == 0
        np.testing.assert_array_equal(original.wired_sharing_s(), np.zeros(104))
        np.testing.assert_array_equal(original.wired_busy_s(), np.zeros(104))
