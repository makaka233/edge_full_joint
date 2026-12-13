"""Profile isolation and physical units. No requests are submitted to the engine."""
import json
from pathlib import Path

import pytest

from simulation.native.inputs import apply_city_profile

CONFIG = Path(__file__).resolve().parents[1] / 'configs'


def load(name):
    return json.loads((CONFIG / (name+'.yaml')).read_bytes())


def test_profiles_share_demand_and_all_non_boundary_parameters():
    a, b = load('city'), load('city')
    x, y = load('city_demand'), load('city_demand')
    apply_city_profile(a, x, 'compact')
    apply_city_profile(b, y, 'dense')
    assert x == y
    assert x['mobile']['work_mix'][0] == x['mobile']['work_mix'][-1] == 4/11
    for source in (x['mobile'], x['fixed']):
        for name, values in source.items():
            if name.endswith('_mix'):
                assert sum(values) == pytest.approx(1)
                assert max(values)/min(values) in (1,4)
    u, v = (profile['services'].pop('input') for profile in (a,b))
    assert a == b
    for chain in load('services')['services']:
        assert u[chain[0]] == v[chain[0]]
        assert all(v[j] >= u[j] for j in chain[1:])
    assert v[4] == 8*(32 + 128*128*32*2)/1e6
    assert v[7] == v[19] == 8*(32 + 2*1024**2)/1e6


def test_profile_switch_is_process_local(monkeypatch, capsys):
    import main
    monkeypatch.setenv('EDGE_CITY_PROFILE','dense')
    assert 'EDGE_CITY_PROFILE' not in main.environment()
    assert main.main(['city-check', '--city-key','100', '--city-profile','compact',
                      '--paired','--seed','100','--output','runs/results/example/run','--dry-run']) == 0
    assert json.loads(capsys.readouterr().out)['city_profile'] == 'compact'
    with pytest.raises(ValueError):
        apply_city_profile(load('city'), load('city_demand'), 'unknown')
