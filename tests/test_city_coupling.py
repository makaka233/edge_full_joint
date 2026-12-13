"""Paired scheduling checks using only frozen records or synthetic scores."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from comparison.city_review import compare_first_dispatch
from simulation.native.paths import PROJECT, RESULTS


def test_downstream_alone_can_reverse_the_first_choice(monkeypatch):
    from simulation import city_budget
    monkeypatch.setattr(city_budget, 'path_time', lambda p: np.array([[0.,1.],[1.,0.]]))
    original = np.array([[1,1],[1,0]],bool)
    changed = np.array([[1,1],[0,1]],bool)
    identity = dict(profile=dict(cpu=[20,20]),
                    services=dict(input=[.1,1.], work=[2,2], services=[[0,1]]))
    f = np.array([[[1,0,0,0,1,1.1],[1,0,0,.1,1,.1]]],dtype='f4')
    data = dict(features_0=f, actions_0=np.array([1]), ids_0=np.array([0]), next_0=np.array([1]))
    result = compare_first_dispatch(data,0,original,changed,identity,np.array([1,0]))
    assert result['changed'] == 1
    assert result['isolated']['equal_prior_loss_ms'] == pytest.approx(450.)
    assert result['free_interstage']['equal_prior_loss_ms'] == pytest.approx(0.)
    data['actions_0'][0] = 0
    with pytest.raises(ValueError, match='P3 reconstruction'):
        compare_first_dispatch(data,0,original,changed,identity,np.array([1,0]))
    changed[0,0] = False
    with pytest.raises(ValueError, match='eligibility'):
        compare_first_dispatch(data,0,original,changed,identity,np.array([1,0]))


def test_all_controlled_first_decisions(tmp_path):
    root = RESULTS/'ENV_COUPLING_20261213'
    out = tmp_path/'review'
    subprocess.run([sys.executable,'-B','-m','comparison.city_review','--coupling',
                    '--input',str(root),'--output',str(out)], cwd=PROJECT, check=True,
                   env=dict(os.environ, EDGE_CITY_RESOURCE='16043', EDGE_CITY_PROFILE='regional'))
    data = json.loads((out/'coupling.json').read_bytes())
    assert data == json.loads((root/'verified/coupling.json').read_bytes())
    assert data['physical_gs'] == 48 and data['traced'] == 968110
    assert data['changed'] == 570993
    for group in data['groups']:
        for row in group['dispatch'].values():
            assert row['free_interstage']['equal_prior_loss_ms'] == pytest.approx(0.)
            assert row['free_interstage']['no_common_minimum_pct'] == 0.
            assert row['isolated']['equal_prior_loss_ms'] > 0
            assert 0 < row['other_day_modal_pct'] <= 100
