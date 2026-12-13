"""Paired scheduling checks using only frozen records or synthetic scores."""
import numpy as np
import pytest

from comparison.city_review import compare_first_dispatch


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
