"""Offline V5 training sample reconciliation. No physical execution."""
import json

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_v5_training as training
from edge_joint.native7200.validation.urban_v5 import ROOT


def _first(policy):
    root = ROOT/'run'
    stats = json.loads((root/'update1.json').read_bytes())[f's15_{policy}']
    records = training._rows(root/'batch0.csv')
    return [r for r in records if r['seed']=='15' and r['policy']==policy], stats


@pytest.mark.parametrize('policy',['A','B'])
def test_first_training_batch_and_distinct_parameter_spaces(policy):
    rows, stats = _first(policy)
    result = training._batch(rows,15,policy,0,stats,None)
    assert result['mean_reward'] == sum(float(r['reward']) for r in rows)/8
    assert result['weighted_penalized_ms'] == pytest.approx(sum(
        int(r['arrived'])*float(r['penalized_ms']) for r in rows)/result['arrived'])
    if policy=='A':
        assert result['A_parameter_grad_norm'] == stats['raw_gradient_norm']
        assert result['A_KL_896'] == stats['shift']['latent_kl']
        assert result['B_coordinate_grad_norm'] is result['B_KL_4'] is None
    else:
        assert result['A_parameter_grad_norm'] is result['A_KL_896'] is None
        assert result['B_KL_4'] == pytest.approx(.5)
        assert np.allclose([result['B_after_'+k] for k in training.COORDS],stats['after'])


@pytest.mark.parametrize('fault',['draw','index','timeouts','model','return','gradient','kl'])
def test_training_drift_rejected(fault):
    rows, stats = _first('B')
    if fault=='return':
        stats['rewards'][0] += 1
    elif fault=='gradient':
        stats['gradient'][2] += 1
    elif fault=='kl':
        stats['latent_kl'] += 1
    else:
        rows[0][fault] = '123456'
    with pytest.raises(ValueError):
        training._batch(rows,15,'B',0,stats,None)


def test_no_interpolation_or_dropped_samples():
    records = [dict(seed=str(s),policy=p,version=str(i//8),index=str(i%8),
                    reward=str(-1-i),completed_ms=str(200+i),penalized_ms=str(200+i),timeouts='0')
               for s,p in training.ARMS for i in range(64)]
    figure = training._samples(records)
    assert len(figure.axes)==16
    for ax in figure.axes:
        assert not ax.lines
        assert np.array_equal(ax.collections[0].get_offsets()[:,0],np.arange(1,65))
    assert min(figure.axes[0].collections[0].get_offsets()[:,1]) == -64
