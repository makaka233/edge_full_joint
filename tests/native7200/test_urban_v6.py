"""Critic data, observability, exposure, and physical join contracts."""
from collections import Counter
import numpy as np
import pytest
import sys
import torch

from edge_d.relative_critic import fit, relative_loss
from edge_joint.native7200.validation.urban_v6 import CASES, join
from edge_joint.native7200.validation.urban_v6_data import ARCHIVE, archive, features, layout, read
from edge_joint.native7200.validation.urban_profile import city_profile


def test_frozen_forecast_cli(monkeypatch, tmp_path):
    from edge_joint.native7200.validation import prototype_city, urban_v6
    argv = ['env-d', '--urban-d-v6', '--run', '--output', str(tmp_path/'run')]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        prototype_city.main()
    monkeypatch.setattr(urban_v6, 'run', lambda out, prep: (out,prep))
    argv.extend(['--forecast',str(tmp_path/'lock')])
    assert prototype_city.main()==(tmp_path/'run',tmp_path/'lock')


@pytest.fixture(scope='module')
def data():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield archive(city_profile()['hardware'])
    finally:
        torch.set_num_threads(old)


def test_no_clock_in_action_features():
    hw = city_profile()['hardware']
    encoded = next(iter(read(ARCHIVE/'20271801/plans.json').values()))[0]
    x = layout(encoded,hw)
    z,h,q = features(hw,np.stack([x,x]),[0,6])
    assert torch.equal(z[0,:,:-4],z[1,:,:-4])
    assert not torch.equal(z[0,:,-4:],z[1,:,-4:])
    assert h[0]==h[1] and q[0]==q[1]
    with pytest.raises(ValueError):
        layout('00'*112,hw)


def test_exposure_and_blind(data):
    x,y,rows = data
    assert len(rows)==256 and len({r['request_sha256'] for r in rows})==32
    assert len({r['matrix_sha256'] for r in rows})==256
    sequence = []
    for steps, blind in ((32,False),(64,False),(128,False),(256,False),(128,True)):
        model,_,log = fit(x,y,steps,blind)
        order = [int(k) for r in log for k in r['tape_indices'].split(',')]
        assert len(log)==steps and Counter(order)=={k:8 for k in range(32)}
        assert sum(r['samples'] for r in log)==2048
        if sequence:
            assert order==sequence
        sequence = order
        if blind:
            changed=x.clone()
            changed[...,-4:] = 0
            assert torch.equal(model(x),model(changed))


def test_service_decomposition(data):
    x,y,rows = data
    np.testing.assert_allclose(-y.sum(-1).flatten().numpy(),
                               [r['reward']+r['holding'] for r in rows],atol=1e-7,rtol=0)
    # An arbitrary common per-tape service shift must not change within-tape loss.
    target = torch.zeros_like(y)
    offset = torch.arange(320).reshape(32,1,10)
    torch.testing.assert_close(relative_loss(y,target),relative_loss(y+offset,target))
    with pytest.raises(ValueError):
        relative_loss(y[:,:1],target[:,:1])


def test_bad_alignment():
    rows = [[dict(arm=str(i), day=d, slot=s, demand=k, gs=1, request_sha256=str(k), completed=3,
                  arrived=3,timeouts=0, pending_target=0,switch=0,changes=0,
                  reward=-4., penalized_ms=390., holding=.1) for i in range(12)] for d,s,k in CASES]
    predictions = dict(scores=[{'arm':r['arm']} for block in rows for r in block])
    assert len(join(predictions,rows,set())[0])==96
    with pytest.raises(ValueError):
        join(predictions,rows,{'20272003'})
    rows[-1][0]['reward']=-5.
    with pytest.raises(ValueError):
        join(predictions,rows,set())
