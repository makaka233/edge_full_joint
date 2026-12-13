"""Fast V4 protocol checks with the retained public artifacts and no native calls."""
import numpy as np
import pytest
import torch

from edge_joint.native7200.validation import urban_v4 as v4
from edge_joint.native7200.validation import urban_v4_audit as audit
from edge_joint.native7200.validation import urban_v4_report as report


def test_registered_design():
    assert len(set(v4.DRAWS+v4.EVAL))==10
    assert len({k for _,_,k in v4.TRAIN+v4.TEST})==6
    assert report.CASES=={case[2]:(*case[:2],d) for case,d in zip(v4.TEST,v4.EVAL,strict=True)}
    assert 2*len(v4.SEEDS)*len(v4.DRAWS)+4*len(report.MODES)*len(report.POLICIES)*len(
        report.CASES)*len(v4.SEEDS)==176
    assert v4.GAP==.0005


def test_common_standard_normal():
    mean = torch.arange(28*32,dtype=torch.double).reshape(28,32)/1024
    z,l = v4.latent(mean,None,None)
    assert torch.equal(z,mean) and l is None
    with pytest.raises(ValueError):
        v4.latent(mean,.5,None)
    a,_ = v4.latent(mean,.5,v4.DRAWS[0])
    b,_ = v4.latent(mean,.005,v4.DRAWS[0])
    torch.testing.assert_close((a-mean)/.5,(b-mean)/.005,rtol=0,atol=2e-14)
    assert .5 < v4.ranking(mean.numpy(),.5) < v4.ranking(mean.numpy(),.005) < 1
    assert v4.ranking(np.zeros((28,32)),.5)==.5


def test_manifest_playback(tmp_path):
    out = tmp_path/'verified'
    root = v4.ROOT/'run'
    audit.run(root,out,False)
    saved = audit.read(out/'checked.json')
    assert saved['frozen_paths']==36 and saved['replayed_steps']==4
    assert len(audit._rows(out/'split_cosines.csv'))==12
    data = report._read(root)
    assert len(data)==36
    pairs = list(report._comparisons(data))
    assert len(pairs)==48
    for pair,services in pairs:
        assert len(services)==10
        assert pair['passes']==(pair['reward']>0 and pair['penalized_ms']<0 and pair['timeouts']<=0)


def test_layout_substitution_rejected():
    hw = v4.city_profile()['hardware']
    state = v4.cold(hw)
    head = audit.DensityHead(*v4.resources(hw))
    root = v4.ROOT/'run'
    name = 's15_L_d0'
    row = next(r for r in audit._rows(root/'train.csv') if r['arm']==name)
    entry = audit.read(root/'locked_train.json')[row['demand']][name]
    bits = bytes.fromhex(entry['hex'])
    entry['hex'] = (bytes([bits[0]^1])+bits[1:]).hex()
    with pytest.raises(ValueError,match='drift'):
        audit.match(root,head,hw,row,entry,v4.candidate(15,state),state,'I','low',830000,15,name)
