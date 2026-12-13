"""No physical calls. Synthetic scalar labels exercise gradient and restore invariants."""
from hashlib import sha256
import json

import pytest
import torch

from edge_d.graph_action import Proposal, Solution, gaussian_log_density
from edge_joint.native7200.validation import urban_value as v
from edge_joint.native7200.validation.urban_value_step import loss_and_direction


def test_score_has_correct_pair_scale_and_sign():
    mean = torch.zeros((2, 3), dtype=torch.double, requires_grad=True)
    arms = [Proposal(None, mean, z, gaussian_log_density(mean,z,.5))
            for z in [torch.full_like(mean, i/10) for i in range(8)]]
    rewards = [0., 1., 3., 4., 8., 9., 99., 100.]
    loss, g, b = loss_and_direction(arms, rewards)
    assert b == [1., 0., 4., 3., 9., 8., 100., 99.]
    torch.testing.assert_close(g, torch.full_like(mean, .2))
    torch.testing.assert_close(torch.autograd.grad(loss,mean)[0], -g)
    assert torch.equal(loss_and_direction(arms, [1.]*8)[1], torch.zeros_like(mean))
    with pytest.raises(ValueError, match='Incomplete'):
        loss_and_direction(arms[:-1], rewards[:-1])


def test_adam_roundtrip_and_evaluation_isolation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    hw = v.city_profile()['hardware']
    state = v.cold(hw)
    head = v.DensityHead(*v.resources(hw))
    # Deliberately avoid MILP and native code in the unit test.
    monkeypatch.setattr(head,'solve',lambda z: Solution(z>0.,0,0.,0.))
    seen = []

    def stub(case,n,actions):
        key = case[2]
        seen.append((key,n,len(actions)))
        folder = tmp_path/str(key)
        folder.mkdir()
        rows = []
        for i,(name,x) in enumerate(actions.items()):
            reward = -float(i+1)
            (folder/(name+'.jsonl')).write_text(json.dumps(dict(reward_raw=reward)))
            rows.append(dict(arm=name,demand=key,gs=n,request_sha256=str(key),
                             matrix_sha256=sha256(x).hexdigest(),reward=reward,completed_ms=1.,
                             penalized_ms=-reward,p99_completed_ms=1.,timeouts=0,holding=.2,
                             switch=0,cpu_peak_util=.3,wired_peak_util=.2,end_active=0))
        return rows

    train,frozen = v.train(tmp_path,state,head,stub,'test')
    assert len(train)==16 and set(frozen)=={(15,0),(15,1),(16,0),(16,1)}
    for s in v.SEEDS:
        a,b = frozen[s,0], frozen[s,1]
        assert a[2] == b[2] and v.fingerprint(a[0]) != v.fingerprint(b[0])
        assert not a[1].state and all(k['step']==1 for k in b[1].state.values())
        with pytest.raises(ValueError, match='identity'):
            v.restore(tmp_path/f's{s}_v1.pt',state,'test',s,0)
    test,changes = v.evaluate(tmp_path,state,head,stub,frozen)
    assert len(test)==16 and len(changes)==8
    assert sum(n*arms for _,n,arms in seen)==80 and len(set(k for k,_,_ in seen))==6
    assert all(not p['passes'] and p['reward']==-2 for p in changes)
    for p in changes:
        assert p['changed_bits']==2*p['same_stage_moves']+p['count_changes']


def test_mismatched_pairs_fail_closed(tmp_path):
    a = dict(request_sha256='x', draw=42, version=0)
    for fields in [dict(draw=9), dict(request_sha256='y')]:
        with pytest.raises(ValueError,match='Unpaired'):
            v.compare(a,dict(a,version=1,**fields),{})
    with pytest.raises(ValueError,match='fresh'):
        v.run(tmp_path/'old')
