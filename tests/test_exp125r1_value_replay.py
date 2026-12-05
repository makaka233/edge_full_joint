"""Causal audit wiring, with no physical environment construction."""
import numpy as np
import torch
from scripts.exp125r1_value_replay import OldMechanism, GAMMA, horizon_association


class FakeValue:
    def __init__(self):self.updates=0;self.observed=[];self.batches=[]
    def value(self,state,target=False):assert target;return 10.
    def target_offsets(self,batch):return torch.zeros(len(batch))
    def observe_targets(self,targets):self.observed.extend(targets.tolist())
    def update(self,batch,update_statistics=True):
        assert not update_statistics
        self.batches.append([dict(t) for t in batch]);self.updates+=1
        return dict(actual_samples=len(batch))


def rows(start,count=8,terminal=False):
    return [dict(global_gs=i,period=i,world='w',rho=-1.,after={'known':True},terminal=terminal and i==start+count-1,
        D_version=i//8,S_version=i//8,T_version=i//8) for i in range(start,start+count)]


def mechanism(repeat):
    obj=OldMechanism.__new__(OldMechanism);obj.learner=FakeValue();obj.repeat=repeat;obj.retained=[]
    return obj


def test_old_targets_are_only_fresh_block_and_real_bootstrap():
    m=mechanism(False);out=m.ingest(rows(1))
    expected=-sum(GAMMA**i for i in range(8))+GAMMA**8*10.
    assert np.isclose(out['fresh_targets'][0],expected)
    assert len(m.learner.batches[-1])==8
    assert all('factual_return' not in t for t in m.learner.batches[-1])


def test_replay_control_preserves_old_labels_without_readmitting_statistics():
    m=mechanism(True);first=m.ingest(rows(1));second=m.ingest(rows(9))
    assert [t['target'] for t in m.learner.batches[1]][:8]==first['fresh_targets']
    assert len(m.learner.batches[1])==16 and len(m.learner.observed)==16
    assert second['retained_samples']==16


def test_real_terminal_zero_bootstrap_and_clear_world():
    m=mechanism(True);out=m.ingest(rows(1,terminal=True))
    assert out['bootstrap']==0 and m.retained==[]
    assert out['fresh_targets'][-1]==-1.


def test_block_position_artifact_detected_without_future_labels():
    audit=[dict(period=i,target=-(8-(i-1)%8)) for i in range(1,169)]
    result=horizon_association(audit)
    assert np.isclose(result['linear_R2'],1.) and np.isclose(result['grouped_variance_explained'],1.)
