from edge_joint.multiscale.fluid import FluidNetwork
from edge_joint.multiscale.joint import JointHooks, JointTrainingBridge, CertifiedSystemReturn
from edge_joint.multiscale.protocol import ValidationError
import numpy as np
import pytest
from .test_multiscale import line


def make_hooks(trace, source='exact_native_state_matched'):
    return JointHooks(
        propose_d=lambda state: 'D proposal',
        decide_t=lambda state,proposal: 'KEEP' if len(trace['s'])<4 else 'REDEPLOY',
        update_s=lambda gs,probe: trace['s'].append(gs),
        update_d=lambda batch: trace['d'].append([row['gs'] for row in batch]),
        update_t=lambda batch: trace['t'].append([row['gs'] for row in batch]),
        demand_and_graph=lambda gs,state,action,proposal:(np.array([0.001,0.]),None),
        probe=lambda gs,state: {'valid_native_transitions':[]},
        system_return=lambda gs,state:CertifiedSystemReturn(gs,-1.,.2,.5,0.,source,f'cert-{gs}'),
        verify_return=lambda reward, gs: reward.period==gs and reward.provenance=='exact_native_state_matched'
    )


def test_joint_block_updates_avoid_keep_credit():
    trace={'s':[],'d':[],'t':[]}
    bridge=JointTrainingBridge(FluidNetwork(line()),make_hooks(trace),step_seconds=900.)
    rows=bridge.run(8)
    assert trace['s']==list(range(1,9))
    assert trace['d']==[[1,5,6,7,8]]
    assert trace['t']==[list(range(1,9))]
    assert rows[-1]['macro_time']==8*7200.


def test_uncertified_reward_cannot_train():
    trace={'s':[],'d':[],'t':[]}
    bridge=JointTrainingBridge(FluidNetwork(line()),make_hooks(trace,'unvalidated_surrogate'))
    with pytest.raises(ValidationError):bridge.run(8)
    assert trace['s']==[] and trace['d']==[] and trace['t']==[]


def test_verifier_is_mandatory_for_training():
    trace={'s':[],'d':[],'t':[]}
    h=make_hooks(trace)
    h.verify_return=None
    with pytest.raises(ValidationError,match='independent auditor'):
        JointTrainingBridge(FluidNetwork(line()),h,step_seconds=900.).run(8)
    assert trace['s']==[]
