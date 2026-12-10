from edge_joint.multiscale.fluid import FluidNetwork
from edge_joint.multiscale.joint import JointHooks, JointTrainingBridge, CertifiedSystemReturn
from edge_joint.multiscale.protocol import ValidationError
import numpy as np
import pytest
from .test_multiscale import line


def make_hooks(trace, source='exact_native_state_matched', verifier=None):
    return JointHooks(
        propose_d=lambda state: 'D proposal',
        decide_t=lambda state,proposal: 'KEEP' if len(trace['s'])<4 else 'REDEPLOY',
        update_s=lambda gs,probe: trace['s'].append(gs),
        update_d=lambda batch: trace['d'].append([row['gs'] for row in batch]),
        update_t=lambda batch: trace['t'].append([row['gs'] for row in batch]),
        demand_and_graph=lambda gs,state,action,proposal:(np.array([0.001,0.]),None),
        probe=lambda gs,state: {'valid_native_transitions':[]},
        system_return=lambda gs,state:CertifiedSystemReturn(gs,-1.,.2,.5,0.,source,f'cert-{gs}'),
        verify_system_return=verifier
    )


def test_joint_block_updates_avoid_keep_credit():
    trace={'s':[],'d':[],'t':[]}
    bridge=JointTrainingBridge(FluidNetwork(line()),make_hooks(trace,verifier=lambda _: True),step_seconds=900.)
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


def test_claimed_provenance_without_independent_verifier_fails_closed():
    trace={'s':[],'d':[],'t':[]}
    b=JointTrainingBridge(FluidNetwork(line()),make_hooks(trace),step_seconds=900.)
    with pytest.raises(ValidationError,match='verifier'):b.run(8)
    assert b.fluid.state.time==0.
    assert trace=={'s':[],'d':[],'t':[]}


def test_external_verifier_rejection_rolls_back_period_state():
    trace={'s':[],'d':[],'t':[]}
    b=JointTrainingBridge(FluidNetwork(line()),make_hooks(trace,verifier=lambda _: False),step_seconds=900.)
    with pytest.raises(ValidationError,match='verifier'):b.run(8)
    assert b.fluid.state.time==0.
    assert b.fluid.state.admitted==0.
