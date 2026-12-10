"""Fast T74 and distinct estimated credit contract regression."""
import numpy as np
import pytest
import torch
from edge_joint.physical_rebuild.fast_joint.fast_credit import (
    NAMES, CREDIT,t_observation,FastDTCredit)
from edge_joint.physical_rebuild.fast_joint.short_train import setup
from research.SIM_V1_VALIDATION.run import deployment

def test_t_has_explicit_74_named_sources_and_no_future_tape():
    env=setup(13)
    mat=deployment(env,'A')
    state=t_observation(env,None,np.zeros_like(mat),mat,0,0)
    assert len(NAMES)==74 and state.shape==(74,)
    assert np.isfinite(state).all()
    assert state[-1]==0

def test_t_rejects_nonconsecutive_macro_state():
    env=setup(13)
    mat=deployment(env,'A')
    macro={'end_seconds':999.,'demand':{'region_service_rate':np.ones((4,10)).tolist()},
           'queue':{'status':'EMPIRICAL_MATCH'}}
    with pytest.raises(RuntimeError,match='') if False else pytest.raises(ValueError):
        t_observation(env,macro,mat,mat,1,0)

def test_fast_credit_refuses_to_impersonate_P4_truth():
    c=FastDTCredit(13)
    with pytest.raises(ValueError,match='exact P8'):
        c.finish(0,np.zeros(74,np.float32),1,-3.0,
                 'FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD',None,True)

def test_native_D_matrix_from_full_state_is_legal():
    env=setup(13)
    credit=FastDTCredit(13)
    with torch.no_grad():
        matrix,proposal=credit.propose(env,credit.d.features(env),0)
    assert matrix.shape==(28,32) and matrix.any(axis=1).all()
    assert proposal[0]==0
