"""P9: truthful stage identity on legacy 24-feature CPU and background jobs."""
from types import SimpleNamespace
import numpy as np
import pytest

from edge_joint.placement_state import capture_resources


def setup_sim():
    env=SimpleNamespace(K=2,N=1,c=SimpleNamespace(services=[[1]]),
                        w=SimpleNamespace(directed=[],stages=np.array([[1.,0.],[2.,0.]])))
    request=SimpleNamespace(id=0,arrival=SimpleNamespace(service=0),index=0,
                            pending=(None,None,0,0,0),current_handle=('cpu',0,11))
    job=SimpleNamespace(stage_id=-1,remaining=2.0,rate=.5)
    bg=SimpleNamespace(stage_id=-1,remaining=1.0,rate=.1)
    resource=SimpleNamespace(last=3.,jobs={11:job,12:bg})
    sim=SimpleNamespace(cpu_requests={0},cpu=[resource],wired=[],requests=[request],now=4.,
                        job_specs={11:dict(owner='request',id=0),12:dict(owner='background',id='bg')})
    return env,sim


def test_legacy_cpu_without_stage_metadata_still_reports_real_request_stage():
    env,sim=setup_sim()
    snapshot=capture_resources(env,sim)
    assert snapshot.cpu_work[1,0]==pytest.approx(1.5)
    assert snapshot.cpu_jobs[1,0]==1
    assert snapshot.cpu_work[0,0]==0.
    assert snapshot.wired_work.size==0


def test_observation_rejects_unknown_cpu_job_instead_of_mislabeling():
    env,sim=setup_sim()
    del sim.job_specs[11]
    with pytest.raises(AssertionError,match='owner record'):
        capture_resources(env,sim)


def test_cpu_stage_identity_must_match_active_job_owner():
    env,sim=setup_sim()
    sim.requests[0].current_handle=('cpu',0,99)
    with pytest.raises(AssertionError,match='disagrees'):
        capture_resources(env,sim)
