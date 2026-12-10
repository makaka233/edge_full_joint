"""Only in original checkout: verify analytic KKT integrates with native chain."""
import numpy as np
import pytest
from edge_joint.multiscale.virtual_kkt import convert_empty_native_resources
from edge_joint.multiscale.exact_stream import streaming_simulator_type
from .test_exact_native_compat import world_pair


def test_virtual_kkt_original_stage_callbacks_and_conservation():
    model,period,env=world_pair()
    layout=np.array([[1,1],[1,1]],bool)
    cls=streaming_simulator_type(period.PeriodSimulator)
    sim=cls(env,layout,lambda obs,mask:0,1,0,False)
    convert_empty_native_resources(sim)
    arrivals=[model.Arrival(.1*i,i%4,i%2,0) for i in range(1,40)]
    sim.add_arrivals(arrivals)
    sim.run_until(40.)
    sim.compact()
    assert sim.active_requests==0
    assert sim.total_native_arrivals==len(arrivals)
    assert sim.total_native_completions==len(arrivals)
    assert all(r.submitted-r.served==pytest.approx(r.outstanding(),abs=1e-6)
               for r in sim.resources)
    assert sim.stream_checkpoint().active_requests==0


def test_virtual_kkt_original_snapshot_stays_legal_during_overload():
    model,period,env=world_pair()
    layout=np.array([[1,0],[1,0]],bool)
    cls=streaming_simulator_type(period.PeriodSimulator)
    sim=cls(env,layout,lambda obs,mask:0,1,0,False,max_active=2000)
    convert_empty_native_resources(sim)
    sim.add_arrivals([model.Arrival(.04*i,i%4,0,0) for i in range(1,200)])
    sim.run_until(4.)
    sim.compact()
    snap=sim.stream_checkpoint()
    assert snap.active_requests>0
    assert np.isfinite(snap.resource_work).all()
    assert max(abs(r.submitted-r.served-r.outstanding()) for r in sim.resources)<1e-6
