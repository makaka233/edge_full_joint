import numpy as np
import pytest
from types import SimpleNamespace
from edge_joint.multiscale.native_pair import PairedNativeFluidReference,arrival_digest
from edge_joint.multiscale.native_sparse import NativeSparseFluid
from edge_joint.multiscale.protocol import ValidationError
from .test_age_ledger import mini_world,probabilities


class TinyNativeResource:
    def __init__(self,capacity):self.capacity=capacity
    def outstanding(self):return 0.


class TinyNativeReference:
    """Minimal independent reference stub, not the original physics engine."""
    def __init__(self,world,layout):
        self.now=0.;self.version=3;self.active_requests=0
        self.deployment=layout.copy();self.requests=[];self.transitions=[]
        self.resources=[TinyNativeResource(x) for x in
             [*world.nodes[:,0],*(e[2] for e in world.directed),*world.nodes[:,3]]]
    def verify(self):return (0.,0.)
    def add_arrivals(self,arrivals):
        for a in arrivals:
            self.requests.append(SimpleNamespace(arrival=a,finish=None))
            self.active_requests+=1
    def run_until(self,end):
        self.now=end
        for r in self.requests:
            if r.finish is None and end-r.arrival.time >= 1.:
                r.finish=r.arrival.time+1.
                self.active_requests-=1


def setup():
    w=mini_world(cpu=2.)
    model=NativeSparseFluid(w)
    d=np.array([[1,0],[1,0]],bool)
    model.set_dispatch(d,probabilities(d))
    exact=TinyNativeReference(w,d)
    return exact,model


def test_paired_reference_binds_same_empty_initial_state_and_factual_arrivals():
    exact,fluid=setup()
    pair=PairedNativeFluidReference(exact,fluid,study_id='study',trajectory_id='seed1',policy_version=3)
    A=lambda t:SimpleNamespace(time=t,user=1,access=0,service=0)
    arr=[A(.2),A(.4)]
    result=pair.advance(arr,end=1.,dt=.5)
    assert result.arrival_digest==arrival_digest(arr)
    assert result.exact.measurement.requests==2
    assert result.approximate['admitted']==pytest.approx(2.)
    assert result.error.matched_genesis and result.error.exogenous_trace_matched
    assert result.error.method=='paired_projection_comparison_not_e2e'
    assert result.exact.aggregate_state_matched is False
    result2=pair.advance([],end=2.,dt=.5)
    assert result2.arrival_digest==arrival_digest([])
    assert result2.exact.checkpoint.completed_requests==2


def test_paired_reference_rejects_cold_reset_after_backlog_or_version_drift():
    exact,fluid=setup()
    fluid.queue[fluid.wireless[0,0]]=1.
    with pytest.raises(ValidationError):PairedNativeFluidReference(exact,fluid,
        study_id='a',trajectory_id='b',policy_version=3)
    exact,fluid=setup()
    pair=PairedNativeFluidReference(exact,fluid,study_id='a',trajectory_id='b',policy_version=3)
    exact.version=4
    with pytest.raises(ValidationError):pair.advance([],end=1.)
    assert pair.exact.now==0. and pair.fluid.time==0.


def test_paired_reference_cannot_change_exogenous_service_identity():
    exact,fluid=setup()
    pair=PairedNativeFluidReference(exact,fluid,study_id='a',trajectory_id='b',policy_version=3)
    bad=[SimpleNamespace(time=.1,user=1,access=0,service=8)]
    with pytest.raises(ValidationError):pair.advance(bad,end=1.)
    assert exact.now==0.
