"""Nonterminal native windows must keep physical jobs and open S transitions."""
from types import SimpleNamespace
import pytest
from edge_joint.multiscale.native_continuous import advance_native_reference
from edge_joint.multiscale.protocol import ValidationError


class DummyResource:
    capacity=2.
    def outstanding(self):return 1.


class NativeTraceStub:
    def __init__(self):
        self.now=0.;self.version=4;self.collect=True;self.transitions=[]
        self.active_requests=0;self.requests=[];self.resources=[DummyResource()]
        self.deployment=__import__('numpy').array([[True]])
    def add_arrivals(self,arrivals):
        for arrival in arrivals:
            self.requests.append(SimpleNamespace(arrival=arrival,finish=None))
            self.active_requests+=1
    def run_until(self,time):
        self.now=time
        # Only finish earlier cohort at 2.1s; this proves pending continuity.
        for r in self.requests:
            if r.finish is None and self.now-r.arrival.time>=2.:
                r.finish=r.arrival.time+2.
                self.active_requests-=1
                self.transitions.append(('native_event',r.arrival.time))
    def verify(self):return 0.,0.


def test_reference_keeps_old_requests_and_does_not_terminalize_at_boundaries():
    sim=NativeTraceStub()
    A=lambda t:SimpleNamespace(time=t)
    w1=advance_native_reference(sim,[A(.1),A(.2)],end=1.)
    assert w1.unfinished_from_cohort==2 and w1.new_s_transitions==0
    assert w1.checkpoint.active_requests==2 and not w1.measurement.queued_at_start
    assert w1.measurement.state_matched is False
    w2=advance_native_reference(sim,[A(1.1)],end=3.)
    assert w2.measurement.queued_at_start
    assert w2.new_s_transitions==2  # old cohort completes in later period
    assert len(w2.new_transition_records)==2
    assert w1.new_transition_records==()
    assert w2.unfinished_from_cohort==1
    assert w2.checkpoint.active_requests==1
    assert len(sim.requests)==3
    assert not hasattr(sim,'end_replay')


def test_continuous_reference_fails_on_duplicate_time_or_nonmatching_arrivals():
    sim=NativeTraceStub()
    A=lambda t:SimpleNamespace(time=t)
    with pytest.raises(ValidationError):advance_native_reference(sim,[A(1.1)],end=1.)
    with pytest.raises(ValidationError):advance_native_reference(sim,[],end=0.)
    assert sim.now==0. and len(sim.requests)==0
