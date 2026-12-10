import numpy as np
import pytest
from edge_joint.multiscale.native_probe import sample_fresh_window

class Arrival:
    def __init__(self,t): self.time=t

class Req:
    def __init__(self,t,finish):
        self.arrival=Arrival(t)
        self.finish=finish

class Env:
    class W:
        t=0.
    w=W()

class FakeSimulator:
    def __init__(self,env,initial,scheduler,step,version,collect):
        self.requests=[];self.transitions=[];self.env=env
    def add_arrivals(self,arrivals):
        self.requests=[Req(a.time,a.time+0.2) for a in arrivals]
    def run_until(self,end): self.now=end
    def verify(self):return (0.,0.)
    def result(self,start,end):
        return dict(arrivals=len(self.requests),completed=len(self.requests))
    def end_replay(self): self.transitions.append('stage-transition')

def test_exact_probe_does_not_label_macro_state_matched():
    p=sample_fresh_window(Env(),np.ones((1,1),bool),lambda *x:0,
                          [Arrival(1.),Arrival(2.)],simulator_class=FakeSimulator)
    assert p.measurement.requests==2 and p.measurement.completed==2
    assert p.measurement.state_matched is False
    assert abs(p.measurement.e2e_mean_seconds-0.2)<1e-9
    assert p.transitions==['stage-transition']

def test_fresh_probe_requires_valid_arrival_window():
    with pytest.raises(ValueError):
        sample_fresh_window(Env(),np.ones((1,1),bool),lambda *x:0,
                            [Arrival(25.)],simulator_class=FakeSimulator)
