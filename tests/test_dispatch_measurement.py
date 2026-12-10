import numpy as np
import pytest
from types import SimpleNamespace
from edge_joint.multiscale.dispatch_measurement import native_dispatch_evidence
from edge_joint.multiscale.native_probe import sample_fresh_window


def fake_native():
    c=SimpleNamespace(n=3,k=3,services=[[0,1],[2]])
    arr0=SimpleNamespace(access=0,service=0)
    arr1=SimpleNamespace(access=2,service=1)
    q0=SimpleNamespace(arrival=arr0,trace=[(0,'ready',0.,1),(0,'finish',.2,1),(1,'ready',.2,2)])
    q1=SimpleNamespace(arrival=arr1,trace=[(0,'ready',.01,0)])
    return SimpleNamespace(c=c,requests=[q0,q1],decisions=3,trace_enabled=True)


def test_ready_trace_source_and_stage_identity():
    e=native_dispatch_evidence(fake_native())
    assert e.decisions==3
    assert e.counts[0,0,1]==1
    assert e.counts[1,1,2]==1
    assert e.counts[2,2,0]==1
    assert e.observed_rows.sum()==3


def test_unobserved_route_must_be_labeled_inferred():
    e=native_dispatch_evidence(fake_native())
    with pytest.raises(ValueError):e.proportions()
    p=np.full((3,3,3),1/3)
    d=e.proportions(fallback=p)
    assert d['measured_rows']==3 and d['inferred_rows']==6
    assert d['probability'][1,1,2]==1
    assert d['source']=='factual_plus_model_inferred'


def test_incomplete_trace_or_false_sample_rejected():
    sim=fake_native()
    sim.trace_enabled=False
    with pytest.raises(ValueError):native_dispatch_evidence(sim)
    sim.trace_enabled=True
    sim.decisions=4
    with pytest.raises(ValueError):native_dispatch_evidence(sim)


def test_probe_can_collect_actual_native_ready_route_counts():
    class Env:
        def __init__(self):
            self.c=SimpleNamespace(n=3,k=3,services=[[0,1],[2]])
            self.w=SimpleNamespace(t=0.)
    class Arr:
        def __init__(self):self.time=1.
    class Sim:
        def __init__(self,env,initial,scheduler,step,version,collect):
            self.c=env.c;self.trace_enabled=False;self.requests=[];self.transitions=[];self.decisions=0
        def add_arrivals(self,arrivals):
            self.requests=[SimpleNamespace(arrival=SimpleNamespace(time=1.,access=0,service=0),
                finish=1.4,trace=[(0,'ready',1.1,1),(1,'ready',1.2,2)])]
            self.decisions=2
        def run_until(self,t):self.now=t
        def verify(self):return 0.,0.
        def result(self,*args):return dict(arrivals=1,completed=1)
        def end_replay(self):pass
    out=sample_fresh_window(Env(),np.ones((3,3),bool),None,[Arr()],simulator_class=Sim,capture_dispatch=True)
    assert out.dispatch_evidence.decisions==2
    assert out.dispatch_evidence.counts[1,1,2]==1
    assert out.measurement.state_matched is False
