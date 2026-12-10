"""Exact discrete-event invariants; no fluid latency is accepted as Reward."""
from types import SimpleNamespace
from dataclasses import asdict
import heapq
import math
import numpy as np
import pytest
from edge_joint.multiscale.exact_stream import (
    ExactStreamingMixin, PhysicalBudgetExceeded, streaming_simulator_type)
from edge_joint.multiscale.exact_macro import ExactCohortLedger, ExactMacroRunner
from edge_joint.multiscale.protocol import ValidationError


class FakeResource:
    def __init__(self,sim):
        self.sim=sim
        self.jobs={}
        self.capacity=1.
        self.generation=0
    def outstanding(self):
        return len(self.jobs)
    def complete(self,generation):
        # Record the future callbacks normally scheduled by KKT Resource.
        if generation!=self.generation:
            return


class FakeNative:
    """Small exact event loop for interface tests; not asserted KKT-equivalent."""
    def __init__(self,*,start=0.,duration=0.2,collect=False,initial_layout=None):
        self.now=float(start)
        self.duration=float(duration)
        self.collect=collect
        self.trace_enabled=False
        self.heap=[]
        self.serial=0
        self.events=0
        self.active_requests=0
        self.requests=[]
        self.transitions=[]
        self.local_transitions=[]
        self.resources=[FakeResource(self)]
        self.deployment=np.ones((1,2),bool) if initial_layout is None else np.array(initial_layout,dtype=bool)
        self.scheduler=lambda *_:0
        self.version=0
        self.profile={'physical_seconds':0.}
    def verify(self):
        assert self.active_requests==sum(r.finish is None for r in self.requests)
        return 0.,0.
    def push(self,t,kind,payload):
        self.serial+=1
        heapq.heappush(self.heap,(t,self.serial,kind,payload))
    def add_arrivals(self,arrivals):
        for a in arrivals:self.push(a.time,'arrival',a)
    def arrive(self,arrival):
        r=SimpleNamespace(id=len(self.requests),arrival=arrival,finish=None,index=0)
        self.requests.append(r)
        self.active_requests+=1
        self.push(self.now+self.duration,'callback',lambda:self.finish_stage(r))
    def finish_stage(self,r):
        r.finish=self.now
        self.active_requests-=1
    def run_until(self,end):
        while self.heap and self.heap[0][0]<=end:
            self.now,_,kind,payload=heapq.heappop(self.heap)
            self.events+=1
            if kind=='arrival':self.arrive(payload)
            elif kind=='callback':payload()
            elif kind=='resource':payload[0].complete(payload[1])
        self.now=end
    def redeploy(self,layout):
        self.deployment=np.array(layout,bool)
        return {'switch_cost':.07,'status':'activated'}
    def holding_cost(self):
        return .01 * self.deployment.sum()


class FakeStreaming(ExactStreamingMixin,FakeNative):
    pass


def arrival(t):return SimpleNamespace(time=float(t),user=0,access=0,service=0)


def build_runner(duration=.25,**kw):
    sim=FakeStreaming(duration=duration,**kw)
    return ExactMacroRunner(sim,period_seconds=4.,tail_seconds=1.,
                            delay_weight=10.,failure_penalty_seconds=2.)


def test_exact_streamed_sum_and_quantile_across_macro_boundary():
    e=build_runner(duration=.8)
    first=e.advance([arrival(.1),arrival(3.7)])
    assert first.arrivals==2 and first.scored_from_previous==()
    assert e.sim.active_requests==1
    second=e.advance([arrival(4.1)])
    assert len(second.scored_from_previous)==1
    receipt=second.scored_from_previous[0]
    assert receipt.gs==0 and receipt.actual_score_time==5.
    assert receipt.arrivals==2 and receipt.censored==0
    assert receipt.completed_by_deadline==2
    assert receipt.mean_penalized_e2e_seconds==pytest.approx(.8)
    assert receipt.reward_raw==pytest.approx(-(8+.02))
    assert e.sim.active_requests==0
    assert e.sim.total_native_arrivals==3
    assert e.sim.total_native_completions==3
    assert e.sim.pruned_requests==3
    rows=e.complete_last_cohort(terminal_no_new_demand=True)
    assert len(rows)==1 and rows[0].gs==1
    assert e.report()['pending_periods']==[]


def test_exact_deadline_censors_even_though_job_runs_to_real_completion():
    e=build_runner(duration=1.9)
    e.advance([arrival(.2),arrival(3.9)])
    assert e.sim.active_requests==1
    step=e.advance([])
    scored=step.scored_from_previous[0]
    assert scored.completed_by_deadline==1
    assert scored.censored==1
    expected=(1.9 + (5.-3.9+2.))/2
    assert scored.mean_penalized_e2e_seconds==pytest.approx(expected)
    assert e.sim.active_requests==0
    assert e.sim.total_native_completions==2
    # A late physical completion is never charged as a second on-time result.
    assert e.receipts[0]==scored


def test_exact_streaming_bounds_memory_in_stable_30_epoch_run():
    e=build_runner(duration=.1)
    for k in range(30):
        row=e.advance([arrival(k*4+.2),arrival(k*4+.3)])
        assert row.active==0
        assert len(e.sim.requests)==0
        assert e.sim.stream_stats().heap_entries==0
    e.complete_last_cohort(terminal_no_new_demand=True)
    assert e.sim.total_native_arrivals==60
    assert e.sim.total_native_completions==60
    assert [r.gs for r in e.receipts]==list(range(30))
    assert all(r.censored==0 for r in e.receipts)
    assert len(e.sim.requests)==0
    assert e.sim.next_request_id==60


def test_no_loss_after_redeploy_and_real_fee_once():
    e=build_runner(duration=4.5)
    e.advance([arrival(3.9)])
    new=np.array([[1,0]],bool)
    row=e.advance([arrival(4.1)],layout=new)
    assert row.action=='REDEPLOY' and row.active==2
    p0=row.scored_from_previous[0]
    assert p0.censored==1 and p0.switching_cost==0
    after=e.advance([])
    assert after.action=='KEEP'
    p1=after.scored_from_previous[0]
    assert p1.switching_cost==pytest.approx(.07)
    assert e.sim.total_native_arrivals==2


def test_budget_exceeded_rejects_future_score():
    sim=FakeStreaming(duration=20,max_active=2)
    e=ExactMacroRunner(sim,period_seconds=4.,tail_seconds=1.,
                       delay_weight=10.,failure_penalty_seconds=2.)
    with pytest.raises(PhysicalBudgetExceeded):
        e.advance([arrival(.1),arrival(.2),arrival(.3)])
    assert e.terminated
    assert not e.receipts
    with pytest.raises(ValidationError):
        e.advance([])


def test_prunes_only_provably_stale_resource_events():
    sim=FakeStreaming()
    r=sim.resources[0]
    sim.push(1.,'resource',(r,0))
    sim.push(1.3,'resource',(r,1))
    sim.push(1.4,'callback',lambda:None)
    r.generation=1
    assert sim.prune_stale_heap()==1
    assert len(sim.heap)==2
    assert set(x[2] for x in sim.heap)=={'resource','callback'}


def test_terminal_tail_refuses_to_hide_missing_future_arrivals():
    e=build_runner()
    e.advance([arrival(.2)])
    with pytest.raises(ValidationError):e.complete_last_cohort()
    with pytest.raises(ValidationError):e.complete_last_cohort(
        tail_arrivals=[arrival(4.2)],terminal_no_new_demand=True)
    assert e.report()['pending_periods']==[0]


def test_cannot_enroll_trace_or_online_replay_in_pruning():
    with pytest.raises(ValidationError):FakeStreaming(collect=True)


def test_delay_buffer_overflow_fails_without_fake_percentile():
    sim=FakeStreaming(duration=.05)
    e=ExactMacroRunner(sim,period_seconds=4.,tail_seconds=1.,
         delay_weight=1.,failure_penalty_seconds=1.,max_delays_per_cohort=2)
    with pytest.raises(PhysicalBudgetExceeded):
        e.advance([arrival(.1),arrival(.2),arrival(.3)])
    assert e.terminated
    assert not e.receipts


def test_dynamic_type_preserves_base_object_type():
    cls=streaming_simulator_type(FakeNative)
    e=cls()
    assert isinstance(e,FakeNative) and isinstance(e,ExactStreamingMixin)


def test_empty_cohort_has_no_fabricated_mean():
    e=build_runner()
    e.advance([])
    res=e.advance([]).scored_from_previous[0]
    assert res.arrivals==0 and res.mean_penalized_e2e_seconds is None
    assert res.reward_raw==pytest.approx(-res.holding_cost)


def test_native_s_transition_stream_is_not_terminated_by_micro_boundaries():
    class TrainFake(FakeNative):
        def finish_stage(self,r):
            super().finish_stage(r)
            if self.collect:
                self.transitions.append((r.id,float(r.finish-r.arrival.time),False))

    class StreamTrain(ExactStreamingMixin,TrainFake):
        pass

    batches=[]
    sim=StreamTrain(duration=.4,collect=True,stream_training=True)
    e=ExactMacroRunner(sim,period_seconds=4.,tail_seconds=1.,
         delay_weight=1.,failure_penalty_seconds=1.,micro_seconds=.5,
         s_transition_sink=lambda transitions,gs:batches.extend((gs,t) for t in transitions))
    e.advance([arrival(.2),arrival(1.2),arrival(3.9)])
    e.advance([])
    assert e.sim.stream_stats().completed==3
    assert len(batches)==3
    assert [t[1][0] for t in batches]==[0,1,2]
    assert all(t[1][2] is False for t in batches)
    assert not sim.transitions
    assert not sim.requests


def test_incremental_arrival_provider_does_not_store_seven_day_requests():
    periods=25
    e=ExactMacroRunner(FakeStreaming(duration=.04),period_seconds=4.,
         tail_seconds=1.,delay_weight=1.,failure_penalty_seconds=1.,micro_seconds=.3)
    counter=[0]
    def source(a,b):
        counter[0]+=1
        t=a+.02
        return [arrival(t)] if t<b else []
    for _ in range(periods):
        e.advance(arrival_source=source)
        assert e.sim.stream_stats().retained_requests==0
    e.complete_last_cohort(terminal_no_new_demand=True)
    assert counter[0]>periods
    assert e.report()['complete_decision_epochs']==periods
    assert e.report()['scored_periods']==periods
