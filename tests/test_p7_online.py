"""P7 contract tests: bounded stage sampling and actual native S updates.

No sample represents a synthetic completed 8-GS episode. Test fixtures isolate
the replay/update path; the separate full 28-stage physical smoke is still
required before full training is authorized.
"""
from types import SimpleNamespace
import numpy as np
import pytest

from edge_d._engine.edge_rl.physics import STransition
from edge_joint.physical_rebuild.p7_stages import StageTransitionReservoir
from edge_joint.physical_rebuild.p7_s_learning import OnlineSUpdate


def stage(i, *, version=0, period=0, terminal=False, reward=-.25):
    obs = np.full((3,24),float(i % 11),dtype=np.float32)
    mask = np.array([True,True,False])
    return STransition(obs,mask,1,float(reward),np.zeros_like(obs),mask.copy(),
                       bool(terminal),False,version,period,i,0,0)


def test_reservoir_caps_memory_without_reward_dependent_selection():
    a=StageTransitionReservoir(capacity=16,seed=123)
    b=StageTransitionReservoir(capacity=16,seed=123)
    for i in range(1000):
        x=stage(i,version=i//100,period=i//10,terminal=i%5==0)
        a.offer(x,timed_out=i%5==0)
        b.offer(x,timed_out=i%5==0)
    xs,receipt=a.drain()
    ys,other=b.drain()
    assert receipt.observed==1000 and receipt.selected==16
    assert receipt.terminal==200 and receipt.timed_out==200
    assert len(xs)==16
    assert [x.request_id for x in xs]==[y.request_id for y in ys]
    assert receipt.last_digest==other.last_digest
    assert all(not x.truncated for x in xs)
    next_x,empty=a.drain()
    assert next_x==[] and empty.observed==0


def test_stage_transition_rejects_invalid_action_and_synthetic_truncation():
    r=StageTransitionReservoir(2,0)
    x=stage(1)
    x.truncated=True
    with pytest.raises(ValueError,match="truncate"):
        r.offer(x)
    x.truncated=False
    x.action=2
    with pytest.raises(ValueError,match="illegal"):
        r.offer(x)
    x.action=1
    x.reward=float("nan")
    with pytest.raises(ValueError,match="Nonfinite"):
        r.offer(x)


class FakeS:
    version=0
    def __init__(self):
        self.updates=0
        self.team_q=lambda *args: None
    def update(self,batch):
        assert len(batch)==4
        assert all(t.collection_step>=0 for t in batch)
        self.updates+=1
        return dict(s_loss=.125,update=self.updates)


class FakeSim:
    def __init__(self):
        self.now=7200.
        self.items=[stage(i,version=0,period=0) for i in range(40)]
        self.open_stages=3
    def assert_stage_openings(self):
        return self.open_stages
    def drain_stage_samples(self):
        xs=self.items
        self.items=[]
        return xs,dict(observed=len(xs),selected=len(xs),terminal=0,
                       timed_out=0,pending_decisions=self.open_stages,
                       hash="physical-event-digest")


def test_online_s_learning_consumes_completed_events_only_and_versions_agent():
    agent=FakeS()
    updater=OnlineSUpdate(agent,seed=13,capacity=48,samples_per_update=4,
                          min_experience=8,updates_per_macro=2)
    sim=FakeSim()
    got=updater.advance(sim,0)
    assert got["S_optimizer_steps"]==2 and updater.trained==2
    assert agent.version==1 and got["pending_stages"]==3
    assert len(updater.replay)==40
    assert got["real_stage_events"]==40
    with pytest.raises(RuntimeError,match="uninterrupted"):
        updater.advance(sim,0)
    sim.now=14400.
    empty=updater.advance(sim,1)
    assert empty["real_stage_events"]==0
    assert empty["S_optimizer_steps"]==2
    assert agent.version==2


def test_online_s_replay_restores_without_changing_optimizer_schedule():
    agent=FakeS()
    updater=OnlineSUpdate(agent,seed=9,capacity=48,samples_per_update=4,
                          min_experience=8,updates_per_macro=1)
    sim=FakeSim()
    updater.advance(sim,0)
    saved=updater.state()
    another=OnlineSUpdate(FakeS(),seed=9,capacity=48,samples_per_update=4,
                          min_experience=8,updates_per_macro=1)
    another.restore(saved)
    assert another.trained==1 and another.last_macro==0
    assert len(another.replay)==40
    altered=OnlineSUpdate(FakeS(),seed=9,capacity=48,samples_per_update=4,
                          min_experience=8,updates_per_macro=2)
    with pytest.raises(ValueError,match="schedule"):
        altered.restore(saved)
