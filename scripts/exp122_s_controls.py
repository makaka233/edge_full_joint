"""EXP122 frozen-policy S diagnostics and one-action interventions, never training.

Main API: with SDecisionControl(ForkableMeasuredSimulator, L.s, fingerprint,
                              sink=records.append, force=ForceDecision(...)):
              timing.step(...)

Snapshot complete environment/simulator/context/prepared/RNG before replaying
branches. Install this context BEFORE timing.step builds its S scheduler. The
snapshot + matching request stream belongs to the caller; 24 observations alone
cannot restore physical state. All unforced decisions call the original greedy
S scheduler exactly once, preserving its RNG consumption and action accounting.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.exp122_s_audit import live_decision_record

P3_SOURCE_COMMIT = "f6ff0bd4fff97119f1a66a553ef2e2c899a8357b"
P3_SOURCE_BLOB = "8ed8f2da5174a7423e979eee98b5d668def137a9"
P3_SOURCE_SHA256 = "546e9fde76fd653a36b56357dad805a81d2d2bcf97ed56d764204daeb694a7d2"
P3_SOURCE_PATH = "comparison/deterministic_scheduling/method.py"


@dataclass(frozen=True)
class CurrentWork:
    # Pure P3 data model / formula copied from the pinned source above.
    cpu_capacity: tuple[float, ...]
    cpu_remaining: tuple[float, ...]
    cpu_committed_inflight: tuple[float, ...]
    link_capacity: tuple[float, ...]
    link_remaining: tuple[float, ...]
    routes: tuple[tuple[int, ...], ...]
    task_work: float
    input_mbit: float

    def validate(self):
        n = len(self.cpu_capacity)
        if not n or any(len(x) != n for x in
                        (self.cpu_remaining, self.cpu_committed_inflight, self.routes)):
            raise ValueError('Inconsistent node dimensions')
        if len(self.link_capacity) != len(self.link_remaining):
            raise ValueError('Inconsistent directed-link dimensions')
        positive = self.cpu_capacity + self.link_capacity
        nonnegative = (self.cpu_remaining + self.cpu_committed_inflight +
                       self.link_remaining + (self.task_work, self.input_mbit))
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError('Capacity must be finite and positive')
        if any(not math.isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError('Work must be finite and nonnegative')
        if any(not 0 <= k < len(self.link_capacity) for route in self.routes for k in route):
            raise ValueError('Invalid directed-link route')


def estimates(state: CurrentWork, mask):
    """P3 virtual clearance scores, not shared-CPU optimal action truth."""
    state.validate()
    if len(mask) != len(state.cpu_capacity) or not any(mask):
        raise ValueError('A nonempty matching legal deployment mask is required')
    result = []
    for node, legal in enumerate(mask):
        if not legal:
            continue
        transfer = sum((state.link_remaining[k] + state.input_mbit) /
                       state.link_capacity[k] for k in state.routes[node])
        available = (state.cpu_remaining[node] + state.cpu_committed_inflight[node]) / state.cpu_capacity[node]
        compute = state.task_work / state.cpu_capacity[node]
        score = max(transfer, available) + compute
        result.append((node, transfer, available, compute, score))
    return tuple(result)


def choose_node(state: CurrentWork, mask):
    return min(estimates(state, mask), key=lambda row: (row[-1], row[0]))[0]


def current_work(record):
    raw=record["raw_current_work"]
    return CurrentWork(**{k: (tuple(tuple(route) for route in v) if k=="routes" else tuple(v))
                          if isinstance(v,list) else v for k,v in raw.items()})


def read_current_work(sim,request):
    stage=sim.c.services[request.arrival.service][request.index]
    return CurrentWork(tuple(float(x.capacity) for x in sim.cpu),
        tuple(float(x.outstanding()) for x in sim.cpu),tuple(map(float,sim.inflight_cpu)),
        tuple(float(x.capacity) for x in sim.wired),tuple(float(x.outstanding()) for x in sim.wired),
        tuple(tuple(map(int,r)) for r in sim.w.routes[request.source]),
        float(sim.w.stages[stage,0]),float(sim.w.stages[stage,1]))


def cpu_stage_sets(sim,mask):
    """Inspect actual queued jobs, including callback ownership when stage_id=-1."""
    found={}
    for node in np.flatnonzero(mask):
        stages=set()
        for job_id,job in sim.cpu[node].jobs.items():
            stage=getattr(job,"stage_id",-1)
            if stage<0:
                owner=getattr(sim,"owners",{}).get(job_id)
                if owner and owner[0] is not None:
                    request=sim.requests[owner[0]]
                    stage=sim.c.services[request.arrival.service][owner[1]]
                else:
                    for cell in (getattr(job.callback,"__closure__",None) or ()):
                        request=cell.cell_contents
                        if hasattr(request,"arrival") and hasattr(request,"index"):
                            stage=sim.c.services[request.arrival.service][request.index]
                            break
            if stage>=0:stages.add(int(stage))
        if stages:found[int(node)]=sorted(stages)
    return found


def shared_cpu_stages(sim,mask):
    return {node:stages for node,stages in cpu_stage_sets(sim,mask).items() if len(stages)>=2}


class scheduling_control:
    """Efficient harness API, frozen learned/P3 mode plus first-stratum selection.

    state is the root harness's live e/sim/ctx dictionary. It is never stored on
    sim; removing sim.scheduler before serialization removes the controller's
    only object-graph reference. The caller snapshot includes all physical RNG.
    """
    PRIORITY=("highlink","highCPU","shared","mid","low")

    def __init__(self,agent,mode="learned",forced=None,*,state,simulator_class=None,fingerprint=None):
        if mode not in ("learned","p3"):raise ValueError(mode)
        if mode=="p3" and forced is not None:raise ValueError("Single S intervention requires learned continuation")
        if simulator_class is None:
            from scripts.exp088_run import ForkableMeasuredSimulator
            simulator_class=ForkableMeasuredSimulator
        if fingerprint is None:
            from scripts.exp106_physics import physical_fingerprint
            fingerprint=lambda sim:physical_fingerprint(state['e'],sim,state['ctx'])
        self.agent=agent;self.mode=mode;self.force=forced;self.state=state
        self.simulator_class=simulator_class;self.fingerprint=fingerprint
        self.forced_count=0;self.current=None;self.period=None;self.picked=[]
        self.selected=set(state.get('_selected_categories',[]));self.seen=0
        assert self.selected.issubset(self.PRIORITY)
        self.reset_period()

    def reset_period(self):
        self.dispatch=np.zeros((28,32),dtype=np.int64)
        self.cpu_stage_count_peak_at_dispatch=np.zeros(32,dtype=np.int64)

    def period_evidence(self):
        return dict(dispatch_stage_node=self.dispatch.tolist(),
            cpu_distinct_stage_peak_at_dispatch=self.cpu_stage_count_peak_at_dispatch.tolist(),
            cpu_sharing_peak_scope='Observed immediately before each S dispatch; not a continuous event-time maximum')

    def begin_sampling(self,period):
        assert self.period is None and self.mode=="learned" and self.force is None
        self.period=int(period);self.picked=[]

    def end_sampling(self):
        assert self.period is not None
        self.period=None
        return list(self.picked)

    def __enter__(self):
        original_ready=self.simulator_class.ready;original_scheduler=self.agent.scheduler;owner=self
        def ready(sim,request,previous=None):
            before=owner.current;owner.current=(sim,request)
            try:return original_ready(sim,request,previous)
            finally:owner.current=before
        def scheduler(rng,epsilon=0.):
            if epsilon!=0:raise ValueError("Only frozen epsilon=0 is allowed")
            choose=original_scheduler(rng,epsilon) if owner.mode=="learned" else None
            def select_impl(obs,mask):
                if owner.current is None:raise RuntimeError("Missing ready context")
                sim,request=owner.current;owner.seen+=1
                if owner.mode=="p3":
                    # P3 does not evaluate S online/target networks.
                    node=choose_node(read_current_work(sim,request),mask)
                    owner.agent.actions+=1
                    return node
                node=int(choose(obs,mask))
                stage=int(sim.c.services[request.arrival.service][request.index])
                forced=owner.force
                if forced is not None:
                    r=forced['record']
                    if request.id==r['request_id'] and stage==r['stage']:
                        assert owner.forced_count==0
                        record=live_decision_record(sim,request,owner.agent,obs,mask)
                        expected=r.get('fingerprint',r.get('physical_fingerprint'))
                        assert expected and str(owner.fingerprint(sim))==expected,"Physical decision state mismatch"
                        assert record['observation_sha256']==r['observation_sha256'],"Observation mismatch"
                        assert node==r['s_node'] and record['p3_node']==r['p3_node'],"Policy/action identity mismatch"
                        assert abs(float(sim.now)-r['time'])<1e-9,"Decision time mismatch"
                        action=int(forced['action']);assert 0<=action<len(mask) and mask[action]
                        owner.forced_count+=1;return action
                    return node
                if owner.period is None or len(owner.selected)==len(owner.PRIORITY):return node
                work=read_current_work(sim,request);p3=choose_node(work,mask)
                if node==p3:return node
                legal=np.flatnonzero(mask)
                cpu=max((work.cpu_remaining[i]+work.cpu_committed_inflight[i])/work.cpu_capacity[i] for i in legal)
                queued=max(sum(work.link_remaining[k]/work.link_capacity[k] for k in work.routes[i]) for i in legal)
                shared=shared_cpu_stages(sim,mask)
                flags=dict(highlink=queued>=.05,highCPU=cpu>=.1,shared=bool(shared),
                           mid=.01<=cpu<.1,low=cpu<.01)
                category=next((key for key in owner.PRIORITY if flags[key] and key not in owner.selected),None)
                if category is not None:
                    record=live_decision_record(sim,request,owner.agent,obs,mask)
                    assert record['s_node']==node and record['p3_node']==p3
                    fingerprint=str(owner.fingerprint(sim))
                    record.update(category=category,fingerprint=fingerprint,physical_fingerprint=fingerprint,
                        period=owner.period,decision_index=owner.seen,max_legal_cpu_available_seconds=cpu,
                        max_legal_queued_route_seconds=queued,shared_cpu_stage_ids=shared,
                        selection_flags=flags,p3_source_sha256=P3_SOURCE_SHA256)
                    owner.picked.append(record);owner.selected.add(category)
                return node
            def select(obs,mask):
                node=select_impl(obs,mask)
                sim,request=owner.current
                stage=int(sim.c.services[request.arrival.service][request.index])
                owner.dispatch[stage,node]+=1
                stages=cpu_stage_sets(sim,np.ones(len(mask),bool))
                for candidate,ids in stages.items():
                    owner.cpu_stage_count_peak_at_dispatch[candidate]=max(owner.cpu_stage_count_peak_at_dispatch[candidate],len(ids))
                return node
            return select
        self.ready_patch=patch.object(self.simulator_class,'ready',ready)
        self.scheduler_patch=patch.object(self.agent,'scheduler',scheduler)
        self.ready_patch.start();self.scheduler_patch.start();return self

    def __exit__(self,kind,value,traceback):
        self.scheduler_patch.stop();self.ready_patch.stop()
        if kind is None and self.force is not None:
            assert self.forced_count==1,"Selected request-stage was never intervened"
        return False


@dataclass(frozen=True)
class ForceDecision:
    request_id: int
    global_stage: int
    action: int
    physical_fingerprint: str
    observation_sha256: str | None = None
    expected_s_action: int | None = None
    time: float | None = None


class SDecisionControl:
    """Context hook for existing EXP088/ForkableMeasuredSimulator.ready.

    fingerprint(live_sim) must include the complete physical decision state.
    sink(record) receives serializable records; record_if(record) may filter
    observational logs only. A forced target is always recorded and checked.
    require_forced=True fails if the specified request never reaches that stage.
    No model states, queue rules, score formulas or resource limits are changed.
    """
    def __init__(self, simulator_class, agent, fingerprint, *, sink=None, record_if=None,
                 force: ForceDecision | None=None, require_forced=True):
        if not callable(fingerprint):
            raise ValueError("A complete physical fingerprint callback is required")
        if force is not None and not force.physical_fingerprint:
            raise ValueError("Forced action needs a preregistered matching state fingerprint")
        self.simulator_class=simulator_class;self.agent=agent;self.fingerprint=fingerprint
        self.sink=sink;self.record_if=record_if;self.force=force;self.require_forced=require_forced
        self.current=None;self.seen=self.forced=0;self.records=[]

    def __enter__(self):
        original_ready=self.simulator_class.ready
        original_scheduler=self.agent.scheduler
        owner=self

        def ready(sim,request,previous=None):
            previous_current=owner.current;owner.current=(sim,request)
            try:
                return original_ready(sim,request,previous)
            finally:
                owner.current=previous_current

        def scheduler(rng,epsilon=0.):
            if epsilon!=0:
                raise ValueError("EXP122 diagnostic hook requires frozen epsilon=0 inference")
            choose=original_scheduler(rng,epsilon)

            def select(obs,mask):
                if owner.current is None:
                    raise RuntimeError("Scheduler used outside the hooked ready call")
                sim,request=owner.current
                node=int(choose(obs,mask));owner.seen+=1
                record=live_decision_record(sim,request,owner.agent,obs,mask)
                raw=current_work(record)
                assert record["p3_node"]==choose_node(raw,mask)
                assert node==record["s_node"],"Original greedy scheduler and logged Q disagree"
                target=(owner.force is not None and record["request_id"]==owner.force.request_id
                        and record["stage"]==owner.force.global_stage)
                record.update(decision_index=owner.seen,chosen_action=node,forced=False,
                              p3_source_sha256=P3_SOURCE_SHA256)
                keep=target or owner.record_if is None or bool(owner.record_if(record))
                if keep:
                    record["physical_fingerprint"]=str(owner.fingerprint(sim))
                if target:
                    f=owner.force
                    assert owner.forced==0,"A target request-stage was reached twice"
                    assert record["physical_fingerprint"]==f.physical_fingerprint,"Counterfactual physical state mismatch"
                    if f.observation_sha256 is not None:
                        assert record["observation_sha256"]==f.observation_sha256,"Counterfactual observation mismatch"
                    if f.expected_s_action is not None:
                        assert node==f.expected_s_action,"Original S policy choice mismatch"
                    if f.time is not None:
                        assert abs(record["time"]-f.time)<1e-9,"Counterfactual time mismatch"
                    assert 0<=f.action<len(mask) and bool(mask[f.action]),"Forced S action is illegal"
                    node=f.action;owner.forced+=1
                    record.update(chosen_action=node,forced=True)
                if keep:
                    if owner.sink is None:owner.records.append(record)
                    else:owner.sink(record)
                return node
            return select

        self.ready_patch=patch.object(self.simulator_class,"ready",ready)
        self.scheduler_patch=patch.object(self.agent,"scheduler",scheduler)
        self.ready_patch.start();self.scheduler_patch.start()
        return self

    def __exit__(self,kind,value,traceback):
        self.scheduler_patch.stop();self.ready_patch.stop()
        if kind is None and self.force is not None and self.require_forced:
            assert self.forced==1,"Target action was not reached; do not report this branch as intervened"
        return False


def selftest():
    """No Simulator, environment, arrival generation, training or physical GS."""
    import types
    import sys
    root=Path(__file__).resolve().parents[1]
    source=subprocess.check_output(["git","show",f"{P3_SOURCE_COMMIT}:{P3_SOURCE_PATH}"],cwd=root)
    assert hashlib.sha256(source).hexdigest()==P3_SOURCE_SHA256
    # Execute only the pinned pure formula module to compare the copied formula.
    module=types.ModuleType("exp122_pinned_p3_test");sys.modules[module.__name__]=module
    exec(compile(source,P3_SOURCE_PATH,"exec"),module.__dict__)
    rng=np.random.default_rng(122002)
    for _ in range(100):
        raw=dict(cpu_capacity=tuple(rng.uniform(1,20,32)),cpu_remaining=tuple(rng.uniform(0,8,32)),
            cpu_committed_inflight=tuple(rng.uniform(0,4,32)),link_capacity=tuple(rng.uniform(1,100,104)),
            link_remaining=tuple(rng.uniform(0,10,104)),
            routes=tuple(tuple(map(int,rng.choice(104,5,replace=False))) for _ in range(32)),
            task_work=float(rng.uniform(.1,4)),input_mbit=float(rng.uniform(.1,4)))
        mask=rng.random(32)>.4;mask[0]=True
        assert estimates(CurrentWork(**raw),mask)==module.estimates(module.CurrentWork(**raw),mask)
        assert choose_node(CurrentWork(**raw),mask)==module.choose_node(module.CurrentWork(**raw),mask)
    del sys.modules[module.__name__]

    class Resource:
        capacity=10.
        jobs={}
        def outstanding(self):return 0.

    class Agent:
        c=SimpleNamespace(latency_ref_seconds=1.)
        calls=0
        actions=0
        def team_q(self,x,target=False):
            q=torch.zeros((len(x),32));q[:,0]=1.;return q
        def scheduler(self,rng,epsilon=0.):
            def choose(obs,mask):
                self.calls+=1;rng.random();return 0
            return choose

    obs=np.zeros((32,24),np.float32);obs[:,0]=.5;obs[:,7]=1;obs[:,8]=.5
    obs[:,5]=.1;obs[0,5]=0
    request=SimpleNamespace(id=7,index=0,source=0,arrival=SimpleNamespace(user=99,service=0))

    class Sim:
        now=1.;cpu=[Resource() for _ in range(32)];wired=[Resource()]
        c=SimpleNamespace(services=[[0]]);inflight_cpu=np.zeros(32)
        w=SimpleNamespace(stages=np.array([[1.,1.]]),routes=[[[] if i==0 else [0] for i in range(32)]])
        def ready(self,r,previous=None):
            self.last=self.scheduler(obs,np.ones(32,bool));self.reserved=True;return self.last

    agent=Agent();original=Sim.ready
    fingerprint=lambda sim:"same-before-reservation" if not getattr(sim,"reserved",False) else "changed"
    with SDecisionControl(Sim,agent,fingerprint) as control:
        sim=Sim();sim.scheduler=agent.scheduler(np.random.default_rng(1));assert sim.ready(request)==0
    assert len(control.records)==1 and control.records[0]["p3_node"]==0
    record=control.records[0]
    force=ForceDecision(7,0,1,record["physical_fingerprint"],record["observation_sha256"],0,1.)
    with SDecisionControl(Sim,agent,fingerprint,force=force) as forced:
        sim=Sim();sim.scheduler=agent.scheduler(np.random.default_rng(1));assert sim.ready(request)==1
    assert forced.forced==1 and Sim.ready is original and agent.calls==2
    rejected=False
    try:
        with SDecisionControl(Sim,agent,fingerprint,force=ForceDecision(7,0,1,"wrong")):
            sim=Sim();sim.scheduler=agent.scheduler(np.random.default_rng(1));sim.ready(request)
    except AssertionError:rejected=True
    assert rejected and Sim.ready is original
    class DisagreeAgent(Agent):
        def team_q(self,x,target=False):
            q=torch.zeros((len(x),32));q[:,1]=1.;return q
        def scheduler(self,rng,epsilon=0.):
            def choose(obs,mask):
                self.calls+=1;rng.random();return 1
            return choose
    different=DisagreeAgent()
    with scheduling_control(different,state={},simulator_class=Sim,fingerprint=fingerprint) as sample:
        sample.begin_sampling(2);sim=Sim();sim.scheduler=different.scheduler(np.random.default_rng(1))
        assert sim.ready(request)==1
        picked=sample.end_sampling();assert len(picked)==1 and picked[0]['category']=='low'
        sample.begin_sampling(3);sim=Sim();sim.scheduler=different.scheduler(np.random.default_rng(1));sim.ready(request)
        assert sample.end_sampling()==[],"A stratum was selected twice"
    with scheduling_control(different,state={},simulator_class=Sim,fingerprint=fingerprint,
                            forced=dict(record=picked[0],action=0)) as counter:
        sim=Sim();sim.scheduler=different.scheduler(np.random.default_rng(1));assert sim.ready(request)==0
    assert counter.forced_count==1
    def forbidden_forward(*args,**kwargs):raise AssertionError('P3 evaluated learned Q')
    different.team_q=forbidden_forward
    with scheduling_control(different,mode='p3',state={},simulator_class=Sim,fingerprint=fingerprint):
        sim=Sim();sim.scheduler=different.scheduler(np.random.default_rng(1));assert sim.ready(request)==0
    assert Sim.ready is original
    return dict(physical_gs=0,gradients=0,pinned_p3_exact_formula_cases=100,
                raw_proxy_hook_error=record["p3_proxy_max_abs_error"],
                original_action_preserved=True,forced_action_once=True,
                mismatched_fingerprint_rejected=True,original_methods_restored=True,
                harness_low_stratum_first_disagreement=True,stratum_not_selected_twice=True,
                harness_forced_once=True,p3_without_S_forward=True,
                source_sha256=P3_SOURCE_SHA256)


if __name__=="__main__":
    result=selftest()
    out=Path("runs/results/EXP122/s_audit/s_controls_zero_gs.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))
