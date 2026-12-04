"""Decision-time timing observations and original event-window advancement."""
from dataclasses import replace
from time import perf_counter
import numpy as np
import torch
from comparison.monolithic_service.environment import MeasuredMultistageSimulator
from edge_joint.adaptive_physics import footprint,switch_cost
from edge_joint.adaptive_training import episode,RolloutControl,decode_placement,matrix_hex,request_metrics
from edge_joint.placement_state import capture_resources
from edge_joint.runtime import verify_work
GAMMA=.99

class ForkableMeasuredSimulator(MeasuredMultistageSimulator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.owners={}
    def snapshot(self):
        queue = []
        for i, resource in enumerate(self.resources):
            for key, job in resource.jobs.items():
                owner = self.owners.get(key, (None, None))
                remaining = max(0., job.remaining-job.rate*(self.now-resource.last))
                queue.append((i, key, *owner, remaining, job.rate))
        active = [(r.id, r.arrival.service, r.arrival.time, r.arrival.access, r.index,
                   r.source, r.destination, r.ready, r.pending is not None)
                  for r in self.requests if r.finish is None]
        return dict(queue=queue, active=active, job_counter=self.job_counter,
                    heap=[(t, order, kind) for t, order, kind, _ in self.heap])

def slog(x):
    x=np.asarray(x,dtype=float)
    return np.sign(x)*np.log1p(np.abs(x))


def features(e,sim,demand,new,ctx,p):
    """Only decision-time information. No hotspot lifetime, future request, or branch label."""
    oldmat=sim.deployment;cpu=e.w.nodes[:,0]
    work=demand.sum(0)[e.w.stage_service]*e.w.stages[:,0]
    live=capture_resources(e,sim)
    joint=np.zeros((4,10));np.add.at(joint,e.w.regions,demand)
    prev=ctx['previous'];jointprev=np.zeros((4,10));np.add.at(jointprev,e.w.regions,prev)
    route=e.w.path_seconds_per_mbit
    def layout(m):
        pressure=work/(m@cpu)
        share=(work/np.maximum(m.sum(1),1))@m/cpu
        paths=np.array([np.dot(demand[:,e.w.stage_service[k]],route[:,m[k]].min(1)) /
                         max(demand[:,e.w.stage_service[k]].sum(),1e-12)*e.w.stages[k,1] for k in range(e.K)])
        return pressure,share,paths,(m.T@e.spec)/e.capacity
    po,no,ro,uo=layout(oldmat);pn,nn_,rn,un=layout(new)
    added=footprint(e,new&~oldmat);removed=footprint(e,oldmat&~new)
    switch=switch_cost(e,oldmat,new);ho=e.cost['holding_weight']*footprint(e,oldmat);hn=e.cost['holding_weight']*footprint(e,new)
    scalar=np.array([demand.sum(),np.abs(demand-prev).sum(),np.abs(demand-ctx['anchor']).sum(),
                     p-ctx['changed'],p-ctx['executed'],np.count_nonzero(new!=oldmat),added,removed,switch,ho,hn,
                     sim.active_requests])
    stages=np.stack([oldmat.sum(1),new.sum(1),oldmat@cpu,new@cpu,po,pn,ro,rn,
                     live.cpu_work.sum(1),live.inflight_work.sum(1)],1)
    nodes=np.column_stack([cpu,no,nn_,live.cpu_work.sum(0)/cpu,live.inflight_work.sum(0)/cpu,uo,un])
    links=live.wired_work/np.asarray([link[2] for link in e.w.directed])
    x=np.concatenate([slog(scalar),slog(joint).ravel(),slog(joint-jointprev).ravel(),slog(stages).ravel(),slog(nodes).ravel(),slog(links)])
    if not np.isfinite(x).all():raise ValueError('Nonfinite predecision observation')
    audit=dict(age=2*(p-ctx['changed']),execution_age=2*(p-ctx['executed']),
        old_replicas=int(oldmat.sum()),candidate_replicas=int(new.sum()),changed_bits=int(np.count_nonzero(new!=oldmat)),
        switch=switch,holding_old=ho,holding_new=hn,added=added,removed=removed,
        pressure_old=po.tolist(),pressure_new=pn.tolist(),cpu_work=live.cpu_work.sum(0).tolist(),
        drift=float(np.abs(demand-prev).sum()/max(prev.sum(),1e-12)),node_demand=demand.tolist())
    return x.astype(np.float32).tolist(),audit
def compact48(x):
    x=np.asarray(x);raw=np.sign(x)*np.expm1(abs(x))
    stages=raw[92:372].reshape(28,10);nodes=raw[372:660].reshape(32,9);links=raw[660:]
    q4=lambda a:np.quantile(a,[.5,.9,.99,1])
    q3=lambda a:np.array([np.mean(a),np.quantile(a,.9),np.max(a)])
    z=np.r_[raw[:12],q4(stages[:,4]),q4(stages[:,5]),q4(stages[:,5]-stages[:,4]),
            q3(nodes[:,1]),q3(nodes[:,2]),q3(nodes[:,2]-nodes[:,1]),q3(nodes[:,3]),q3(links),
            q3(stages[:,7]-stages[:,6]),q3(stages[:,8]),stages[:,:2].sum(0),stages[:,9].max()]
    assert len(z)==48 and np.isfinite(z).all()
    return slog(z).astype(np.float32)

def context():
    return dict(previous=None,anchor=None,changed=1,executed=1)


@torch.no_grad()
def observation(e,sim,ctx,p,c,model):
    cfg,d,_,_=model;e.w.t=(p-1)*24
    if sim is not None:
        e.old=sim.deployment.copy();sim.refresh_pressure()
    tick=perf_counter();candidate=decode_placement(cfg,e,d(e).numpy(),c['decoder']).matrix
    seconds=perf_counter()-tick;dem=e.w.node_demand()
    if candidate.shape!=(28,32) or not candidate.any(1).all() or np.any(candidate.T@e.spec>e.capacity+1e-8):
        raise AssertionError('Unique candidate violates coverage/RAM/SSD')
    if sim is None:return dict(candidate=candidate,x=None,audit=None,demand=dem,decode_seconds=seconds)
    raw,audit=features(e,sim,dem,candidate,ctx,p)
    prior=[r for r in sim.requests if (p-2)*24<=r.arrival.time<(p-1)*24]
    complete=[r for r in prior if r.finish is not None and r.finish<=sim.now]
    stats=[len(prior),len(prior)-len(complete),sum(r.finish-r.arrival.time for r in complete)]
    phase=e.w.macro_time/86400*2*np.pi
    x=np.r_[compact48(raw),np.sin(phase),np.cos(phase),slog(stats)].astype(np.float32)
    if x.shape!=(53,) or not np.isfinite(x).all():raise ValueError('Invalid timing observation')
    if getattr(d,'plan_feature_dim',0):
        x=np.r_[x,e.w.user_plan.summary(e.w.plan_period)].astype(np.float32)
    audit.update(previous_cohort_total=stats[0],previous_cohort_unfinished=stats[1],
        previous_cohort_completed_delay_sum=stats[2],previous_cohort_absent=not prior,
        deployment_age_seconds=(p-ctx['changed'])*7200,command_age_seconds=(p-ctx['executed'])*7200)
    return dict(candidate=candidate,x=x.tolist(),audit=audit,demand=dem,decode_seconds=seconds)


def settle(e,row,requests):
    row.update(request_metrics(requests,row['end']+e.tail,e.failure_penalty))
    delay=e.cost['delay_weight']*(row['e2e_penalized'] or 0.)
    raw=-(delay+row['holding_cost']+row['switch_cost'])
    row.update(delay_cost=delay,reward_raw=raw,reward_net=raw,score_deadline=row['end']+e.tail)


@torch.no_grad()
def step(e,sim,ctx,p,c,model,prepared,action,finalize=False):
    """One ordinary window through the original event engine; no drain by default."""
    cfg,d,s,g=model;old=sim.deployment.copy() if sim is not None else np.zeros((28,32),bool)
    prior=[] if sim is None else [r for r in sim.requests if (p-2)*24<=r.arrival.time<(p-1)*24]
    first=0 if sim is None else len(sim.requests);holder=[]
    target=prepared['candidate'] if sim is None or action else None
    matrices=[None]*(p-1)+[target]
    def boundary(env,physical,period,phase):
        if phase=='end':holder.append(physical)
    rr=episode(replace(cfg,periods=p),e,d,s,g,c['scene'],c['split'],c['index']+1,
        recorded_matrices=matrices,continuation=(p-1,sim) if sim is not None else None,
        control=RolloutControl(environment_seed=c['population'],sample_d=False,epsilon=0,observe_period=1,
                              fixed_decoder_key=c['decoder']),
        boundary=boundary,profile=True,simulator_factory=ForkableMeasuredSimulator,finalize=finalize)[0]
    if len(rr)!=1:raise AssertionError('Single-step segment emitted more than one slot')
    row=rr[0];physical=holder[0];current=physical.requests[first:]
    # The prior deadline occurred eight seconds into THIS action, before its next state.
    pm=request_metrics(prior,(p-1)*24+e.tail,e.failure_penalty)
    prior_delay=e.cost['delay_weight']*(pm['e2e_penalized'] or 0.) if prior else 0.
    reward=-row['holding_cost']-row['switch_cost']-prior_delay/GAMMA
    if finalize:
        settle(e,row,current);reward-=row['delay_cost']
    row.update(r_train=reward,prior_delay_cost=prior_delay,terminated=bool(finalize),
        candidate_matrix=matrix_hex(prepared['candidate']),candidate_decode_seconds=prepared['decode_seconds'],
        timing_observation=prepared['x'],timing_audit=prepared['audit'])
    changed=not np.array_equal(old,physical.deployment)
    if p==1 or changed:ctx['anchor']=prepared['demand'].copy();ctx['changed']=p
    if p==1 or action:ctx['executed']=p
    ctx['previous']=prepared['demand'].copy()
    if not changed and row['switch_cost']!=0:raise AssertionError('Unchanged matrix incurred switching cost')
    verify_work(rr)
    return physical,row,current
