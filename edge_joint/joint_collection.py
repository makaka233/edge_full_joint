"""Scoped fixed-weight joint collection; no change to legacy rollout defaults."""
from dataclasses import replace
import time
import numpy as np
import torch
from .adaptive_training import episode,RolloutControl,decode_placement,matrix_hex

@torch.no_grad()
def proposal(e,sim,ctx,p,c,model,*,training,noise_seed,features,compact48,slog,saved_features=None):
    cfg,d,_,_=model;e.w.t=(p-1)*24
    if sim is not None:e.old=sim.deployment.copy();sim.refresh_pressure()
    tick=time.perf_counter();f=d.features(e) if saved_features is None else saved_features;mean=d.mean_from_features(f)
    assert mean.shape==(92,)
    noise=torch.as_tensor(np.random.default_rng(noise_seed).normal(size=92),dtype=mean.dtype)
    z=mean.detach()+.5*noise if training else mean.detach()
    candidate=decode_placement(cfg,e,z.numpy(),c['decoder']).matrix
    assert candidate.shape==(28,32) and candidate.any(1).all() and np.all(candidate.T@e.spec<=e.capacity+1e-8)
    demand=e.w.node_demand();audit=None;x=None
    if sim is not None:
        raw,audit=features(e,sim,demand,candidate,ctx,p)
        prior=[r for r in sim.requests if (p-2)*24<=r.arrival.time<(p-1)*24]
        complete=[r for r in prior if r.finish is not None and r.finish<=sim.now]
        stats=[len(prior),len(prior)-len(complete),sum(r.finish-r.arrival.time for r in complete)]
        phase=e.w.macro_time/86400*2*np.pi
        x=np.r_[compact48(raw),np.sin(phase),np.cos(phase),slog(stats)].astype(np.float32).tolist()
        assert len(x)==53 and np.isfinite(x).all()
        audit.update(previous_cohort_total=stats[0],previous_cohort_unfinished=stats[1],previous_cohort_completed_delay_sum=stats[2],
            deployment_age_seconds=(p-ctx['changed'])*7200,command_age_seconds=(p-ctx['executed'])*7200)
    return dict(candidate=candidate,x=x,audit=audit,demand=demand,decode_seconds=time.perf_counter()-tick,
        f=f.clone(),z=z.clone(),mean=mean.clone(),log_prob=float(torch.distributions.Normal(mean,.5).log_prob(z).sum()))

@torch.no_grad()
def advance(e,sim,ctx,p,c,model,prepared,action,*,training,sink,factory,settle,scheduler_epsilon=None,macro_context=None):
    cfg,d,s,g=model;old=sim.deployment.copy() if sim is not None else np.zeros((28,32),bool)
    first=0 if sim is None else len(sim.requests);holder=[];target=prepared['candidate'] if sim is None or action else None
    def boundary(env,physical,period,phase):
        if phase=='end':holder.append(physical)
    rows=episode(replace(cfg,periods=p,freeze_ds=True),e,d,s,g,c['scene'],c['split'],c['index']+1,
        recorded_matrices=[None]*(p-1)+[target],continuation=(p-1,sim) if sim is not None else None,
        control=RolloutControl(environment_seed=c['population'],sample_d=False,epsilon=(.05 if training else 0.) if scheduler_epsilon is None else scheduler_epsilon,
                              observe_period=1,fixed_decoder_key=c['decoder']),
        boundary=boundary,profile=True,simulator_factory=factory,finalize=p==168,external_collection=sink if training else None,
        external_macro_context=macro_context)[0]
    assert len(rows)==1
    row=rows[0];physical=holder[0];cohort=physical.requests[first:]
    if p==168:settle(e,row,cohort)
    row.update(candidate_matrix=matrix_hex(prepared['candidate']),candidate_decode_seconds=prepared['decode_seconds'],
               timing_observation=prepared['x'],timing_audit=prepared['audit'])
    changed=not np.array_equal(old,physical.deployment)
    if p==1 or changed:ctx['anchor']=prepared['demand'].copy();ctx['changed']=p
    if p==1 or action:ctx['executed']=p
    ctx['previous']=prepared['demand'].copy()
    assert changed or row['switch_cost']==0
    return physical,row,cohort
