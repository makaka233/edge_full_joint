"""Preregistered frozen-physics EXP124 diagnostics, never runtime policy search.

No physical work runs on import. All attempted ordinary GS use the shared hard
budget. T forks have four scored GS plus one ordinary settlement GS. S forks
have one scored GS plus one ordinary settlement GS and one action intervention.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import time
import traceback

import cloudpickle
import numpy as np
import torch

from scripts import exp124_train as r


def save_diagnostic_snapshot(s,L,job,source_checkpoint):
    """Called before prepare() at predetermined evaluation periods only."""
    assert L.arm=='C' and s['period'] in (9,85,129)
    sim=s['sim'];assert sim is not None
    path=r.ROOT/'diagnostic_snapshots'/f"{job}.p{s['period']}.pt"
    if path.exists():raise FileExistsError('Diagnostic snapshot must not overwrite evidence: '+str(path))
    scheduler=sim.scheduler;system_agent=getattr(sim,'_system_agent',None)
    rng=r.random_state()
    try:
        sim.scheduler=None;sim._system_agent=None
        physical=cloudpickle.dumps(dict(state=s,rng=rng,
            fingerprint=r.fingerprints.physical_fingerprint(s['e'],sim,{})),protocol=5)
    finally:sim.scheduler=scheduler;sim._system_agent=system_agent
    source=Path(source_checkpoint)
    r.io.publish(path,dict(physical=physical,learning=L.state(),source_job=job,
        source_checkpoint=source.as_posix(),checkpoint_sha256=r.sha(source),period=s['period'],
        protocol_sha256=r.sha(r.ROOT/'protocol.json'),execution_seal_sha256=r.sha(r.ROOT/'execution_seal.json')))
    r.write(path.with_suffix('.json'),dict(source_job=job,period=s['period'],snapshot_sha256=r.sha(path),
        checkpoint_sha256=r.sha(source),no_new_physical_GS=True,created_before_candidate=True))
    assert r.m.digest(rng)==r.m.digest(r.random_state()),'Snapshot advanced global random state'
    return path


def load_snapshot(relative):
    path=r.ROOT/relative;z=torch.load(path,map_location='cpu',weights_only=False)
    assert z['protocol_sha256']==r.sha(r.ROOT/'protocol.json')
    assert z['execution_seal_sha256']==r.verify_execution()
    assert z['checkpoint_sha256']==r.sha(z['source_checkpoint'])
    p=cloudpickle.loads(z['physical']);L=r.Learners(z['learning']['seed'],z['learning']['arm']);L.restore(z['learning'])
    r.restore_random(p['rng']);s=p['state']
    assert s['sim'].scheduler is None and s['sim']._system_agent is None
    assert r.fingerprints.physical_fingerprint(s['e'],s['sim'],{})==p['fingerprint']
    return s,L,z,p['fingerprint']


def _guard_job(job,cfg):
    dest=r.ROOT/'jobs'/job/'summary.json'
    if dest.exists():return r.read(dest)
    budget=r.read(r.ROOT/'physical_budget.json') if (r.ROOT/'physical_budget.json').exists() else {}
    assert not budget.get('jobs',{}).get(job,0),'Uncommitted diagnostic cannot silently restart'
    assert cfg['steps'] in (2,5)
    return None


def _selected_result(s,low,high):
    view=dict(s);view['rows']=[row for row in s['rows'] if low<=row['period']<=high]
    result=r.result(view)
    assert result['scored_periods']==list(range(low,high+1))
    return result


def _pressure(sim):
    return dict(cpu_work=[x.outstanding() for x in sim.cpu],
        wired_work=[x.outstanding() for x in sim.wired],active_requests=int(sim.active_requests))


def _frozen_assert(L,hashes,counts):
    # A read-only policy does make actual decisions; restore only its action count
    # for comparison with the starting training counters, not the physical ledger.
    actions=L.s.actions-counts['S_actions'];L.s.actions=counts['S_actions']
    assert L.hashes()==hashes and L.counts()==counts,'Diagnostic changed learning parameters/counters'
    return actions


def _hold_preparation(s,L,original):
    """A prescribed diagnostic HOLD, not another D policy sample."""
    e,sim,p=s['e'],s['sim'],s['period'];e.w.t=(p-1)*24
    e.old=sim.deployment.copy();sim.refresh_pressure()
    state=r.extract_state(e,sim,p,168)
    out=dict(original)
    out.update(state=state,action=0,probability=1.,epsilon=0.,explore=False,
        period=p,world=s['case']['id'],demand=e.w.node_demand().copy(),
        q=np.asarray(L.value.q_values(state,original['candidate'])).tolist(),
        baseline=float(L.value.value(state)),solve_seconds=0.)
    return out


def timing_job(job,cfg,protocol):
    old=_guard_job(job,cfg)
    if old is not None:return old
    assert cfg['steps']==5
    s,L,source,physical_id=load_snapshot(cfg['snapshot']);start=s['period']
    hashes=L.hashes();counts=L.counts();pressure=_pressure(s['sim']);tick=time.perf_counter()
    prepared=r.prepare(s,L,False);candidate=prepared['candidate'].copy();q=prepared['q']
    first_action=int(cfg.get('action',cfg.get('forced_action',-1)));assert first_action in (0,1)
    decisions=[];original=dict(prepared)
    for offset in range(5):
        if offset:prepared=_hold_preparation(s,L,original)
        prepared['candidate']=candidate.copy();prepared['action']=first_action if offset==0 else 0
        prepared['probability']=1.;prepared['epsilon']=0.;prepared['explore']=False
        decisions.append(dict(period=s['period'],action=prepared['action'],forced=True))
        r.physical_step(s,L,prepared,job,False)
    z=_selected_result(s,start,start+3)
    prior=_selected_result(s,start-1,start-1)
    actions=_frozen_assert(L,hashes,counts)
    finite=sum(r.GAMMA**i*x['reward_raw'] for i,x in enumerate(z['rows']))
    preceding_delay=prior['rows'][0]['delay_cost']
    released=sum(r.GAMMA**i*x['rho'] for i,x in enumerate(s['rows'][-5:]))
    settlement_cost=s['rows'][-1]['holding_cost']+s['rows'][-1]['switch_cost']
    corrected=finite-preceding_delay/r.GAMMA
    assert np.isclose(released+r.GAMMA**4*settlement_cost,corrected,rtol=1e-7,atol=1e-7), 'Finite fork delayed-reward accounting mismatch'
    z.update(job=job,kind='T',start_period=start,snapshot=cfg['snapshot'],snapshot_sha256=r.sha(r.ROOT/cfg['snapshot']),
        starting_physical_fingerprint=physical_id,checkpoint_sha256=source['checkpoint_sha256'],
        candidate=r.at.matrix_hex(candidate),predicted_q=q,predicted_delta_q=float(q[1]-q[0]),
        action=first_action,forced_schedule=decisions,pressure_before=pressure,pressure_after=_pressure(s['sim']),
        preceding_cohort=prior,discounted_finite_reward=finite,
        discounted_finite_reward_including_preceding_delay=corrected,
        delayed_release_identity_error=released+r.GAMMA**4*settlement_cost-corrected,
        new_gradients=0,actual_S_actions=actions,actual_D_candidates=1,hashes=hashes,seconds=time.perf_counter()-tick,complete=True,
        estimand='4 original scored GS under initial forced action then HOLD, plus one ordinary GS settlement; Q predicts autonomous discounted continuation, so their numeric difference is not an unbiased Q calibration error')
    r.write(r.ROOT/'jobs'/job/'summary.json',z)
    return z


def _request_score(request,e,observed_at):
    arrival=float(request.arrival.time);deadline=(int(arrival//24)+1)*24+e.tail
    assert observed_at>=deadline
    ontime=request.finish is not None and request.finish<=deadline
    return dict(id=int(request.id),arrival=arrival,deadline=deadline,finish=request.finish,
        completed_E2E=None if request.finish is None else float(request.finish-arrival),
        penalized_E2E=float(request.finish-arrival if ontime else deadline-arrival+e.failure_penalty),
        ontime=bool(ontime),cohort_period=int(arrival//24)+1)


def scheduler_job(job,cfg,protocol):
    old=_guard_job(job,cfg)
    if old is not None:return old
    assert cfg['steps']==2
    baseline=cfg.get('baseline_job','diag.S.learned');variant=cfg['variant']
    assert variant in ('learned','alternative')
    target=None
    if variant=='alternative':
        prior=r.read(r.ROOT/'jobs'/baseline/'summary.json');target=prior['choice']
        if target is None:
            z=dict(job=job,kind='S',complete=True,physical_GS=0,unverified=True,
                reason='No eligible C/B disagreement occurred in the preregistered first baseline period; no new selection or seed')
            r.write(r.ROOT/'jobs'/job/'summary.json',z);return z
    s,L,source,physical_id=load_snapshot(cfg['snapshot']);assert s['period']==9
    hashes=L.hashes();counts=L.counts();start=s['period'];tick=time.perf_counter()
    bsource=r.ROOT/cfg['alternative_checkpoint'];bz=torch.load(bsource,map_location='cpu',weights_only=False)
    B=r.Learners(bz['state']['seed'],'B');B.restore(bz['state'])
    # Restore snapshot RNG after constructing/loading the comparison network.
    snapshot=torch.load(r.ROOT/cfg['snapshot'],map_location='cpu',weights_only=False)
    r.restore_random(cloudpickle.loads(snapshot['physical'])['rng'])
    base=L.s.scheduler;choice=None;forced=0;eligible=0;disagreements=0
    def scheduler(rng,epsilon=0.):
        original=base(rng,epsilon)
        def choose(obs,mask):
            nonlocal choice,forced,eligible,disagreements
            action=int(original(obs,mask));context=L.s.context
            sim,req=context['sim'],context['request']
            if s['period']!=start:return action
            legal=np.flatnonzero(mask)
            if len(legal)<2:return action
            eligible+=1
            with torch.no_grad():
                q=B.s.team_q(torch.as_tensor(np.asarray(obs)[None],device=B.s.device))
                alternative=int(q.masked_fill(~torch.as_tensor(np.asarray(mask)[None],device=B.s.device),-1e9).argmax(1).item())
            disagreements+=int(action!=alternative)
            identity=dict(request=int(req.id),stage=int(req.index),time=float(sim.now),
                observation_sha256=hashlib.sha256(np.asarray(obs).tobytes()).hexdigest())
            if variant=='learned' and choice is None and action!=alternative:
                choice=dict(**identity,learned_action=action,alternative_action=alternative,legal=legal.tolist(),
                    selection='first actual C-versus-frozen-B disagreement with at least two legal nodes during period9')
            elif variant=='alternative' and (identity['request'],identity['stage'])==(target['request'],target['stage']):
                assert forced==0 and identity=={k:target[k] for k in identity},'Pre-intervention physical decision state differs'
                assert action==target['learned_action'] and alternative==target['alternative_action']
                choice=deepcopy(target);forced+=1;return alternative
            return action
        return choose
    L.s.scheduler=scheduler
    try:
        for _ in range(2):
            prepared=r.prepare(s,L,False);prepared.update(action=0,probability=1.,epsilon=0.,explore=False)
            r.physical_step(s,L,prepared,job,False)
    finally:L.s.scheduler=base
    assert variant!='alternative' or forced==1,'Registered intervention was not encountered'
    z=_selected_result(s,start-1,start)
    actions=_frozen_assert(L,hashes,counts)
    focal=None
    if choice is not None:
        focal=_request_score(s['sim'].requests[choice['request']],s['e'],s['sim'].now)
        focal['included_in_reported_cohorts']=start-1<=focal['cohort_period']<=start
    total=float(sum(sum(row['penalized_delays']) for row in z['rows']))
    z.update(job=job,kind='S',variant=variant,start_period=start,choice=choice,forced_actions=forced,
        eligible_decisions=eligible,observed_disagreements=disagreements,focal=focal,total_penalized_delay_sum=total,
        peer_penalized_delay_sum=total-(focal['penalized_E2E'] if focal and focal['included_in_reported_cohorts'] else 0.),
        snapshot=cfg['snapshot'],snapshot_sha256=r.sha(r.ROOT/cfg['snapshot']),starting_physical_fingerprint=physical_id,
        checkpoint_sha256=source['checkpoint_sha256'],alternative_checkpoint_sha256=r.sha(bsource),
        new_gradients=0,actual_S_actions=actions,hashes=hashes,pressure_after=_pressure(s['sim']),
        seconds=time.perf_counter()-tick,complete=True,
        estimand='One first-disagreement S action; all other actions use frozen C and D/T stay KEEP; period8/9 original deadline scores, 2 ordinary GS, no artificial tail; one selected case is not independent optimality evidence')
    r.write(r.ROOT/'jobs'/job/'summary.json',z)
    return z


def run_job(job,cfg,protocol):
    assert cfg['mode']=='diagnostic'
    if cfg['kind']=='T':z=timing_job(job,cfg,protocol)
    elif cfg['kind']=='S':z=scheduler_job(job,cfg,protocol)
    else:raise ValueError('Unknown preregistered diagnostic kind')
    pair_summaries(protocol)
    return z


def pair_summaries(protocol):
    """Write matched finite-horizon differences only when both actual runs exist."""
    groups={}
    for job,cfg in protocol['jobs'].items():
        if cfg.get('mode')!='diagnostic':continue
        path=r.ROOT/'jobs'/job/'summary.json'
        if not path.exists():continue
        z=r.read(path);groups.setdefault((cfg['kind'],cfg['snapshot']),[]).append(z)
    pairs=[]
    for (kind,snapshot),items in groups.items():
        if len(items)!=2 or any(z.get('unverified',False) for z in items):continue
        if kind=='T':a,b=sorted(items,key=lambda z:z['action'])
        else:a,b=sorted(items,key=lambda z:z['variant']=='alternative')
        assert a['starting_physical_fingerprint']==b['starting_physical_fingerprint']
        assert a['request_identity']==b['request_identity'],'Counterfactual external request identities differ'
        out=dict(kind=kind,snapshot=snapshot,reference_job=a['job'],alternative_job=b['job'],
            common_physical_fingerprint=a['starting_physical_fingerprint'],external_requests_match=True,
            delta_reward_sum=sum(x['reward_raw'] for x in b['rows'])-sum(x['reward_raw'] for x in a['rows']),
            delta_penalized_delay_sum=sum(sum(x['penalized_delays']) for x in b['rows'])-sum(sum(x['penalized_delays']) for x in a['rows']),
            delta_holding_cost=sum(x['holding_cost'] for x in b['rows'])-sum(x['holding_cost'] for x in a['rows']),
            delta_switch_cost=sum(x['switch_cost'] for x in b['rows'])-sum(x['switch_cost'] for x in a['rows']))
        if kind=='T':
            assert a['candidate']==b['candidate'] and a['predicted_q']==b['predicted_q']
            true_delta=b['discounted_finite_reward']-a['discounted_finite_reward']
            out.update(predicted_delta_q=a['predicted_delta_q'],finite_hold_reward_delta=true_delta,
                direction_agrees=bool(np.sign(true_delta)==np.sign(a['predicted_delta_q'])),
                conditional_numeric_gap=a['predicted_delta_q']-true_delta,
                limitation='Autonomous Q and forced-HOLD finite return are different quantities; numeric gap is descriptive only, not a same-estimand prediction error')
            if 'discounted_finite_reward_including_preceding_delay' in a:
                corrected=b['discounted_finite_reward_including_preceding_delay']-a['discounted_finite_reward_including_preceding_delay']
                out.update(finite_reward_delta_including_preceding_delay=corrected,
                    preceding_cohort_delay_cost_delta=b['preceding_cohort']['rows'][0]['delay_cost']-a['preceding_cohort']['rows'][0]['delay_cost'],
                    direction_agrees_including_preceding_delay=bool(np.sign(corrected)==np.sign(a['predicted_delta_q'])))
        else:
            assert a['choice']==b['choice']
            focal=b['focal']['penalized_E2E']-a['focal']['penalized_E2E']
            peer=b['peer_penalized_delay_sum']-a['peer_penalized_delay_sum']
            out.update(choice=a['choice'],delta_focal_penalized_E2E=focal,delta_peer_penalized_delay_sum=peer,
                focal_system_opposite_direction=bool(focal*out['delta_penalized_delay_sum']<0),
                limitation='One preregistered first-disagreement sample; neither C nor the alternative B is an optimal action label')
        pairs.append(out)
    r.write(r.ROOT/'diagnostics'/'paired_summary.json',dict(pairs=pairs,physical_GS_for_analysis=0))
    return pairs


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    r.configure();r.write_guard()
    with r.worker_lock():
        try:
            r.verify_execution();protocol=r.read(r.ROOT/'protocol.json')
            run_job(args.job,protocol['jobs'][args.job],protocol)
        except BaseException as ex:
            r.append(r.ROOT/'failures.jsonl',dict(job=args.job,at=r.now(),error=repr(ex),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main()
