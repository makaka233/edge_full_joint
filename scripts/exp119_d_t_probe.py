"""Fork archived EXP118 deployment decisions and measure 1/4/12-window holding."""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess

import cloudpickle
import numpy as np
import torch

from edge_joint import experiment, matched_service as service, physical_checkpoint as physical, runtime as core
from edge_joint import timing_physics as timing
from scripts.exp118_audit import min_utilization


ROOT=Path('runs/results/EXP119')
SOURCE=ROOT.with_name('EXP118')
OPENINGS=(37,48)
HORIZONS=(1,4,12)
PHYSICAL_LIMIT=125


def verify_protected():
    manifest=ROOT/'protected_before.json';records=core.read(manifest)['files']
    errors={}
    for name,record in records.items():
        path=Path(name)
        if not path.is_file():errors[name]='missing'
        elif core.sha(path)!=record['sha256']:errors[name]='changed'
    core.write(ROOT/'protection_after.json',dict(verified=not errors,files=len(records),differences=errors,
                                               before_sha256=core.sha(manifest),at=core.now().isoformat()))
    assert not errors,errors


def physical_results(rows):
    completed=np.concatenate([r['completed_delays'] for r in rows]);penalty=np.concatenate([r['penalized_delays'] for r in rows])
    return dict(reward=sum(r['reward_raw'] for r in rows),completed_at_cutoff=len(completed),requests=len(penalty),
        cutoff_completed_e2e=float(completed.mean()),penalized_e2e=float(penalty.mean()),p99=float(np.quantile(penalty,.99)),
        holding=sum(r['holding_cost'] for r in rows),switch=sum(r['switch_cost'] for r in rows),
        total=sum(r['holding_cost']+r['switch_cost'] for r in rows),censored=sum(r['censored'] for r in rows),
        severe=sum(r['reward_raw']<=-20 for r in rows),cpu_peak=max(r['cpu_backlog'] for r in rows),
        wired_peak=max(r['wired_backlog'] for r in rows),inflight_end=rows[-1]['backlog_out'])


def run():
    protected=core.read(ROOT/'protected_before.json')['files']
    assert not (ROOT/'attempts.jsonl').exists(),'Previous attempt requires audit'
    torch.set_num_threads(1)
    experiment.set_root(ROOT);service.install('multi')
    history=SOURCE/'aligned.20261205'
    archive=core.read(history/'compact/holdout.200.json')
    plan=core.read(SOURCE/'protocol.json');case=archive['case']
    model_path=history/'models/last.pt'
    mature_path=ROOT.parent/'EXP115/multi/seed20261113/models/last.pt'
    paths={'short':model_path,'mature':mature_path}
    fingerprints={name:core.sha(path) for name,path in paths.items()}
    assert all(fingerprints[name]==protected[path.as_posix()]['sha256'] for name,path in paths.items())
    base,mature=(torch.load(path,map_location='cpu',weights_only=False) for path in paths.values())
    L=service.Learners.from_state(base['seed'],base['state'])
    assert L.hashes()==archive['model_hashes'] and L.t.prior=='pressure'
    M=service.Learners.from_state(mature['seed'],mature['state'])
    before=[core.digest(model.state()) for model in (L,M)]
    s_actions=L.s.actions
    cfg=replace(L.cfg,freeze_ds=True);short_model=(cfg,L.d,L.s,L.gate)
    mature_model=(cfg,M.d,L.s,L.gate)
    start=physical.initial(plan,L,case)
    e,sim,ctx,prepared=(start[k] for k in ('e','sim','ctx','prepared'))
    attempts=0

    def step(group,p,e,sim,ctx,prepared,action):
        nonlocal attempts
        assert attempts<PHYSICAL_LIMIT
        attempts+=1;meta=dict(arm=group,period=p,index=attempts)
        core.append(ROOT/'attempts.jsonl',dict(**meta,start=True))
        sim,row,cohort=timing.step(e,sim,ctx,p,case,short_model,prepared,action)
        core.append(ROOT/'attempts.jsonl',dict(**meta,start=False,events=row['events']))
        return sim,row,cohort

    snapshots={}
    for p in range(1,max(OPENINGS)):
        known=archive['rows'][p-1]
        action=1 if p==1 else L.t.act([*prepared['x'],(169-p)/167])[0]
        if p>1:assert action==known['t_action']
        if p in OPENINGS:
            snapshots[p]=(cloudpickle.dumps((e,sim,ctx,prepared),protocol=5),physical.physical_fingerprint(e,sim,ctx))
        sim,row,_=step('prefix',p,e,sim,ctx,prepared,action)
        for key in ('trace_sha256','active_matrix','backlog_out','s_decisions'):
            assert row[key]==known[key],(p,key)
        prepared=timing.observation(e,sim,ctx,p+1,case,short_model)
    snapshots[max(OPENINGS)]=(cloudpickle.dumps((e,sim,ctx,prepared),protocol=5),physical.physical_fingerprint(e,sim,ctx))

    contrasts={}
    for opening,(snapshot,state_hash) in snapshots.items():
        outputs={}
        for arm in ('keep','short','mature'):
            e,sim,ctx,prepared=cloudpickle.loads(snapshot)
            assert physical.physical_fingerprint(e,sim,ctx)==state_hash
            known=archive['rows'][opening-1]
            assert timing.matrix_hex(sim.deployment)==known['old_matrix']
            assert timing.matrix_hex(prepared['candidate'])==known['candidate_matrix']
            assert prepared['x']==known['timing_observation']
            if arm=='mature':prepared=timing.observation(e,sim,ctx,opening,case,mature_model)
            old_batch=[q for q in sim.requests if (opening-2)*24<=q.arrival.time<(opening-1)*24]
            rows=[];requested=[]
            for p in range(opening,opening+max(HORIZONS)+1):
                sim,row,cohort=step(f'{opening}.{arm}',p,e,sim,ctx,prepared,int(p==opening and arm!='keep'))
                requested.extend([[r.id,r.arrival.time,int(r.arrival.user),int(r.arrival.service),int(r.arrival.access)] for r in cohort])
                rows.append((row,cohort))
                prepared=timing.observation(e,sim,ctx,p+1,case,short_model)
            settled=[]
            for row,cohort in rows[:-1]:
                timing.settle(e,row,cohort)
                demand=np.asarray(row['demand_by_service'])[e.w.stage_service]*e.w.stages[:,0]
                rho,singleton=min_utilization(row['active_matrix'],e.w.nodes[:,0],demand)
                row.update(min_cpu_utilization=rho,singleton_stages=singleton,
                           cpu_backlog=sum(r['work_pending'] for r in row['cpu']),
                           wired_backlog=sum(r['work_pending'] for r in row['wired']))
                settled.append(row)
            reports={str(h):physical_results(settled[:h]) for h in HORIZONS}
            previous=service.at.request_metrics(old_batch,(opening-1)*24+e.tail,e.failure_penalty)
            leave={'reward_raw','holding_cost','switch_cost','period','requests','e2e_penalized','censored','drops','p99',
                   'active_matrix','active_replicas','min_cpu_utilization','singleton_stages','cpu_backlog','wired_backlog','backlog_out'}
            outputs[arm]=dict(request_identity=core.fp(requested),horizons=reports,
                previous_batch=dict(censored=previous['censored'],e2e_penalized=previous['e2e_penalized']),
                rows=[{k:v for k,v in row.items() if k in leave} for row in settled])
        assert len({value['request_identity'] for value in outputs.values()})==1
        contrasts[str(opening)]=dict(state=state_hash,arms=outputs)
    L.s.actions=s_actions
    assert [core.digest(model.state()) for model in (L,M)]==before
    assert attempts==PHYSICAL_LIMIT
    core.write(ROOT/'paired.json',dict(source_models=fingerprints,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        opened=contrasts,physical_gs=attempts,new_gradients=0,eval_horizon_gs=HORIZONS,no_early_tail=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protect',action='store_true')
    if parser.parse_args().protect:verify_protected()
    else:run()
