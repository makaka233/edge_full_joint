"""EXP125R2 four paired historical value learners. ZERO physical interaction.

Only already released rho reaches the learner. Complete 168-GS future returns
are constructed in a separate posthoc pass. No deployment actor is optimized.
"""
from pathlib import Path
import argparse
import gzip
import json
import time
import traceback
import numpy as np
import torch
from scripts.exp125r1_value_replay import rows_from,tensor_state,factual_returns,write,write_jsonl,sha,transition
from edge_joint.core_value import R2Value,known_settlement_liability

ROOT=Path('runs/results/EXP125R2/value_replay_v2')
HISTORY=Path('runs/results/EXP124/macro_experience')
JOBS=[f'train.{a}.{s}' for a in ('A','B','C') for s in (20320111,20320112)]
ARMS=('A','B','C','D')
SEED=1257101
GAMMA=.99

def discount_sum(h):return (1-GAMMA**h)/(1-GAMMA)

def make_learner(arm):
    if arm not in ARMS:raise ValueError(arm)
    return R2Value(SEED,horizon_base=arm in ('B','D'),balanced=arm in ('C','D'))

def pressure_features(state):
    relation=state['relation'].detach().cpu().numpy()
    cpu_seconds=(np.expm1(relation[...,1])+np.expm1(relation[...,3])).sum(0)
    link_seconds=np.expm1(state['link'][:,1].detach().cpu().numpy())
    age=float(torch.expm1(state['global_features'][29]))
    cpu=float(cpu_seconds.max());wire=float(link_seconds.max())
    return dict(cpu_committed_max_seconds=cpu,wired_pending_max_seconds=wire,
        maximum_known_request_age=age,severe_backlog=bool(cpu>24. or wire>24. or age>32.))

@torch.no_grad()
def prediction(learner,t,past_rho):
    state=t['state'];v,q=learner.online(state,t['candidate']);q=q.cpu().numpy()
    remain=169-t['period'];assert abs(float(state['global_features'][20])-remain/168.)<1e-6
    mean=float(np.mean(past_rho)) if past_rho else 0.;base=mean*discount_sum(remain)
    cap=learner.online._capacity(state,state['relation'][...,0]).cpu().numpy()
    return dict(gs=t['global_gs'],world=t['world'],period=t['period'],remaining=remain,
        value=float(v),selected_q=float(q[t['action']]),keep=float(q[0]),redeploy=float(q[1]),
        delta=float(q[1]-q[0]),action=t['action'],past_reward_mean_baseline=base,
        history_count=len(past_rho),history_mean=mean,discount_remaining=discount_sum(remain),
        horizon_scale=discount_sum(remain)/discount_sum(168),
        state_residual=float(v)-base,Q_state_residual=float(q[t['action']])-base,
        known_liability=float(known_settlement_liability(state)),
        return_mean=float(learner.online.return_mean),return_scale=float(learner.online.return_scale),
        no_op=bool(np.array_equal(t['candidate'],state['relation'][...,0].cpu().numpy())),
        ideal_cpu_rho=float(np.expm1(cap[0])),committed_cpu_rho=float(np.expm1(cap[1])),
        versions=list(t['versions']),behavior_probability=t['behavior_probability'],
        model_updates_before_prediction=learner.updates,terminal=t['terminal'],**pressure_features(state))

def score(rows):
    if not rows:return dict(count=0,verified=False)
    y=np.asarray([r['factual_return'] for r in rows],float)
    result=dict(count=len(rows),verified=True,target_min=float(y.min()),target_max=float(y.max()),target_mean=float(y.mean()))
    for key in ('value','selected_q','past_reward_mean_baseline'):
        x=np.asarray([r[key] for r in rows],float);e=x-y
        result[key]=dict(MAE=float(abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),
            bias=float(e.mean()),error_p95=float(np.quantile(abs(e),.95)),
            prediction_mean=float(x.mean()),prediction_min=float(x.min()),prediction_max=float(x.max()))
    return result

def distributions(rows):
    result={}
    for key in ('fresh_advantage','factual_advantage','base_factual_advantage','state_residual','Q_state_residual'):
        a=np.asarray([r[key] for r in rows],float)
        result[key]=dict(mean=float(a.mean()),variance=float(a.var()),min=float(a.min()),max=float(a.max()),
            negative_fraction=float((a<0).mean()))
    return result

def summarize(rows,updates,audits):
    # Weights count nominal loss coefficients, not independent physical samples.
    mass={};uses={};raw_mass={}
    for r in audits:
        identity=(r['world'],r['period']);mass[identity]=mass.get(identity,0.)+r['loss_weight']
        uses[identity]=uses.get(identity,0)+1
        raw_mass[identity]=raw_mass.get(identity,0.)+r['raw_squared_error_coefficient_per_head']
    weights=[dict(world=w,period=p,weight=mass[(w,p)],presentations=uses[(w,p)],
        accumulated_raw_squared_error_coefficient_per_head=raw_mass[(w,p)]) for w,p in sorted(mass)]
    return dict(all=score(rows),last8=score([r for r in rows if r['remaining']<=8]),
        last32=score([r for r in rows if r['remaining']<=32]),
        cpu_overload=score([r for r in rows if r['ideal_cpu_rho']>1.]),
        severe_backlog=score([r for r in rows if r['severe_backlog']]),
        remaining_groups={f'{lo}_{hi}':score([r for r in rows if lo<=r['remaining']<=hi]) for lo,hi in ((1,8),(9,32),(33,80),(81,168))},
        worlds={w:score([r for r in rows if r['world']==w]) for w in sorted({r['world'] for r in rows})},
        gradient_clip_fraction=float(np.mean([u['metrics']['gradnorm']>5 for u in updates])),
        parameter_delta_sum=sum(u['metrics']['parameter_delta'] for u in updates),
        updates=len(updates),unique_historical_samples=len(rows),sample_presentations=sum(uses.values()),
        per_period_weights=weights,cumulative_weight_ratio=max(mass.values())/min(mass.values()),
        total_nominal_weight=sum(mass.values()),advantages=distributions(rows),new_physical_GS=0)

def protocol():
    inputs=[HISTORY/f'{j}.jsonl.gz' for j in JOBS]
    inputs += [Path('runs/results/EXP123/macro_experience')/f'train.{a}.{s}.jsonl.gz' for a in ('J0','J1') for s in (20310111,20310112)]
    code=[Path(__file__),Path('edge_joint/core_value.py'),Path('edge_joint/long_credit.py'),
          Path('edge_joint/value_weighting.py'),Path('edge_joint/joint_value.py'),
          Path('scripts/exp125_train.py'),Path('scripts/exp125r1_value_replay.py')]
    optional=Path('edge_joint/causal_value.py')
    if optional.exists():code.append(optional)
    registered=dict(experiment='EXP125R2',document='research/EXP125R2/VALUE_PROTOCOL.md',
        document_sha256=sha('research/EXP125R2/VALUE_PROTOCOL.md'),arms=list(ARMS),jobs=JOBS,seed=SEED,
        gamma=GAMMA,updates_per_job=42,updates_per_arm=252,total_updates=1008,
        independent_historical_samples=2016,presentations_per_arm=22176,new_physical_GS=0,
        sources_sha256={str(p):sha(p) for p in inputs},code_sha256={str(p):sha(p) for p in code},
        pressure='ideal rho>1; severe if known per-node CPU+inflight seconds>24 or per-link pending seconds>24 or known oldest age>32')
    destination=ROOT/'protocol.json'
    if destination.exists():
        old=json.loads(destination.read_text('utf8'))
        if registered!=old:raise RuntimeError('Execution source or protocol differs from sealed run; use explicitly registered new output identity')
    else:write(destination,registered)

def run_job(arm,job):
    path=ROOT/f'{arm}.{job}';path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():print(json.dumps(dict(skipped_completed=str(path))),flush=True);return
    if any(path.iterdir()):raise RuntimeError('Partial run preserved: '+str(path))
    learner=make_learner(arm);started=time.time();pred=[];updates=[];audit=[];fresh=[];past=[]
    write(path/'run_identity.json',dict(arm=arm,job=job,seed=SEED,started_unix=started,
        source=str(HISTORY/f'{job}.jsonl.gz'),source_sha256=sha(HISTORY/f'{job}.jsonl.gz'),
        trainable_parameters=learner.online.parameter_count(),new_physical_GS=0))
    try:
        for raw in rows_from(HISTORY/f'{job}.jsonl.gz'):
            t=transition(raw)
            t['state']=learner.contextualize(t['state'])
            p=prediction(learner,t,past);p['rho']=t['rho'];pred.append(p)
            # Reveal current credit strictly after current prediction; freeze the
            # successor's causal history too, rather than recomputing it later.
            learner.observe_reward(t['rho'],t['world'],t['period'])
            past.append(t['rho'])
            if t['after'] is not None:t['after']=learner.contextualize(t['after'])
            fresh.append(t)
            if len(fresh)==8 or t['terminal']:
                out=learner.ingest_block(fresh)
                revisions=out['target_revision'];batch_count=len(revisions)
                for record in revisions:
                    record=dict(record)
                    record['gs']=record.get('global_gs',record.get('gs'))
                    record['observed_through_gs']=t['global_gs']
                    if 'loss_weight' not in record:
                        # A is delegated exactly to R1; its only weight is 1/N.
                        assert arm in ('A','B')
                        record['loss_weight']=1./batch_count
                    audit.append(record)
                for row,target in zip(pred[-len(fresh):],out['fresh_targets']):
                    row['fresh_target']=float(target);row['fresh_advantage']=float(target-row['value'])
                updates.append(dict(gs=t['global_gs'],world=t['world'],period=t['period'],metrics=out['metrics'],
                    fresh_targets=out['fresh_targets'],wall_seconds=time.time()-started,
                    batch_loss_mass=sum(r['loss_weight'] if 'loss_weight' in r else 1./batch_count for r in revisions)))
                write(path/'progress.json',dict(arm=arm,job=job,gs=t['global_gs'],updates=learner.updates,wall_seconds=time.time()-started))
                fresh=[]
        assert len(pred)==336 and len(updates)==42 and not fresh
        # No full future target was accessible to the optimization loop above.
        truth=factual_returns(HISTORY/f'{job}.jsonl.gz')
        for p in pred:
            p['factual_return']=truth[p['gs']];p['factual_advantage']=truth[p['gs']]-p['value']
            p['base_factual_advantage']=truth[p['gs']]-p['past_reward_mean_baseline']
        write_jsonl(path/'predictions.jsonl.gz',pred);write_jsonl(path/'updates.jsonl.gz',updates)
        write_jsonl(path/'target_revisions.jsonl.gz',audit);torch.save(learner.state(),path/'critic.last.pt')
        result=summarize(pred,updates,audit);result['wall_seconds']=time.time()-started
        if arm=='A':
            prior=list(rows_from(Path('runs/results/EXP125R1/value_replay')/f'cross_block.{job}'/'predictions.jsonl.gz'))
            result['R1_reproduction_max_abs_prediction_difference']=max(abs(a[k]-b[k]) for a,b in zip(pred,prior) for k in ('value','selected_q'))
            assert result['R1_reproduction_max_abs_prediction_difference']<=1e-9,'A no longer reproduces EXP125R1'
        assert result['sample_presentations']==3696
        write(path/'summary.json',result)
        print(json.dumps(dict(completed=f'{arm}.{job}',seconds=result['wall_seconds'],V_MAE=result['all']['value']['MAE'],physical_GS=0)),flush=True)
    except Exception:
        write_jsonl(path/'partial_predictions.jsonl.gz',pred);write_jsonl(path/'partial_updates.jsonl.gz',updates)
        write_jsonl(path/'partial_targets.jsonl.gz',audit);torch.save(learner.state(),path/'failed_critic.pt')
        (path/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise

def external():
    for arm in ARMS:
        output=ROOT/f'external.{arm}'
        if (output/'summary.json').exists():continue
        if output.exists() and any(output.iterdir()):raise RuntimeError('Preserved partial external run: '+str(output))
        output.mkdir(parents=True,exist_ok=True)
        checkpoint=ROOT/f'{arm}.train.C.20320111'/'critic.last.pt';learner=make_learner(arm)
        learner.restore(torch.load(checkpoint,map_location='cpu',weights_only=False))
        original_updates=learner.updates;allrows=[];sources={}
        for group in ('J0','J1'):
            for seed in (20310111,20310112):
                job=f'train.{group}.{seed}';source=Path('runs/results/EXP123/macro_experience')/f'{job}.jsonl.gz'
                learner.reset_prediction_history();past=[];rows=[];sources[str(source)]=sha(source)
                for raw in rows_from(source):
                    t=transition(raw);t['state']=learner.contextualize(t['state'])
                    row=prediction(learner,t,past);row.update(job=job,rho=t['rho']);rows.append(row)
                    learner.observe_reward(t['rho'],t['world'],t['period']);past.append(t['rho'])
                    if t['terminal']:break
                assert len(rows)==168
                truth=factual_returns(source,first_world_only=True)
                for row in rows:row['factual_return']=truth[row['gs']]
                allrows.extend(rows)
        assert learner.updates==original_updates
        write_jsonl(output/'predictions.jsonl.gz',allrows)
        write(output/'summary.json',dict(all=score(allrows),
            jobs={j:score([r for r in allrows if r['job']==j]) for j in sorted({r['job'] for r in allrows})},
            last8=score([r for r in allrows if r['remaining']<=8]),last32=score([r for r in allrows if r['remaining']<=32]),
            cpu_overload=score([r for r in allrows if r['ideal_cpu_rho']>1.]),severe_backlog=score([r for r in allrows if r['severe_backlog']]),
            remaining_groups={f'{lo}_{hi}':score([r for r in allrows if lo<=r['remaining']<=hi]) for lo,hi in ((1,8),(9,32),(33,80),(81,168))},
            updates=0,new_physical_GS=0,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),sources_sha256=sources,
            limitation='Already seen EXP123 historical confirmation; fixed frozen critic, no parameter selection, not fresh generalization or physical action calibration.'))
        print(json.dumps(dict(external_completed=arm,states=len(allrows),updates=0,physical_GS=0)),flush=True)

def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--arm',choices=ARMS);parser.add_argument('--job',choices=JOBS)
    parser.add_argument('--seal-only',action='store_true');parser.add_argument('--external',action='store_true')
    args=parser.parse_args();ROOT=args.output;torch.set_num_threads(1)
    protocol()
    if args.seal_only:return
    if args.external:external();return
    for job in ([args.job] if args.job else JOBS):
        for arm in ([args.arm] if args.arm else ARMS):run_job(arm,job)

if __name__=='__main__':main()
