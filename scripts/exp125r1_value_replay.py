"""EXP125R1 fixed historical, prequential value audit; ZERO physical steps.

Complete-world factual returns are computed only by the posthoc reporting path.
They are never delivered to either learner. See VALUE_REPLAY_PROTOCOL.md.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import time
import traceback
import numpy as np
import torch
from edge_joint.core_value import FoundationValue

ROOT=Path('runs/results/EXP125R1/value_replay')
HISTORY=Path('runs/results/EXP124/macro_experience')
JOBS=[f'train.{a}.{s}' for a in ('A','B','C') for s in (20320111,20320112)]
ARMS=('old_once','old_replay','cross_block')
GAMMA=.99
SEED=1257101


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_state(raw):
    if raw is None:return None
    return {k:torch.tensor(v,dtype=torch.long if k.endswith('_index') else torch.float32) for k,v in raw.items()}


def rows_from(path):
    with gzip.open(path,'rt',encoding='utf8') as stream:
        for line in stream:yield json.loads(line)


def transition(row):
    """Only this revealed transition enters learners; no future-return field."""
    return dict(state=tensor_state(row['before']),after=tensor_state(row['after']),
        candidate=np.asarray(row['candidate'],dtype=bool),action=int(row['T_action']),rho=float(row['rho']),
        world=row['world'],period=int(row['period']),global_gs=int(row['global_gs']),
        terminal=bool(row['terminal']),D_version=int(row['D_version']),S_version=int(row['S_version']),
        T_version=int(row['T_version']),versions=[int(row['D_version']),int(row['S_version']),int(row['T_version'])],
        behavior_probability=float(row['T_probability']))


def factual_returns(path,first_world_only=False):
    """Posthoc labels for already completed histories, never a learner input."""
    labels={};world=[];first=None
    for row in rows_from(path):
        if first is None:first=row['world']
        if first_world_only and row['world']!=first:break
        if world and world[-1]['world']!=row['world']:raise AssertionError('Missing real terminal')
        world.append(row)
        if row['terminal']:
            assert len(world)==168 and world[0]['period']==1 and world[-1]['period']==168
            total=0.
            for item in reversed(world):
                total=float(item['rho'])+GAMMA*total
                labels[int(item['global_gs'])]=total
            world=[]
    if world:raise AssertionError('Only complete worlds may provide factual-return labels')
    return labels


@torch.no_grad()
def prediction(learner,t,past_rho,past_targets):
    v,q=learner.online(t['state'],t['candidate']);q=q.cpu().numpy()
    cap=learner.online._capacity(t['state'],t['state']['relation'][...,0]).cpu().numpy()
    remain=169-t['period']
    base=(float(np.mean(past_rho)) if past_rho else 0.)*(1-GAMMA**remain)/(1-GAMMA)
    return dict(gs=t['global_gs'],world=t['world'],period=t['period'],value=float(v),selected_q=float(q[t['action']]),
        keep=float(q[0]),redeploy=float(q[1]),delta=float(q[1]-q[0]),action=t['action'],
        no_op=bool(np.array_equal(t['candidate'],t['state']['relation'][...,0].numpy())),
        ideal_cpu_rho=float(np.expm1(cap[0])),committed_cpu_rho=float(np.expm1(cap[1])),
        past_reward_mean_baseline=base,past_target_mean_baseline=float(np.mean(past_targets)) if past_targets else 0.,
        versions=[t['D_version'],t['S_version'],t['T_version']],behavior_probability=t['behavior_probability'],
        model_updates_before_prediction=learner.updates,terminal=t['terminal'])


class OldMechanism:
    """Original n-step targets; optional revisits preserve their first label."""
    def __init__(self,repeat):
        self.learner=FoundationValue(SEED);self.repeat=repeat;self.retained=[]

    def ingest(self,fresh):
        terminal=fresh[-1]['terminal']
        bootstrap=0. if terminal else self.learner.value(fresh[-1]['after'],target=True)
        carry=bootstrap;targets=[]
        for t in reversed(fresh):
            carry=t['rho']+GAMMA*carry;targets.append(carry)
        targets.reverse()
        labelled=[dict(t,target=float(g)) for t,g in zip(fresh,targets)]
        self.retained.extend(labelled)
        batch=self.retained if self.repeat else labelled
        # Replaying a fixed label does not create a newly observed target.
        residual=torch.tensor(targets)-self.learner.target_offsets(labelled)
        self.learner.observe_targets(residual)
        metrics=self.learner.update(batch,update_statistics=False)
        audit=[dict(gs=t['global_gs'],world=t['world'],period=t['period'],target=t['target'],
            prefix_steps=(9-(t['period']-1)%8-1),versions=[t['D_version'],t['S_version'],t['T_version']]) for t in batch]
        out=dict(metrics=metrics,fresh_targets=targets,audit=audit,bootstrap=bootstrap,
            retained_samples=len(self.retained),independent_admissions=len(fresh),
            behavior_version_count=len({(t['D_version'],t['S_version'],t['T_version']) for t in batch}))
        if terminal:self.retained=[]
        return out


def score(rows):
    if not rows:return dict(count=0)
    y=np.array([r['factual_return'] for r in rows])
    result=dict(count=len(rows),target_min=float(y.min()),target_max=float(y.max()),target_mean=float(y.mean()))
    for name in ('value','selected_q','past_reward_mean_baseline','past_target_mean_baseline'):
        x=np.array([r[name] for r in rows]);err=x-y
        result[name]=dict(MAE=float(abs(err).mean()),RMSE=float(np.sqrt((err**2).mean())),bias=float(err.mean()),
            error_p95=float(np.percentile(abs(err),95)),prediction_min=float(x.min()),prediction_max=float(x.max()))
    return result


def horizon_association(audit):
    if not audit:return {}
    y=np.array([r['target'] for r in audit]);b=np.array([8-(r['period']-1)%8 for r in audit])
    fitted=np.array([y[b==v].mean() for v in b])
    variance=float(y.var())
    return dict(linear_R2=float(np.corrcoef(b,y)[0,1]**2) if variance>1e-20 else 0.,
        grouped_variance_explained=float(fitted.var()/variance) if variance>1e-20 else 0.)


def summarize(predictions,updates,audits):
    labels={r['gs']:r['factual_return'] for r in predictions}
    first={};last={}
    for r in audits:first.setdefault(r['gs'],r);last[r['gs']]=r
    result=dict(all=score(predictions),last80=score(predictions[-80:]),
        cpu_overload=score([r for r in predictions if r['ideal_cpu_rho']>1.]),
        committed_overload=score([r for r in predictions if r['committed_cpu_rho']>1.]),
        worlds={w:score([r for r in predictions if r['world']==w]) for w in sorted({r['world'] for r in predictions})},
        optimizer_updates=len(updates),distinct_historical_samples=len(predictions),
        presentations=sum(u['metrics']['actual_samples'] for u in updates),
        gradient_clip_fraction=float(np.mean([u['metrics']['gradnorm']>5 for u in updates])),
        parameter_delta_sum=sum(u['metrics']['parameter_delta'] for u in updates),
        first_target_horizon=horizon_association(list(first.values())),last_target_horizon=horizon_association(list(last.values())),
        first_target_full_return_MAE=float(np.mean([abs(r['target']-labels[g]) for g,r in first.items()])),
        last_target_full_return_MAE=float(np.mean([abs(r['target']-labels[g]) for g,r in last.items()])),
        new_physical_GS=0)
    return result


def write_jsonl(path,rows):
    with gzip.open(path,'wt',encoding='utf8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def run_job(arm,job):
    path=ROOT/f'{arm}.{job}'
    path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():
        print(json.dumps(dict(skipped_completed=str(path))),flush=True);return
    if any(path.iterdir()):raise RuntimeError(f'Partial run preserved: use --output for an explicitly identified retry: {path}')
    if arm=='cross_block':
        from edge_joint.core_value import ContinuingValue
        mechanism=ContinuingValue(SEED)
        learner=mechanism
    else:
        mechanism=OldMechanism(arm=='old_replay');learner=mechanism.learner
    started=time.time();pred=[];updates=[];audit=[];fresh=[];past_rho=[];past_targets=[]
    write(path/'run_identity.json',dict(arm=arm,job=job,seed=SEED,started_unix=started,source= str(HISTORY/f'{job}.jsonl.gz'),
        source_sha256=sha(HISTORY/f'{job}.jsonl.gz'),new_physical_GS=0))
    try:
        for row in rows_from(HISTORY/f'{job}.jsonl.gz'):
            t=transition(row)
            # Prediction is causally before revealing this transition's rho.
            p=prediction(learner,t,past_rho,past_targets);p['rho']=t['rho'];pred.append(p)
            past_rho.append(t['rho']);fresh.append(t)
            if len(fresh)==8 or t['terminal']:
                if arm=='cross_block':
                    raw=mechanism.ingest_block(fresh)
                    out=dict(raw,audit=raw['target_revision'])
                else:out=mechanism.ingest(fresh)
                for a in out['audit']:
                    a=dict(a)
                    if 'gs' not in a:a['gs']=a['global_gs']
                    a['observed_through_gs']=t['global_gs'];audit.append(a)
                past_targets.extend(out['fresh_targets'])
                updates.append({k:v for k,v in out.items() if k not in ('audit','fresh_targets','target_revision','retained_targets') }|dict(gs=t['global_gs'],world=t['world'],
                    period=t['period'],fresh_targets=out['fresh_targets'],wall_seconds=time.time()-started))
                write(path/'progress.json',dict(arm=arm,job=job,gs=t['global_gs'],updates=learner.updates,wall_seconds=time.time()-started))
                fresh=[]
                if t['global_gs']%56==0:print(json.dumps(dict(arm=arm,job=job,gs=t['global_gs'],updates=learner.updates,seconds=time.time()-started)),flush=True)
        assert len(pred)==336 and len(updates)==42 and not fresh
        # A separate second pass now computes labels from completed history.
        truth=factual_returns(HISTORY/f'{job}.jsonl.gz')
        for p in pred:p['factual_return']=truth[p['gs']]
        write_jsonl(path/'predictions.jsonl.gz',pred);write_jsonl(path/'updates.jsonl.gz',updates);write_jsonl(path/'target_revisions.jsonl.gz',audit)
        torch.save(learner.state(),path/'critic.last.pt')
        summary=summarize(pred,updates,audit);summary['wall_seconds']=time.time()-started
        write(path/'summary.json',summary)
        print(json.dumps(dict(completed=str(path),seconds=summary['wall_seconds'],V_MAE=summary['all']['value']['MAE'])),flush=True)
    except Exception:
        write_jsonl(path/'partial_predictions.jsonl.gz',pred);write_jsonl(path/'partial_updates.jsonl.gz',updates);write_jsonl(path/'partial_targets.jsonl.gz',audit)
        torch.save(learner.state(),path/'failed_critic.pt')
        (path/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise


def protocol():
    source_paths=[HISTORY/f'{j}.jsonl.gz' for j in JOBS]
    source_paths += [Path('runs/results/EXP123/macro_experience')/f'train.{a}.{s}.jsonl.gz'
                    for a in ('J0','J1') for s in (20310111,20310112)]
    code_paths=[Path(__file__),Path('edge_joint/core_value.py'),Path('edge_joint/long_credit.py')]
    registered=dict(protocol_document='research/EXP125R1/VALUE_REPLAY_PROTOCOL.md',protocol_sha256=sha('research/EXP125R1/VALUE_REPLAY_PROTOCOL.md'),
        arms=ARMS,jobs=JOBS,seed=SEED,gamma=GAMMA,updates_per_job=42,physical_GS=0,
        unique_historical_samples_per_arm=2016,presentations_per_arm=dict(old_once=2016,old_replay=22176,cross_block=22176),
        sources_sha256={str(p):sha(p) for p in source_paths},code_sha256={str(p):sha(p) for p in code_paths if p.exists()})
    destination=ROOT/'protocol.json'
    if destination.exists():
        previous=json.loads(destination.read_text(encoding='utf8'))
        if registered!=previous:raise RuntimeError('Protocol or code identity changed; use a separate documented output identity')
    else:write(destination,registered)


def external():
    """Frozen cross-history check, no updates and no use for model selection."""
    for arm in ARMS:
        output=ROOT/f'external.{arm}'
        if (output/'summary.json').exists():continue
        if output.exists() and any(output.iterdir()):raise RuntimeError(f'Preserved partial external run: {output}')
        output.mkdir(parents=True,exist_ok=True)
        checkpoint=ROOT/f'{arm}.train.C.20320111'/'critic.last.pt'
        if arm=='cross_block':
            from edge_joint.core_value import ContinuingValue
            learner=ContinuingValue(SEED)
        else:learner=FoundationValue(SEED)
        learner.restore(torch.load(checkpoint,map_location='cpu',weights_only=False))
        original_updates=learner.updates;allrows=[];sources={}
        for group in ('J0','J1'):
            for seed in (20310111,20310112):
                job=f'train.{group}.{seed}';path=Path('runs/results/EXP123/macro_experience')/f'{job}.jsonl.gz'
                sources[str(path)]=sha(path);past=[];rows=[]
                for raw in rows_from(path):
                    t=transition(raw);row=prediction(learner,t,past,[]);row['job']=job;row['rho']=t['rho'];rows.append(row)
                    past.append(t['rho'])
                    if t['terminal']:break
                assert len(rows)==168
                truth=factual_returns(path,first_world_only=True)
                for row in rows:row['factual_return']=truth[row['gs']]
                allrows.extend(rows)
        assert learner.updates==original_updates
        write_jsonl(output/'predictions.jsonl.gz',allrows)
        write(output/'summary.json',dict(all=score(allrows),
            jobs={j:score([r for r in allrows if r['job']==j]) for j in sorted({r['job'] for r in allrows})},
            cpu_overload=score([r for r in allrows if r['ideal_cpu_rho']>1.]),updates=0,new_physical_GS=0,
            checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),sources_sha256=sources,
            limitation='Frozen cross-history factual-return prediction; different behavior policies, not current-policy Q calibration or new physical generalization.'))
        print(json.dumps(dict(external_completed=arm,states=len(allrows))),flush=True)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=ROOT/'figures';figures.mkdir(parents=True,exist_ok=True)
    colors=dict(old_once='#b14949',old_replay='#d19a19',cross_block='#2369ab')
    aggregate={}
    for job in JOBS:
        data={};targets={}
        for arm in ARMS:
            folder=ROOT/f'{arm}.{job}'
            if not (folder/'summary.json').exists():continue
            data[arm]=list(rows_from(folder/'predictions.jsonl.gz'))
            targets[arm]=list(rows_from(folder/'target_revisions.jsonl.gz'))
            aggregate.setdefault(arm,{})[job]=json.loads((folder/'summary.json').read_text(encoding='utf8'))
        if not data:continue
        for world in sorted({r['world'] for r in next(iter(data.values()))}):
            fig,axes=plt.subplots(4,1,figsize=(13,14),sharex=True,constrained_layout=True)
            ref=[r for r in next(iter(data.values())) if r['world']==world]
            x=[r['period'] for r in ref];truth=[r['factual_return'] for r in ref]
            for axis in axes[:2]:axis.plot(x,truth,color='black',label='Posthoc factual full-world return',linewidth=1.5)
            axes[2].plot(x,[abs(r['past_reward_mean_baseline']-r['factual_return']) for r in ref],color='#777777',label='Causal past reward mean baseline')
            axes[3].plot(x,[r['rho'] for r in ref],color='black',label='Actual causally released rho')
            for arm,allrows in data.items():
                rows=[r for r in allrows if r['world']==world]
                axes[0].plot(x,[r['value'] for r in rows],label=arm,color=colors[arm])
                axes[1].plot(x,[r['selected_q'] for r in rows],label=arm,color=colors[arm])
                axes[2].plot(x,[abs(r['value']-r['factual_return']) for r in rows],label=arm,color=colors[arm])
            for ax,title in zip(axes,['Prequential V (original Reward units)','Prequential selected Q (factual action only)','Absolute V forecast error','Historical released credit (not raw environment Reward)']):
                ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
            axes[-1].set_xlabel('Physical period within this independent 168-GS world')
            fig.suptitle(f'{job} / {world}; no smoothing, no new physical GS')
            fig.savefig(figures/f'{job}.{world.split(".")[-1]}.predictions.png',dpi=150);plt.close(fig)
            fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True,constrained_layout=True)
            for ax in axes:ax.plot(x,truth,color='black',label='Posthoc factual return')
            for arm,audit in targets.items():
                first={};last={}
                for r in audit:
                    if r['world']!=world:continue
                    first.setdefault(r['period'],r);last[r['period']]=r
                axes[0].plot(x,[first[t]['target'] for t in x],label=arm,color=colors[arm])
                axes[1].plot(x,[last[t]['target'] for t in x],label=arm,color=colors[arm])
            axes[0].set_title('First admitted targets');axes[1].set_title('Last revised targets (terminal labels are retrospective)')
            for ax in axes:ax.legend();ax.grid(alpha=.2)
            axes[-1].set_xlabel('Physical period; each world is plotted separately')
            fig.savefig(figures/f'{job}.{world.split(".")[-1]}.targets.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,constrained_layout=True)
        for arm in data:
            updates=list(rows_from(ROOT/f'{arm}.{job}'/'updates.jsonl.gz'))
            axes[0].plot([r['gs'] for r in updates],[r['metrics']['gradnorm'] for r in updates],label=arm,color=colors[arm])
            axes[1].plot([r['gs'] for r in updates],[r['metrics']['parameter_delta'] for r in updates],label=arm,color=colors[arm])
        axes[0].axhline(5,color='black',linestyle='--',label='Clip threshold');axes[0].set_title('Raw gradient norm');axes[1].set_title('Actual parameter update norm')
        for ax in axes:ax.axvline(168,color='grey',linestyle=':');ax.legend();ax.grid(alpha=.2)
        axes[1].set_xlabel('Historical GS (world boundary marked; no new interactions)')
        fig.savefig(figures/f'{job}.updates.png',dpi=150);plt.close(fig)
    write(ROOT/'aggregate_summary.json',aggregate)


def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--arm',choices=ARMS);parser.add_argument('--job',choices=JOBS)
    parser.add_argument('--plot',action='store_true');parser.add_argument('--external',action='store_true')
    args=parser.parse_args();ROOT=args.output;torch.set_num_threads(1)
    if args.plot:plot();return
    if args.external:external();return
    protocol()
    for job in ([args.job] if args.job else JOBS):
        for arm in ([args.arm] if args.arm else ARMS):run_job(arm,job)


if __name__=='__main__':main()
