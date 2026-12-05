"""Predeclared, zero-physical-GS regression audit on EXP124 factual returns.

Repeated offline presentations are expressly optimization passes over archived
data, never additional independent experience or a new online learning run.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import gzip
import hashlib
import json
import math
import time
import numpy as np
import torch
from torch import nn
from edge_joint.core_value import CoreValue,FoundationValueV1,FoundationValue

ROOT=Path('runs/results/EXP125/value_fit')
HISTORY=Path('runs/results/EXP124')
JOBS=[f'train.{arm}.{seed}' for arm in ('B','C') for seed in (20320111,20320112)]
VARIANTS=('historical_tanh','readout_uncompressed','relative_raw','relative_popart')
VALUE_CLASS=FoundationValueV1


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def load():
    data=[];sources={}
    for job in JOBS:
        updates=HISTORY/'updates'/f'{job}.jsonl';macro=HISTORY/'macro_experience'/f'{job}.jsonl.gz'
        sources[str(updates)]=hashlib.sha256(updates.read_bytes()).hexdigest()
        sources[str(macro)]=hashlib.sha256(macro.read_bytes()).hexdigest()
        credits={}
        for line in updates.read_text().splitlines():
            for c in json.loads(line)['credits']:
                assert c['gs'] not in credits;credits[c['gs']]=c
        with gzip.open(macro,'rt',encoding='utf8') as f:
            for line in f:
                row=json.loads(line);gs=row['global_gs'];c=credits[gs]
                assert row['period']==c['period'] and row['T_action']==c['action']
                assert math.isclose(row['rho'],c['rho'],rel_tol=1e-12,abs_tol=1e-12)
                state={k:torch.tensor(v,dtype=torch.long if k.endswith('_index') else torch.float32) for k,v in row['before'].items()}
                data.append(dict(state=state,candidate=np.asarray(row['candidate'],dtype=bool),action=int(row['T_action']),
                    target=float(c['return_target']),id=f'{job}.{gs}',job=job,gs=gs,world=row['world'],
                    policy_versions=[row['D_version'],row['S_version'],row['T_version']],
                    no_op=bool(np.array_equal(row['candidate'],np.asarray(row['before']['relation'])[...,0]))))
        assert len(credits)==336
    return data,sources


@torch.no_grad()
def predictions(learner,data):
    out=[]
    for item in data:
        v,q=learner.online(item['state'],item['candidate']);a=item['action'];q=q.cpu().numpy()
        out.append(dict(id=item['id'],job=item['job'],gs=item['gs'],split='fit' if item['gs']<=252 else 'holdout',
            target=item['target'],value=float(v),selected_q=float(q[a]),keep=float(q[0]),redeploy=float(q[1]),
            predicted_delta=float(q[1]-q[0]),action=a,no_op=item['no_op'],policy_versions=item['policy_versions']))
    return out


def metrics(rows):
    y=np.array([r['target'] for r in rows]);v=np.array([r['value'] for r in rows]);q=np.array([r['selected_q'] for r in rows])
    def score(x):return dict(MAE=float(np.abs(x-y).mean()),RMSE=float(np.sqrt(np.square(x-y).mean())),
        bias=float((x-y).mean()),output_min=float(x.min()),output_max=float(x.max()),
        error_p95=float(np.percentile(abs(x-y),95)))
    return dict(count=len(rows),target_min=float(y.min()),target_max=float(y.max()),target_mean=float(y.mean()),
        target_std=float(y.std()),V=score(v),selected_Q=score(q))


def stream_audit(data,sources):
    """The archived real 8-GS update cadence, no offline repeat presentations."""
    protocol=dict(physical_GS=0,jobs=JOBS,variants=VARIANTS,
        updates_per_job=42,samples_per_update=8,independent_target_admissions_per_job=336,
        initialization='Random seed 1256001 independently for every variant/job',
        target_source='Exactly archived factual 8-step targets, aligned by job and global_gs',
        ordering='GS 1..336; predict before observing current target batch, then one update',
        statistics='Only targets admitted through current update; no future statistics or model selection',
        limitation='Historical policies are frozen data generators; this tests cadence/fit, not new joint-policy improvement.',sources_sha256=sources)
    path=ROOT/'stream_protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=protocol:raise RuntimeError('Stream protocol changed')
    write(path,protocol);results={};all_predictions=[];all_updates=[]
    for variant in VARIANTS:
        results[variant]={}
        for job in JOBS:
            samples=sorted([t for t in data if t['job']==job],key=lambda t:t['gs'])
            learner=(VALUE_CLASS(1256001,normalize=variant=='relative_popart') if variant.startswith('relative') else CoreValue(1256001))
            if variant=='readout_uncompressed':
                learner.online.encoder.output[-1]=nn.Identity();learner.target.encoder.output[-1]=nn.Identity()
            past=[];rows=[];logs=[]
            for start in range(0,336,8):
                batch=samples[start:start+8]
                predicted=predictions(learner,batch)
                for row in predicted:
                    row.update(variant=variant,causal_past_mean=float(np.mean(past)) if past else 0.)
                rows.extend(predicted)
                log=learner.update(batch);log.update(variant=variant,job=job,gs=start+8)
                logs.append(log);past.extend(t['target'] for t in batch)
            groups={name:metrics(subset) for name,subset in [('all',rows),('first_80',rows[:80]),('last_80',rows[-80:])]}
            for name,subset in [('all',rows),('first_80',rows[:80]),('last_80',rows[-80:])]:
                groups[name]['causal_past_mean_MAE']=float(np.mean([abs(r['target']-r['causal_past_mean']) for r in subset]))
            results[variant][job]=groups;all_predictions.extend(rows);all_updates.extend(logs)
            print(json.dumps(dict(mode='stream',variant=variant,job=job,last80_MAE=groups['last_80']['V']['MAE'])),flush=True)
    write(ROOT/'stream_summary.json',dict(physical_GS=0,protocol=protocol,results=results))
    write(ROOT/'stream_predictions.json',all_predictions);write(ROOT/'stream_updates.json',all_updates)


def target_audit():
    liability={};horizon={};semantics={}
    for arm in 'ABC':
        for seed in (20320111,20320112):
            job=f'train.{arm}.{seed}'
            updates=[json.loads(l) for l in (HISTORY/'updates'/f'{job}.jsonl').read_text().splitlines()]
            credits=[c for row in updates for c in row['credits']];targets={c['gs']:c['return_target'] for c in credits}
            y=np.array([c['return_target'] for c in credits]);h=np.array([8-(c['gs']-1)%8 for c in credits])
            by_horizon=np.array([y[h==k].mean() for k in h]);bootstrap=np.array([r['bootstrap'] for r in updates])
            horizon[job]=dict(target_horizon_correlation=float(np.corrcoef(y,h)[0,1]),
                fraction_target_variance_explained_by_block_position=float(1-np.var(y-by_horizon)/np.var(y)),
                bootstrap_min=float(bootstrap.min()),bootstrap_max=float(bootstrap.max()),target_min=float(y.min()),target_max=float(y.max()))
            values=[];trajectory=[]
            with gzip.open(HISTORY/'macro_experience'/f'{job}.jsonl.gz','rt',encoding='utf8') as f:
                for line in f:
                    row=json.loads(line)
                    trajectory.append(dict(gs=row['global_gs'],world=row['world'],period=row['period'],rho=row['rho'],terminal=row['terminal']))
                    if row['global_gs']>252:continue
                    g=row['before']['global_features'];n=np.expm1(g[24]);b=-10/.99*np.expm1(g[26])/n if n>0 else 0.
                    values.append((b,targets[row['global_gs']]))
            a=np.array(values)
            liability[job]=dict(fit_count=len(a),known_liability_min=float(a[:,0].min()),known_liability_max=float(a[:,0].max()),
                Pearson_b_target=float(np.corrcoef(a.T)[0,1]),target_std=float(a[:,1].std()),residual_target_std=float((a[:,1]-a[:,0]).std()))
            mc={};worlds={}
            for row in trajectory:worlds.setdefault(row['world'],[]).append(row)
            for world,rows in worlds.items():
                assert len(rows)==168 and [r['period'] for r in rows]==list(range(1,169))
                assert rows[-1]['terminal'] and not any(r['terminal'] for r in rows[:-1])
                g=0.
                for row in reversed(rows):g=row['rho']+.99*g;mc[row['gs']]=g
            rows_by_gs={r['gs']:r for r in trajectory};records=[];reconstruction_errors=[]
            for update in updates:
                block=update['credits'];boot=float(update['bootstrap'])
                for index,c in enumerate(block):
                    remaining=len(block)-index
                    reconstructed=sum(.99**j*rows_by_gs[d['gs']]['rho'] for j,d in enumerate(block[index:]))+.99**remaining*boot
                    reconstruction_errors.append(abs(reconstructed-c['return_target']))
                    factual=mc[c['gs']]
                    records.append(dict(gs=c['gs'],world=rows_by_gs[c['gs']]['world'],period=c['period'],
                        archived_nstep_target=c['return_target'],factual_full_world_return=factual,
                        backup_steps=remaining,old_target_bootstrap=boot,difference=c['return_target']-factual))
            d=np.array([r['difference'] for r in records]);full=np.array([r['factual_full_world_return'] for r in records])
            semantics[job]=dict(world_count=len(worlds),physical_GS_added=0,
                target_reconstruction_max_error=max(reconstruction_errors),
                archived_target_range=[float(y.min()),float(y.max())],full_factual_return_range=[float(full.min()),float(full.max())],
                archived_minus_factual_mean=float(d.mean()),archived_minus_factual_MAE=float(abs(d).mean()),
                factual_mean_abs=float(abs(full).mean()),archived_mean_abs=float(abs(y).mean()),records=records,
                limitation='Full returns use already completed historical worlds with changing behavior policies. They are not independent frozen-policy Q labels. No model is trained on these MC labels in this audit; discrepancy does not prove representation incapacity.')
    write(ROOT/'known_liability_fit_only.json',liability);write(ROOT/'target_horizon_audit.json',horizon)
    write(ROOT/'return_semantics.json',semantics)


def plot_results():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ROOT/'figures';folder.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,path,title in zip(axes,[ROOT,ROOT/'pressure'],['B/C archived fitting','A pressure archived fitting']):
        for variant in VARIANTS:
            rows=json.loads((path/f'{variant}.updates.json').read_text())
            ax.plot([r['step'] for r in rows],[r['value_MAE'] for r in rows],label=variant,linewidth=.7)
        rows=json.loads((path/'v2/relative_popart.updates.json').read_text())
        ax.plot([r['step'] for r in rows],[r['value_MAE'] for r in rows],label='v2 liability residual',linewidth=.7)
        ax.set_title(title+' (0 new physical GS; unsmoothed)');ax.set_xlabel('offline optimizer step');ax.set_ylabel('batch V MAE, original reward units');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(folder/'offline_value_error_raw.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(15,11))
    for row,arm in enumerate('ABC'):
        path=ROOT/'pressure' if arm=='A' else ROOT
        v1=json.loads((path/'stream_predictions.json').read_text());v2=json.loads((path/'v2/stream_predictions.json').read_text())
        for col,seed in enumerate((20320111,20320112)):
            job=f'train.{arm}.{seed}';ax=axes[row,col]
            def series(rows,variant):return sorted([r for r in rows if r['job']==job and r['variant']==variant],key=lambda r:r['gs'])
            old=series(v1,'historical_tanh');norm=series(v1,'relative_popart');current=series(v2,'relative_popart')
            for world in (0,1):
                part=old[world*168:(world+1)*168]
                ax.plot([r['gs'] for r in part],[r['target'] for r in part],color='black',lw=.65,label='archived target' if world==0 else None)
            for rows,label,color in [(old,'old','tab:blue'),(norm,'v1','tab:orange'),(current,'v2','tab:green')]:
                for world in (0,1):
                    part=rows[world*168:(world+1)*168]
                    ax.plot([r['gs'] for r in part],[r['value'] for r in part],lw=.8,color=color,label=label if world==0 else None)
            ax.axvline(168,color='gray',ls='--',lw=.8);ax.set_title(job+'; predictions BEFORE target admission')
            ax.set_xlabel('historical training GS (world boundary 168)');ax.set_ylabel('original value units');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(folder/'stream_value_predictions_raw.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,path,title in zip(axes,[ROOT,ROOT/'pressure'],['B/C development holdout','A pressure development holdout']):
        rows=[r for r in json.loads((path/'v2/relative_popart.predictions.json').read_text()) if r['split']=='holdout']
        y=np.array([r['target'] for r in rows]);p=np.array([r['value'] for r in rows]);lo=min(y.min(),p.min());hi=max(y.max(),p.max())
        ax.scatter(y,p,s=8,alpha=.6);ax.plot([lo,hi],[lo,hi],color='black',lw=.7);ax.set_xlabel('archived factual target');ax.set_ylabel('v2 prediction');ax.set_title(title+'; all samples')
    fig.tight_layout();fig.savefig(folder/'value_holdout_scatter.png',dpi=160);plt.close(fig)
    semantics=ROOT/'return_semantics.json'
    if semantics.exists():
        evidence=json.loads(semantics.read_text());fig,axes=plt.subplots(3,2,figsize=(15,10))
        for ax,(job,result) in zip(axes.flat,evidence.items()):
            rows=result['records']
            for world in (0,1):
                part=rows[world*168:(world+1)*168]
                for key,label,color in [('archived_nstep_target','archived n-step target','tab:blue'),('factual_full_world_return','completed-world factual rho return','black')]:
                    ax.plot([r['gs'] for r in part],[r[key] for r in part],color=color,lw=.7,label=label if world==0 else None)
            ax.axvline(168,color='gray',ls='--',lw=.7);ax.set_title(job);ax.set_xlabel('historical GS; separate worlds');ax.set_ylabel('original reward units');ax.legend(fontsize=8)
        fig.suptitle('Return semantics audit: 0 new GS, no model trained on Monte Carlo labels');fig.tight_layout();fig.savefig(folder/'return_semantics_raw.png',dpi=160);plt.close(fig)


def main():
    global JOBS,ROOT,VALUE_CLASS
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=512);ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--variant',choices=VARIANTS);ap.add_argument('--overwrite',action='store_true');ap.add_argument('--stream',action='store_true')
    ap.add_argument('--pressure',action='store_true',help='Separately preregistered A-arm broad-return audit; never overwrites the B/C audit')
    ap.add_argument('--v2',action='store_true',help='Development-only revised known-liability/direct-state residual value; keep all v1 evidence')
    ap.add_argument('--audit-targets',action='store_true');ap.add_argument('--plot',action='store_true')
    ap.add_argument('--output',type=Path,help='New output base within runs/results/EXP125 for a separately identified reproduction')
    args=ap.parse_args()
    if args.output is not None:
        if not args.output.resolve().is_relative_to(Path('runs/results/EXP125').resolve()):raise ValueError('EXP125 results must stay in the protected layout')
        ROOT=args.output
    if args.pressure:
        JOBS=[f'train.A.{seed}' for seed in (20320111,20320112)];ROOT=ROOT/'pressure'
    if args.v2:
        ROOT=ROOT/'v2';VALUE_CLASS=FoundationValue
    if args.audit_targets:target_audit();return
    if args.plot:plot_results();return
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    data,sources=load();train=[x for x in data if x['gs']<=252];held=[x for x in data if x['gs']>252]
    if args.stream:
        if (ROOT/'stream_summary.json').exists() and not args.overwrite:raise RuntimeError('Stream result exists; use a new --output identity')
        stream_audit(data,sources);return
    protocol=dict(physical_GS=0,jobs=JOBS,fit_rule='Each job GS 1..252',holdout_rule='Each job GS 253..336',
        limitations=['Adjacent time holdout shares physical worlds and policies; not an independent demand test.',
            'Targets are archived eight-step factual bootstrapped returns, not true infinite-horizon values.',
            'Only selected Q is labelled; this fit cannot establish KEEP/REDEPLOY counterfactual ordering.',
            'Relative variants change no-op structure and CPU features as well as normalization; use relative_raw vs relative_popart for scale contrast.'],
        optimizer_steps=args.steps,batch_size=args.batch,distinct_fit_states=len(train),distinct_holdout_states=len(held),
        offline_sample_presentations=args.steps*args.batch,normalization='Statistics admitted from fit targets only; heldout never read by optimizer/statistics.',
        paired_initial_seed=1256001,paired_batch_seed=1256002,learning_rate=.001,variants=VARIANTS,sources_sha256=sources)
    ROOT.mkdir(parents=True,exist_ok=True);protocolpath=ROOT/'protocol.json'
    if protocolpath.exists() and json.loads(protocolpath.read_text(encoding='utf8'))!=protocol:raise RuntimeError('Protocol changed')
    write(protocolpath,protocol)
    selected=[args.variant] if args.variant else VARIANTS
    for variant in selected:
        path=ROOT/f'{variant}.json'
        if path.exists() and not args.overwrite:raise RuntimeError(f'Result exists: {path}')
        tick=time.perf_counter()
        learner=(VALUE_CLASS(1256001,normalize=variant=='relative_popart') if variant.startswith('relative') else CoreValue(1256001))
        if variant=='readout_uncompressed':
            learner.online.encoder.output[-1]=nn.Identity();learner.target.encoder.output[-1]=nn.Identity()
        if variant.startswith('relative'):learner.observe_targets(torch.tensor([x['target'] for x in train])-learner.target_offsets(train))
        rng=np.random.default_rng(1256002);trace=[]
        initial=predictions(learner,data)
        for step in range(1,args.steps+1):
            indices=rng.choice(len(train),size=args.batch,replace=False);batch=[train[i] for i in indices]
            log=learner.update(batch,update_statistics=False) if variant.startswith('relative') else learner.update(batch)
            trace.append(dict(step=step,**log))
            if step%64==0 or step==args.steps:
                print(json.dumps(dict(variant=variant,step=step,seconds=round(time.perf_counter()-tick,1),MAE=log['value_MAE'])),flush=True)
        result=predictions(learner,data)
        summaries={}
        for split in ('fit','holdout'):
            subset=[r for r in result if r['split']==split]
            summaries[split]=metrics(subset)
            summaries[split]['by_job']={job:metrics([r for r in subset if r['job']==job]) for job in JOBS}
        payload=dict(variant=variant,physical_GS=0,seconds=time.perf_counter()-tick,metrics=summaries,
            initial_metrics={split:metrics([r for r in initial if r['split']==split]) for split in ('fit','holdout')},
            parameter_count=learner.online.parameter_count(),optimizer_steps=args.steps,
            distinct_fit_states=len(train),offline_sample_presentations=args.steps*args.batch,
            evidence_scope='Offline function approximation only; no counterfactual labels or independent policy improvement.')
        write(path,payload);write(ROOT/f'{variant}.predictions.json',result);write(ROOT/f'{variant}.updates.json',trace)
        torch.save(learner.state(),ROOT/f'{variant}.pt')
    if all((ROOT/f'{v}.json').exists() for v in VARIANTS):
        allresults={v:json.loads((ROOT/f'{v}.json').read_text(encoding='utf8')) for v in VARIANTS}
        write(ROOT/'summary.json',dict(physical_GS=0,protocol=protocol,results=allresults,
            conclusion='Inspect heldout raw-unit errors and per-seed results before granting any value-learning gate.'))


if __name__=='__main__':main()
