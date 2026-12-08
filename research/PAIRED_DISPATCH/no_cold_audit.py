"""Verify the native warm-start switch experiment, with full frozen and training curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import torch
from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST.summarize import episode_rows
from research.S_LEARNED.joint import OutcomeScheduler
from .evaluate import Job, CASES, CHECKPOINTS, SEEDS, frozen, validate_snapshot


METRICS=['reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal','redeploy']


def read(path):
    return json.loads(path.read_text())


def jobs_for(root, cold, evidence):
    own=[]
    original=[]
    completion={}
    for seed in SEEDS:
        status=read(root/'training'/'workers'/'paired'/str(seed)/'finished.json')
        if not status['stopped'] and status['checkpoint_gs']!=704:
            raise ValueError(f'Unexpected training termination for {seed}')
        checkpoints=[]
        for gs in CHECKPOINTS:
            file=root/'snapshots'/str(seed)/f'{gs}.pt'
            if not file.exists() and status['stopped'] and gs>status['checkpoint_gs']:
                continue
            if not file.exists():
                raise FileNotFoundError(file)
            checkpoints.append(gs)
            for case in CASES:
                own.append(Job(root,root/'frozen','native',seed,gs,case,root))
                original.append(Job(root,evidence,'native',seed,gs,case,cold))
        completion[str(seed)]=dict(stopped=status['stopped'],actual_main_gs=status['checkpoint_gs'],
                                   reached=checkpoints,unreached=sorted(set(CHECKPOINTS)-set(checkpoints)))
    original.extend(Job(root,evidence,'cap10.5',SEEDS[0],0,case,cold) for case in CASES)
    return own,original,completion


def model_identity(jobs, cold):
    identities={}
    for path in sorted({j.checkpoint for j in jobs}):
        learner,identity=restored(path)
        if not isinstance(learner.s,OutcomeScheduler) or learner.s.cold_start!=cold:
            raise ValueError(f'Restored wrong scheduling backend at {path}')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if learner.hashes()!=saved['state']['hashes']:
            raise ValueError(f'Restored policy network hashes differ at {path}')
        identities[f'{learner.seed}/{identity["training_gs"]}']=dict(sha256=frozen.checksum(path),
            cold_start=learner.s.cold_start, temperature=float(learner.s.online.cold_temperature),
            hashes=learner.hashes(),source_counts=saved['original_counts'])
    return identities


def source_windows(base, arm, end):
    rows=[]
    for seed in SEEDS:
        prefix=Path('episodes')/'paired'/str(seed)/'training'
        for sub in (base/'training',base/'training'/'continuous'):
            rows.extend(episode_rows(sub/prefix,seed,arm,end[str(seed)]['actual_main_gs']))
    return rows


def differences(frame):
    keys=['case','seed','gs']
    models=frame[frame.arm!='cap10.5']
    n=models[models.arm=='no_cold'].set_index(keys)[METRICS]
    c=models[models.arm=='cold'].set_index(keys)[METRICS]
    arm=(n-c).reset_index()
    rule=frame[frame.arm=='cap10.5'].set_index('case')
    rel=[]
    for row in models.to_dict('records'):
        ref=rule.loc[row['case']]
        rel.append(dict(case=row['case'],seed=row['seed'],gs=row['gs'],arm=row['arm'],
                        **{m:row[m]-ref[m] for m in METRICS}))
    slopes=[]
    for (case,seed,name),group in models.groupby(['case','seed','arm']):
        g=group.set_index('gs')
        for a,b in ((0,32),(32,704),(368,704)):
            if a in g.index and b in g.index:
                slopes.append(dict(case=case,seed=seed,arm=name,first=a,last=b,
                                   **{m:g.loc[b,m]-g.loc[a,m] for m in METRICS}))
    return arm,pd.DataFrame(rel),pd.DataFrame(slopes)


def charts(frame, training, output):
    font=next((f.name for f in font_manager.fontManager.ttflist if f.name.startswith('Noto Sans CJK')),None)
    if font:plt.rcParams['font.family']=font
    def tr(en,zh):return zh if font else en
    labels={'cold':tr('Original cold start','原冷启动'),'no_cold':tr('No cold start','去除冷启动'),
            'cap10.5':tr('Fixed physical policy','固定物理策略')}
    colors={'cold':'#34628c','no_cold':'#b84b2c'}
    for start in (0,32):
        fig,axes=plt.subplots(2,2,figsize=(10,6.2),sharex='col')
        for j,case in enumerate(('925','926')):
            g=frame[frame['case']==case]
            for i,(m,title) in enumerate((('reward',tr('Mean raw reward','平均原始 Reward')),
                                         ('mean_ms',tr('Penalized E2E (ms)','惩罚时延（ms）')))):
                ax=axes[i,j]
                for arm in colors:
                    runs=g[(g.arm==arm)&(g.gs>=start)]
                    for _,series in runs.groupby('seed'):
                        ax.plot(series.gs,series[m],lw=.85,alpha=.3,color=colors[arm])
                    mean=runs.groupby('gs')[m].mean()
                    ax.plot(mean.index,mean,lw=2,marker='o',ms=3,color=colors[arm],label=labels[arm])
                ax.axhline(g[g.arm=='cap10.5'].iloc[0][m],lw=1,color='#454545',ls=':',label=labels['cap10.5'])
                ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
                if i==0:ax.set_title(f'{tr("Blind demand","盲测需求")} {case}')
                if i==1:ax.set_xlabel(tr('Training GS','训练 GS'))
        fig.suptitle(tr('Frozen evaluation · thin lines show each model seed','冻结策略评估   |   细线为各模型种子，粗线为平均值'))
        handles,labs=axes[0,0].get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',ncol=3,frameon=False)
        fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(output/f'blind_after_{start}.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
    for i,seed in enumerate(SEEDS):
        for j,(m,title) in enumerate((('raw_reward',tr('Raw reward','原始 Reward')),
                                     ('penalized_e2e_ms',tr('Penalized E2E (ms)','惩罚时延（ms）')))):
            ax=axes[i,j]
            for arm in colors:
                g=training[(training.arm==arm)&(training.seed==seed)]
                ax.plot(g.training_gs,g[m],lw=.7,color=colors[arm],alpha=.8,label=labels[arm])
            ax.set_title(f'{tr("Model seed","模型种子")} {seed}');ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
            if i:ax.set_xlabel(tr('Training GS','训练 GS'))
    handles,labs=axes[0,0].get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(output/'training_windows.png',dpi=150);plt.close(fig)


def audit(root,cold,evidence,output):
    own,controls,completion=jobs_for(root,cold,evidence)
    receipt=frozen.verify(own,cases=CASES,validate_snapshot=validate_snapshot)
    cold_receipt=frozen.verify(controls,cases=CASES,validate_snapshot=validate_snapshot)
    if receipt['demand']!=cold_receipt['demand']:
        raise ValueError('Frozen demands differ between registered no-cold, cold and physical policies')
    # Verify actual restored scheduling class, flags, and equality of D/T/baseline at 0 GS.
    identity=model_identity(own,False)
    control=model_identity(controls,True)
    for seed in SEEDS:
        a=identity[f'{seed}/0']['hashes'];b=control[f'{seed}/0']['hashes']
        if any(a[k]!=b[k] for k in ('D','T','T_target','baseline')) or a['S_online']==b['S_online']:
            raise ValueError(f'Paired initialization isolation failed for {seed}')
    frame=pd.DataFrame([dict(read(j.folder/'summary.json'),arm='no_cold') for j in own]+
                        [dict(read(j.folder/'summary.json'),arm='cold' if j.arm=='native' else j.arm) for j in controls])
    frame=frame.sort_values(['case','arm','seed','gs'])
    paired,rule,slopes=differences(frame)
    training=pd.DataFrame(source_windows(root,'no_cold',completion)+source_windows(cold,'cold',completion)).sort_values(['arm','seed','training_gs'])
    if training.duplicated(['arm','seed','training_gs']).any() or (
            training.groupby(['seed','training_gs'])[['case_id','period','requests','phase']].nunique()>1).any().any():
        raise ValueError('Training window identities disagree')
    for seed in SEEDS:
        if not completion[str(seed)]['stopped']:
            for arm in ('cold','no_cold'):
                gs=training[(training.seed==seed)&(training.arm==arm)].training_gs
                if gs.tolist()!=list(range(1,705)):raise ValueError('Missing completed training clocks')
    output.mkdir(exist_ok=True,parents=True)
    for name,rows in [('frozen',frame),('training_windows',training),('no_cold_minus_cold',paired),
                      ('model_minus_physical',rule),('checkpoint_changes',slopes)]:rows.to_csv(output/f'{name}.csv',index=False)
    primary=paired[(paired.gs==704)&paired['case'].isin(['925','926'])]
    late=slopes[(slopes.arm=='no_cold')&(slopes['first']==368)&slopes['case'].isin(['925','926'])]
    ok=len(primary)==4 and len(late)==4 and (primary.reward>0).all() and (primary.mean_ms<0).all() and (
        primary[['severe','dropped','censored']]<=0).all().all() and (late.reward>0).all() and (late.mean_ms<0).all()
    receipt.update(training_end=completion, restored_no_cold=identity, restored_cold=control,
                   paired_control_demand=cold_receipt['demand'], promoted=bool(ok),physical_training_windows=len(training))
    (output/'verification.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
    charts(frame,training,output)
    print(f'{len(own)} no-cold evaluations, {len(training)} training observations, registered promotion={bool(ok)}',flush=True)


def early_comparison(root,cold,evidence,output):
    own=[Job(root,root/'frozen','native',s,g,k,root) for s in SEEDS for k in ('925','926') for g in (0,32)]
    original=[Job(root,evidence,'native',j.seed,j.gs,j.case,cold) for j in own]
    a=frozen.verify(own,cases=CASES,validate_snapshot=validate_snapshot)
    b=frozen.verify(original,cases=CASES,validate_snapshot=validate_snapshot)
    if a['demand']!=b['demand']:
        raise ValueError('Early frozen comparisons have unmatched requests')
    all_rows=[dict(read(j.folder/'summary.json'),arm=arm) for arm,jobs in (
        ('no_cold',own),('cold',original)) for j in jobs]
    data=pd.DataFrame(all_rows)
    differences=[]
    for (seed,case),group in data.groupby(['seed','case']):
        values=group.set_index(['arm','gs'])
        for metric in METRICS:
            x=[values.loc[('cold',gs),metric] for gs in (0,32)]
            y=[values.loc[('no_cold',gs),metric] for gs in (0,32)]
            differences.append(dict(seed=seed,case=case,metric=metric,cold0=x[0],cold32=x[1],
                                    no_cold0=y[0],no_cold32=y[1],cold_32_minus_0=x[1]-x[0],
                                    no_cold_32_minus_0=y[1]-y[0],no_cold_minus_cold_at32=y[1]-x[1]))
    output.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(differences).to_csv(output/'early_primary_contrasts.csv',index=False)
    data.to_csv(output/'early_primary_frozen.csv',index=False)
    (output/'early_verification.json').write_text(json.dumps({'no_cold':a,'cold':b},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path,help='No-cold root with snapshots, training and frozen subdirectories')
    p.add_argument('--cold-native',required=True,type=Path,help='Original cold training and snapshots root')
    p.add_argument('--cold-frozen',required=True,type=Path,help='Original cold and cap10.5 frozen evidence directory')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--early-only',action='store_true',help='Verify and compare only the primary 0 and 32 GS endpoints')
    a=p.parse_args()
    (early_comparison if a.early_only else audit)(a.root,a.cold_native,a.cold_frozen,a.output)
