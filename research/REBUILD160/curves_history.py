"""Read-only historical analysis. No actor, torch, simulator, or weight loading.

Run from the established checkout: python research/REBUILD160/curves_history.py
Outputs: runs/results/REBUILD160/history/. Existing historical files are untouched.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/results/REBUILD160/history'
ZIP150 = ROOT / 'runs/results/REBUILD150/REBUILD150-results-20261223-185312.zip'
PHASES = [(1, 64), (65, 128), (129, 192), (193, 256)]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    n = len(rows)
    if not n:
        return {'n': 0}
    arrivals, area = sum(r['arrivals'] for r in rows), sum(r['delta'] for r in rows)
    delay = np.array([r['observed_s'] for r in rows])
    counts = np.array([r['K'] for r in rows])
    return dict(n=n, arrivals=arrivals, residence_s=area, weighted_observed_s=area/arrivals,
                reward=float(np.mean([r['reward'] for r in rows])),
                risk=float(np.mean([r['risk'] for r in rows])),
                severe=float(np.mean([r['severe'] for r in rows])),
                low=float(np.mean([r['low'] for r in rows])),
                cold_share=float(np.mean([r['period']==1 for r in rows])),
                K=float(counts.mean()), K_q10=float(np.quantile(counts,.1)),
                K_q50=float(np.median(counts)), K_q90=float(np.quantile(counts,.9)),
                singles=float(np.mean([r['singles'] for r in rows])),
                pending_mean=float(np.mean([r['pending'] for r in rows])),
                pending_max=int(max(r['pending'] for r in rows)),
                incoming_pending_mean=float(np.mean([r['incoming_pending'] for r in rows])),
                observed_q50=float(np.quantile(delay,.5)), observed_q90=float(np.quantile(delay,.9)),
                observed_q99=float(np.quantile(delay,.99)))


def stratified(a, b, key):
    """Exact common-support standardization; descriptive, not causal adjustment.

    w_s=min(N_early,s,N_late,s) is shared request-exposure mass. Individual
    stratum means use sum(observed residence)/sum(arrivals), including risk.
    The symmetric decomposition uses phase-specific request weights within
    common support: early-late = within + composition, with no residual.
    """
    groups = [{}, {}]
    for group, rows in zip(groups, (a,b), strict=True):
        for row in rows:
            group.setdefault(key(row), []).append(row)
    common = set(groups[0]) & set(groups[1])
    result = dict(early_n=len(a), late_n=len(b), early_strata=len(groups[0]),
                  late_strata=len(groups[1]), common_strata=len(common),
                  raw_early=summary(a), raw_late=summary(b))
    if not common:
        result['identified'] = False
        return result, []
    matched = [[r for k in common for r in group[k]] for group in groups]
    stat = [[summary(group[k]) for k in sorted(common)] for group in groups]
    exposure = np.array([[r['arrivals'] for r in phase] for phase in stat], dtype=float)
    mu = np.array([[r['weighted_observed_s'] for r in phase] for phase in stat])
    q = exposure.min(0); overlap_exposure = float(q.sum()); q /= q.sum()
    p = exposure / exposure.sum(1, keepdims=True)
    within = float((.5*(p[0]+p[1])*(mu[0]-mu[1])).sum())
    composition = float((.5*(mu[0]+mu[1])*(p[0]-p[1])).sum())
    common_delta = float((p[0]*mu[0]).sum()-(p[1]*mu[1]).sum())
    assert np.isclose(within+composition, common_delta, atol=1e-8, rtol=1e-10)
    common_metrics = [summary(r) for r in matched]
    standardized = [float((q*x).sum()) for x in mu]
    result.update(identified=True, early_common=common_metrics[0], late_common=common_metrics[1],
                  early_retained_fraction=len(matched[0])/len(a), late_retained_fraction=len(matched[1])/len(b),
                  early_exposure_overlap=overlap_exposure/sum(r['arrivals'] for r in a),
                  late_exposure_overlap=overlap_exposure/sum(r['arrivals'] for r in b),
                  effective_overlap_strata=float(1./(q*q).sum()),
                  standardized_early_s=standardized[0], standardized_late_s=standardized[1],
                  standardized_improvement_s=standardized[0]-standardized[1],
                  common_improvement_s=common_delta, within_component_s=within,
                  composition_component_s=composition,
                  sign_reversal=bool(common_delta*(standardized[0]-standardized[1])<0))
    # Risk/reward/low are standardized by decision overlap, not request exposure.
    nd = np.array([[r['n'] for r in phase] for phase in stat], dtype=float)
    qd = nd.min(0); qd /= qd.sum()
    for metric in ('reward','risk','severe','low'):
        result['standardized_'+metric] = [float(sum(qd[j]*r[metric] for j,r in enumerate(phase))) for phase in stat]
    detail = [dict(stratum=str(k), early_n=stat[0][j]['n'],late_n=stat[1][j]['n'],
                   early_arrivals=int(exposure[0,j]),late_arrivals=int(exposure[1,j]),
                   early_s=float(mu[0,j]),late_s=float(mu[1,j]),overlap_weight=float(q[j]))
              for j,k in enumerate(sorted(common))]
    return result, detail


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    members = {}
    with zipfile.ZipFile(ZIP150) as archive:
        assert archive.testzip() is None

        def read(suffix):
            names = [name for name in archive.namelist() if name.endswith('/'+suffix)]
            assert len(names)==1, suffix
            data = archive.read(names[0])
            members[names[0]] = dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            return json.loads(data)

        status = read('status.json')
        assert status['state']=='done'
        seeds = status['config']['seeds']
        decisions, per_update, blocks, phases, stages, dev, acceptance = [], [], [], [], [], [], []
        evaluation_summary=[]
        reward_errors = []
        for seed in seeds:
            incoming, episode_period = {}, {}
            for update in range(1,257):
                doc=read(f'{seed}-train-{update:04}.json')
                current=[]
                for step in doc['transitions']:
                    for lane,r in enumerate(step):
                        packed=bytes.fromhex(r['packed'])
                        copies=[int.from_bytes(packed[j:j+4],'big').bit_count() for j in range(0,88,4)]
                        assert len(packed)==88 and copies==r['copies'] and min(copies)>=1
                        assert r['terminal']==bool(r['risk'] or r['settled'])
                        prior=episode_period.get(lane)
                        assert (prior is None and r['period']==1) or (prior is not None and prior==(r['seed'],r['period']-1))
                        expected=0. if r['risk'] else 1./(1.+r['delta']/880200.)
                        reward_errors.append(abs(r['reward']-expected))
                        assert abs(r['reward']-expected)<1e-7
                        d=dict(model_seed=seed,update=update,scenario=r['seed'],lane=lane,period=r['period'],
                               arrivals=r['arrivals'],delta=r['delta'],reward=r['reward'],risk=int(r['risk']),
                               settled=int(r['settled']),pending=r['pending'],incoming_pending=incoming.get(lane,0),
                               K=sum(copies),singles=copies.count(1),observed_s=r['delta']/r['arrivals'],
                               low=int(not r['risk'] and r['delta']<r['arrivals']),
                               severe=int(r['risk'] or r['delta']>=10*r['arrivals']),copies=copies)
                        current.append(d); decisions.append(d)
                        incoming[lane]=0 if r['terminal'] else r['pending']
                        episode_period[lane]=None if r['terminal'] else (r['seed'],r['period'])
                m=summary(current)
                for observed,claimed in ((m['residence_s'],doc['metrics']['residence_s']),
                                         (m['arrivals'],doc['metrics']['arrivals']),
                                         (m['K'],doc['metrics']['copies']),
                                         (m['reward'],doc['metrics']['reward']),
                                         (m['risk']*m['n'],doc['metrics']['risk'])):
                    assert np.isclose(observed,claimed,rtol=1e-6,atol=1e-7),(seed,update,observed,claimed)
                per_update.append(dict(model_seed=seed,update=update,**m))
            own=[r for r in decisions if r['model_seed']==seed]
            assert len(own)==8192
            for first in range(1,257,16):
                rows=[r for r in own if first<=r['update']<first+16]
                for subset,select in (('all',rows),('cold',[r for r in rows if r['period']==1])):
                    blocks.append(dict(model_seed=seed,first=first,last=first+15,subset=subset,**summary(select)))
            for first,last in PHASES:
                rows=[r for r in own if first<=r['update']<=last]
                for subset,select in (('all',rows),('cold',[r for r in rows if r['period']==1]),('warm',[r for r in rows if r['period']>1])):
                    phases.append(dict(model_seed=seed,first=first,last=last,subset=subset,**summary(select)))
                counts=np.array([r['copies'] for r in rows])
                for i in range(22):
                    stages.append(dict(model_seed=seed,first=first,last=last,stage=i,
                                       mean=float(counts[:,i].mean()),p_one=float((counts[:,i]==1).mean()),
                                       q10=float(np.quantile(counts[:,i],.1)),median=float(np.median(counts[:,i])),
                                       q90=float(np.quantile(counts[:,i],.9))))
            dev_updates=sorted(int(re.search(r'-dev-(\d+)\.json$',name)[1]) for name in archive.namelist()
                               if re.search(fr'/{seed}-dev-\d+\.json$',name))
            for kind,updates in (('dev',dev_updates),('holdout',[0,256])):
                for update in updates:
                    doc=read(f'{seed}-{kind}-{update:04}.json')
                    records=[]
                    for r in doc['rows']:
                        last=r['steps'][-1]
                        assert np.isclose(r['area'],last['report']['delay']+last['report']['age'])
                        assert r['pending']==last['report']['pending']
                        if r['status']=='settled':
                            assert r['pending']==0 and last['report']['done']
                            assert np.isclose(r['delay'],r['area']/r['arrivals'])
                        first=r['steps'][0]['report']
                        row=dict(model_seed=seed,kind=kind,update=update,scenario=r['seed'],status=r['status'],
                                 arrivals=r['arrivals'],area=r['area'],observed_s=r['area']/r['arrivals'],
                                 settled_delay=r['delay'] if r['status']=='settled' else None,
                                 risk=int(r['failed']),severe=int(r['severe']),pending=r['pending'],seconds=r['seconds'],
                                 first_arrivals=first['arrived'],first_area=first['delay']+first['age'])
                        records.append(row)
                    target=dev if kind=='dev' else acceptance
                    target.extend(records)
                    complete=[r for r in records if not r['risk']]
                    evaluation_summary.append(dict(model_seed=seed,kind=kind,update=update,n=len(records),
                        risk=sum(r['risk'] for r in records),severe=sum(r['severe'] for r in records),
                        complete_observations=len(complete),
                        under_one=sum(not r['risk'] and r['observed_s']<1 for r in records),
                        all_observed_s=sum(r['area'] for r in records)/sum(r['arrivals'] for r in records),
                        complete_only_s=sum(r['area'] for r in complete)/sum(r['arrivals'] for r in complete) if complete else None,
                        first_cold_observed_s=sum(r['first_area'] for r in records)/sum(r['first_arrivals'] for r in records),
                        archived_weighted_s=doc['metrics'].get('weighted_s'),
                        mean_pending=float(np.mean([r['pending'] for r in records]))))
        manifest=dict(archive=str(ZIP150.relative_to(ROOT)),archive_sha256=hashlib.sha256(ZIP150.read_bytes()).hexdigest(),
                      archive_crc_ok=True,archive_members=len(archive.namelist()),run_commit=status['version']['commit'],
                      engine=status['version'].get('engine'),config=status['config'],read_members=members,
                      updates_per_seed=256,decisions_per_seed=8192,max_reward_error=max(reward_errors),
                      physical_calls=0,weight_loads=0,training_updates=0)
    csv_write(OUT/'decisions150.csv',[{k:json.dumps(v) if k=='copies' else v for k,v in r.items()} for r in decisions])
    for name,rows in (('updates150',per_update),('blocks150',blocks),('phases150',phases),('stage_counts150',stages),
                      ('development150',dev),('acceptance150',acceptance),('evaluation_summary150',evaluation_summary)):
        csv_write(OUT/(name+'.csv'),rows)
    comparisons, details = [], []
    keys={'K':lambda r:r['K'], 'K_singletons':lambda r:(r['K'],r['singles']),
          'K_singletons_period':lambda r:(r['K'],r['singles'],1 if r['period']==1 else (2 if r['period']<=4 else 3)),
          'K5_singletons':lambda r:(r['K']//5,r['singles']),
          'exact_22_counts':lambda r:tuple(r['copies'])}
    for seed in seeds:
        for bounds in ((1,64,193,256),(65,128,193,256),(129,192,193,256)):
            for subset in ('all','cold','warm'):
                rows=[r for r in decisions if r['model_seed']==seed and (subset=='all' or (r['period']==1)==(subset=='cold'))]
                a=[r for r in rows if bounds[0]<=r['update']<=bounds[1]]
                b=[r for r in rows if bounds[2]<=r['update']<=bounds[3]]
                for name,key in keys.items():
                    result,table=stratified(a,b,key)
                    label=dict(model_seed=seed,early=f'{bounds[0]}-{bounds[1]}',late=f'{bounds[2]}-{bounds[3]}',subset=subset,stratification=name)
                    comparisons.append(label|result)
                    details.extend(label|r for r in table)
    dump(OUT/'matching150.json',comparisons)
    csv_write(OUT/'matching_strata150.csv',details)
    # This file transcribes only text labels, never digitizes unlabelled points.
    image154=ROOT/'runs/results/REBUILD154/updates-001-155.png'
    labels154=dict(source=str(image154.relative_to(ROOT)),sha256=hashlib.sha256(image154.read_bytes()).hexdigest(),
                   evidence='image_labels_only_no_raw_records',combined_initializations=2,decisions_displayed=9616,
                   usual_block_updates=16,last_block=[145,155],last_reward=.278,last_mean_copies=97.3,
                   last_singletons_only_one_internal_option=5.45,last_singletons_multiple_internal_options=.19,
                   last_completed_window_under_one_fraction=.378,last_risk_fraction=.089,
                   ratio_of_rounded_labels=5.45/(5.45+.19),raw_training_missing=True,raw_dev_missing=True,
                   note='No reconstructed intermediate series; internal options are not all physical feasible nodes.')
    dump(OUT/'image154_labels.json',labels154)
    dump(OUT/'manifest.json',manifest)
    plot(blocks,per_update,dev,acceptance,stages,comparisons,seeds)
    output=dict(manifest={k:v for k,v in manifest.items() if k!='read_members'},phases=phases,
                matching=[r for r in comparisons if r['early']=='1-64' and r['stratification'] in ('K_singletons','exact_22_counts')],
                evaluation_summary=evaluation_summary,
                final_acceptance=[r for r in acceptance if r['update']==256],image154=labels154)
    dump(OUT/'summary.json',output)
    print(json.dumps(dict(output=str(OUT),decisions=len(decisions),matching_comparisons=len(comparisons),
                          final_risk=sum(r['risk'] for r in acceptance if r['update']==256)),ensure_ascii=False))


def plot(blocks,updates,dev,acceptance,stages,comparisons,seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#007f8b','#dc6b28']
    fig,axes=plt.subplots(4,2,figsize=(14,15),constrained_layout=True)
    panels=[('reward','Mean immediate reward',False),('weighted_observed_s','Observed residence / arrivals (s)',True),
            ('K','Total replicas: mean and 10-90% interval',False),('singles','Mean singleton stages',False),
            ('risk','Protective stop fraction per decision',False),('low','Complete period and observed < 1 s',False),
            ('cold_share','Cold-start share of training decisions',False),('pending_mean','Mean unfinished requests at boundary',True)]
    for ax,(metric,title,log) in zip(axes.flat,panels,strict=True):
        for seed,color in zip(seeds,colors,strict=True):
            raw=[r for r in updates if r['model_seed']==seed]
            b=[r for r in blocks if r['model_seed']==seed and r['subset']=='all']
            x=[r['last'] for r in b]
            ax.plot([r['update'] for r in raw],[r[metric] for r in raw],color=color,alpha=.15,lw=.6)
            ax.plot(x,[r[metric] for r in b],color=color,lw=2,label=str(seed))
            if metric=='K':
                ax.fill_between(x,[r['K_q10'] for r in b],[r['K_q90'] for r in b],color=color,alpha=.1)
            if metric=='weighted_observed_s':
                cold=[r for r in blocks if r['model_seed']==seed and r['subset']=='cold' and r['n']]
                ax.plot([r['last'] for r in cold],[r[metric] for r in cold],color=color,ls='--',lw=1.2,label=f'{seed} cold only')
        ax.set_title(title); ax.set_xlabel('Training update'); ax.grid(alpha=.18)
        if log: ax.set_yscale('log')
        if metric in ('risk','low','cold_share'): ax.set_ylim(0,1)
    axes[0,0].legend(); axes[0,1].legend(fontsize=8)
    fig.suptitle('REBUILD150: both fresh runs, all 256 updates\nThin: each update; thick: fixed nonoverlapping 16-update blocks. All failures retained.',fontsize=15)
    fig.savefig(OUT/'training150.png',dpi=170); fig.savefig(OUT/'training150.pdf'); plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for seed,color in zip(seeds,colors,strict=True):
        x=sorted({r['update'] for r in dev if r['model_seed']==seed})
        groups=[[r for r in dev if r['model_seed']==seed and r['update']==u] for u in x]
        axes[0,0].plot(x,[sum(r['area'] for r in g)/sum(r['arrivals'] for r in g) for g in groups],'-o',c=color,label=str(seed))
        axes[0,1].plot(x,[sum(r['first_area'] for r in g)/sum(r['first_arrivals'] for r in g) for g in groups],'-o',c=color,label=str(seed))
        axes[1,0].plot(x,[sum(r['risk'] for r in g)/len(g) for g in groups],'-o',c=color,label=f'{seed} risk')
        axes[1,0].plot(x,[sum(not r['risk'] and r['observed_s']<1 for r in g)/len(g) for g in groups],'--',c=color,label=f'{seed} full-window aggregate <1 s')
        records=[r for r in acceptance if r['model_seed']==seed and r['update']==256]
        positions=np.arange(8)+(0 if seed==seeds[0] else .32)
        for pos,r in zip(positions,records,strict=True):
            axes[1,1].scatter(pos,r['observed_s'],color=color,marker='x' if r['risk'] else 'o',s=60)
    axes[0,0].set_title('Fixed development: all observed 4-period exposure')
    axes[0,1].set_title('Same development scenarios: first cold period only')
    for ax in axes[0]: ax.set_yscale('log'); ax.set_ylabel('Observed residence / arrivals (s)'); ax.set_xlabel('Update'); ax.legend()
    axes[1,0].set_title('Development denominators: 8 scenarios per run'); axes[1,0].set_ylim(-.03,1.03); axes[1,0].legend(fontsize=8)
    axes[1,1].set_title('Final two-week acceptance: x = risk; o = settled')
    axes[1,1].set_yscale('log'); axes[1,1].set_ylabel('Observed area / arrivals (s)'); axes[1,1].set_xlabel('8 shared held-out scenarios (2 models)')
    for ax in axes.flat: ax.grid(alpha=.18)
    fig.suptitle('REBUILD150: short-window improvement does not establish reliability\n13/16 final trajectories stopped; only 3 settled means are true completed cohort E2E means.',fontsize=14)
    fig.savefig(OUT/'development_acceptance150.png',dpi=170); fig.savefig(OUT/'development_acceptance150.pdf'); plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(14,7),constrained_layout=True)
    for col,seed in enumerate(seeds):
        for row,(metric,title) in enumerate((('mean','Mean replicas'),('p_one','Singleton probability'))):
            grid=np.array([[r[metric] for r in stages if r['model_seed']==seed and r['first']==a] for a,_ in PHASES])
            image=axes[row,col].imshow(grid,aspect='auto',vmin=0,vmax=1 if metric=='p_one' else 5,cmap='viridis')
            axes[row,col].set_title(f'{seed}: {title}'); axes[row,col].set_xticks(range(22),range(22)); axes[row,col].set_xlabel('Stage (zero based)')
            axes[row,col].set_yticks(range(4),[f'{a}-{b}' for a,b in PHASES]); fig.colorbar(image,ax=axes[row,col],shrink=.8)
    fig.suptitle('REBUILD150: quantity distribution by stage and training phase')
    fig.savefig(OUT/'stage_distribution150.png',dpi=170); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,subset in zip(axes,('all','cold'),strict=True):
        labels=[]
        for n,(seed,color) in enumerate(zip(seeds,colors,strict=True)):
            r=next(r for r in comparisons if r['model_seed']==seed and r['subset']==subset and r['early']=='1-64' and r['stratification']=='K_singletons')
            values=[r['raw_early']['weighted_observed_s']-r['raw_late']['weighted_observed_s'],
                    r.get('common_improvement_s',np.nan),r.get('standardized_improvement_s',np.nan)]
            ax.bar(np.arange(3)+n*.35,values,width=.32,color=color,label=str(seed))
            labels.append(f"{seed}: retained {r.get('early_retained_fraction',0):.1%}/{r.get('late_retained_fraction',0):.1%}")
        ax.set_xticks(np.arange(3)+.175,['Raw phases','Common support','Same K + singles weights'])
        ax.axhline(0,c='black',lw=.6); ax.set_ylabel('Early minus late observed seconds'); ax.grid(axis='y',alpha=.18)
        ax.set_title(subset+' decisions\n'+'\n'.join(labels),fontsize=10); ax.legend()
    fig.suptitle('Descriptive quantity standardization: updates 1-64 vs 193-256\nResidual changes do NOT identify a causal location-learning contribution.',fontsize=14)
    fig.savefig(OUT/'matching150.png',dpi=170); fig.savefig(OUT/'matching150.pdf'); plt.close(fig)


if __name__=='__main__':
    main()
