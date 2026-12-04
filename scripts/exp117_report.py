"""Rebuild EXP117 figures, light evidence and protected-file verification."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from edge_joint import runtime as core
from edge_joint.experiment import BOUNDED_SEEDS


ROOT=Path('runs/results/EXP117')
COLORS={'control':'#4a596c','aligned':'#007676','smoke':'#7251a0'}


def seal():
    ROOT.mkdir(exist_ok=True)
    path=ROOT/'protected_before.json'
    if path.exists():
        print('Existing manifest SHA256',core.sha(path));return
    files=set()
    for name in ('EXP114','EXP115','comparison_evaluation','monolithic_service_comparison'):
        files.update(p for p in (ROOT.parent/name).rglob('*') if p.is_file())
    tracked=subprocess.check_output(['git','ls-files','-z','configs','comparison','edge_d/_engine',
                                     'edge_joint/timing_physics.py']).decode().split('\0')
    static=subprocess.check_output(['git','ls-tree','-r','--name-only','f5b77401',
            'comparison/static_placement','research/STATIC_PLACEMENT','runs/results/comparison_evaluation/static_placement/public']).decode().splitlines()
    files.update(p for p in (Path(n) for n in tracked+static if n) if p.is_file())
    for seed in (20261113,20261117):
        assert all(ROOT.parent/f'EXP115/multi/seed{seed}/models/{name}.pt' in files for name in ('best','last'))
    records={p.as_posix():dict(bytes=p.stat().st_size,sha256=core.sha(p)) for p in sorted(files)}
    with path.open('x',encoding='utf8') as stream:
        json.dump(dict(recorded_at=core.now().isoformat(),base='a2d5dbcc8535e2278bf8403bc6596b72dfe5a43d',files=records),stream,indent=1)


def protect():
    before=core.read(ROOT/'protected_before.json')
    checks={}
    for name,record in before['files'].items():
        file=Path(name)
        if not file.is_file():checks[name]='missing';continue
        with file.open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=record['sha256']:checks[name]='changed'
    result=dict(checked=len(before['files']),bytes=sum(x['bytes'] for x in before['files'].values()),
        before_sha256=core.sha(ROOT/'protected_before.json'),differences=checks,verified=not checks,at=core.now().isoformat())
    core.write(ROOT/'protection_after.json',result)
    assert not checks,checks


def compact_evidence():
    jobs={}
    for lane,seeds in (('smoke',(20261204,)),('control',BOUNDED_SEEDS),('aligned',BOUNDED_SEEDS)):
        for seed in seeds:
            work=ROOT/f'{lane}.{seed}'
            if not work.exists():continue
            job=dict(lane=lane,seed=seed,training=[],evaluations=[])
            for file in ('completion','stopped','progress','initialization','physical_budget'):
                if (work/f'{file}.json').exists():job[file]=core.read(work/f'{file}.json')
            if 'completion' in job:
                paths=[work/'models'/f'{name}.pt' for name in ('best','last')]
                job['checkpoints']={path.stem:dict(bytes=path.stat().st_size,sha256=core.sha(path)) for path in paths if path.is_file()}
                assert job['checkpoints']['last']['sha256']==job['completion']['model_sha256']
            timing_updates={}
            timing_log=work/'updates/T.bounded.jsonl'
            if timing_log.exists():
                with timing_log.open(encoding='utf8') as stream:
                    for row in map(json.loads,stream):timing_updates[row['period']]=row['update']
            for path in sorted((work/'compact').glob('*.json')):
                result=core.read(path);rows=result['rows'];metrics=result['metrics']
                name=path.stem
                if name.startswith(('DS.','T.')):
                    prior=sum(len(r['rows']) for r in job['training'])
                    updates=None
                    if name.startswith('DS.'):
                        updates=[dict(D=result['counts']['D']-int(i<len(rows)-1),
                                      S=r['s_boundary']['optimizer_steps_total'],T=0)
                                 for i,r in enumerate(rows)]
                    else:
                        previous=job['training'][-1]['updates']
                        updates=[dict(D=previous['D'],S=previous['S'],T=timing_updates.get(r['period'],r['T_updates_at_action'])) for r in rows]
                        if not result['complete_episode']:job['unsettled_final_timing_gs']=result['physical_next_period']-1
                    light=[]
                    for i,(row,counts) in enumerate(zip(rows,updates,strict=True),1):
                        light.append(dict(gs=prior+i,period=row['period'],reward=row['reward_raw'],requests=row['requests'],
                            censored=row['censored'],drops=row['drops'],p99=row['p99'],replicas=sum(row['active_replicas']),
                            holding=row['holding_cost'],switch=row['switch_cost'],pending=row['backlog_out'],
                            deployment=row['action'],changed=row['action']!='BOOTSTRAP' and row['active_matrix']!=row['old_matrix'],
                            true_completed=row.get('true_completed'),true_completed_sum=row.get('true_completed_sum'),
                            penalized_delay_sum=row['penalized_delay_sum'],updates=counts))
                    job['training'].append(dict(name=name,rows=light,updates=updates[-1],metrics=metrics,seconds=result['seconds'],
                                                request_identity=result.get('user_trace_hash'),case=result['case']['id']))
                else:
                    if 'training_gs' not in result:continue
                    episode=core.read(work/'episodes'/path.name)
                    complete=[r['finish']-r['arrival'] for r in episode['ledger'] if r['finish'] is not None
                              and r['arrival']<rows[-1]['end']]
                    metrics['completed_p95']=float(np.quantile(complete,.95)) if complete else None
                    job['evaluations'].append(dict(name=name,gs=result['training_gs'],split=result['evaluation_split'],
                        metrics=metrics,model_hashes=result['model_hashes'],request_identity=result['user_trace_hash'],
                        average_replicas=float(np.mean([sum(r['active_replicas']) for r in rows])),seconds=result['seconds'],
                        rows=[{k:r[k] for k in ('period','reward_raw','true_completed','true_completed_sum','requests',
                                             'censored','p99','holding_cost','switch_cost','action','backlog_out')}
                              for r in rows]))
            jobs[work.name]=job
            if 'completion' in job and lane!='smoke':
                assert sum(len(x['rows']) for x in job['training'])==200
                prefix=[r for r in job['evaluations'] if r['split']=='validation']
                assert len(prefix)==3 and max(r['metrics']['reward_sum'] for r in prefix)==job['completion']['best']['reward']
                assert len({r['request_identity'] for r in job['evaluations'] if r['split']=='holdout'})==1
    for seed in BOUNDED_SEEDS:
        a=jobs.get(f'aligned.{seed}');b=jobs.get(f'control.{seed}')
        if not a or not b:continue
        assert a['initialization']['hashes']==b['initialization']['hashes']
        for sa,sb in zip(a['training'],b['training']):
            assert (sa['case'],sa['request_identity'])==(sb['case'],sb['request_identity'])
            if sa['name'].startswith('DS.'):assert sa['rows']==sb['rows']
        aa={x['name']:x for x in a['evaluations']};bb={x['name']:x for x in b['evaluations']}
        for name in aa.keys() & bb.keys():
            assert aa[name]['request_identity']==bb[name]['request_identity']
            if aa[name]['gs']<=32:
                assert aa[name]['model_hashes']==bb[name]['model_hashes']
                assert aa[name]['metrics']['reward_sum']==bb[name]['metrics']['reward_sum']
    return jobs


def save(fig,name):
    fig.tight_layout();fig.savefig(ROOT/f'{name}.png',dpi=165);plt.close(fig)


def figures(jobs,history):
    formal={k:j for k,j in jobs.items() if j['lane']!='smoke'}
    fig,axes=plt.subplots(max(1,len(formal)),1,figsize=(10,2.65*max(1,len(formal))),squeeze=False)
    for ax,(job,z) in zip(axes[:,0],formal.items()):
        for episode in z['training']:
            rows=episode['rows'];ax.plot([r['gs'] for r in rows],[r['reward'] for r in rows],'.-',ms=2,lw=.65,color=COLORS[z['lane']])
        ax.set(title=job,ylabel='Raw reward');ax.grid(alpha=.22)
    axes[-1,0].set_xlabel('Training GS, independent episodes drawn separately')
    save(fig,'01_training_raw_reward')

    for metric,title,scale,name in [('reward_sum','Original reward sum',1,'02_holdout_reward'),
                                     ('task_e2e','Completed request weighted E2E (ms)',1000,'03_holdout_e2e')]:
        fig,axes=plt.subplots(1,2,figsize=(10,3.4),sharey=False)
        for ax,seed in zip(axes,BOUNDED_SEEDS):
            control=formal.get(f'control.{seed}',{}).get('evaluations',[])
            shared=[r for r in control if r['split']=='holdout' and r['gs']<200]
            for lane in ('control','aligned'):
                final=[r for r in formal.get(f'{lane}.{seed}',{}).get('evaluations',[]) if r['split']=='holdout' and r['gs']==200]
                points=sorted(shared+final,key=lambda r:r['gs']);points=[r for r in points if r['metrics'][metric] is not None]
                if points:ax.plot([r['gs'] for r in points],[r['metrics'][metric]*scale for r in points],'o-',label=lane,color=COLORS[lane])
            ax.set(title=str(seed),xlabel='Training GS',ylabel=title);ax.grid(alpha=.25)
            if shared:ax.legend(frameon=False)
        save(fig,name)

    finals={(j['seed'],j['lane']):r for j in formal.values() for r in j['evaluations'] if r['name']=='holdout.200'}
    fig,axes=plt.subplots(1,3,figsize=(11,3.4))
    for ax,(key,title,scale) in zip(axes,[('reward_sum','Raw reward',1),('task_e2e','Completed E2E (ms)',1000),('total','Total cost',1)]):
        for i,seed in enumerate(BOUNDED_SEEDS):
            for shift,lane in ((-.18,'control'),(.18,'aligned')):
                ev=finals.get((seed,lane));value=ev['metrics'][key] if ev else None
                if value is not None:ax.bar(i+shift,value*scale,.34,color=COLORS[lane],label=lane if i==0 else None)
        ax.set(title=title,xticks=range(2),xticklabels=BOUNDED_SEEDS);ax.grid(axis='y',alpha=.2)
    if finals:axes[1].legend(frameon=False,loc='upper left')
    save(fig,'04_same_condition_final')

    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for name,j in formal.items():
        for i,episode in enumerate(j['training']):
            rows=episode['rows'];x=[r['gs'] for r in rows]
            for ax,ys in zip(axes,([r['replicas'] for r in rows],[r['holding'] for r in rows],np.cumsum([r['changed'] for r in rows]))):
                ax.plot(x,ys,lw=.7,color=COLORS[j['lane']],alpha=.75,label=name if i==0 else None)
    for ax,y in zip(axes,('Replicas','Holding cost per GS','Changes per episode')):ax.set_ylabel(y);ax.grid(alpha=.2)
    if formal:axes[0].legend(frameon=False,ncol=2)
    axes[-1].set_xlabel('Training GS');save(fig,'05_deployment_cost_changes')

    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for i,z in enumerate(history):
        stats=z['scheduler'];x=i;seed=z['seed'];delta=(z['metrics']['proposed']['task_e2e']-z['metrics']['deterministic']['task_e2e'])*1000
        for offset,load in ((-.16,'low'),(.16,'high')):
            different,total=stats['by_load'][load];axes[0].bar(x+offset,100*different/total,.30,label=load if not i else None)
        axes[1].bar(x,delta,.5,color='#4a596c')
        path=ROOT/f'counterfactual.{seed}'/'result.json'
        if path.exists():
            a=core.read(path)['branches']; q=a['q_node'];w=a['work_node']
            for offset,key,label in ((-.16,'focus_seconds','Focal'),(.16,'peer_penalty_seconds','Peers')):
                axes[2].bar(x+offset,(w[key]-q[key])*1000,.30,label=label if not i else None)
    for ax,title in zip(axes,('S rank disagreements (%)','P1 minus P3 E2E (ms)','Forced work node minus Q (ms)')):
        ax.set(title=title,xticks=range(2),xticklabels=[z['seed'] for z in history]);ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False)
    if axes[2].containers:axes[2].legend(frameon=False)
    save(fig,'06_s_ranking')

    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for name,j in formal.items():
        rows=[r for episode in j['training'] for r in episode['rows']]
        for ax,agent in zip(axes,('D','S','T')):
            ax.step([0]+[r['gs'] for r in rows],[0]+[r['updates'][agent] for r in rows],where='post',color=COLORS[j['lane']],alpha=.8,label=name)
            ax.set(title=agent,xlabel='Training GS',ylabel='Optimizer updates');ax.grid(alpha=.2)
    if formal:axes[0].legend(frameon=False,fontsize=7)
    save(fig,'07_optimizer_updates')

    fig,panels=plt.subplots(3,2,figsize=(11,7),sharex='col')
    axes=panels[:,0]
    for name,j in formal.items():
        for i,episode in enumerate(j['training']):
            rows=episode['rows'];x=[r['gs'] for r in rows]
            for ax,ys in zip(axes,([r['p99']*1000 if r['p99'] is not None else np.nan for r in rows],
                                   [r['censored'] for r in rows],[int(r['reward']<=-20) for r in rows])):
                ax.plot(x,ys,lw=.75,color=COLORS[j['lane']],ls='-' if j['seed']==BOUNDED_SEEDS[0] else '--',
                        alpha=.78,label=name if i==0 else None)
    for ax,y in zip(axes,('Penalized P99 (ms)','Censored requests','Severe GS (raw reward ≤ -20)')):ax.set_ylabel(y);ax.grid(alpha=.2)
    if formal:axes[0].legend(frameon=False,ncol=2,fontsize=7,loc='upper center')
    axes[0].set_title('Physical training windows');axes[-1].set_xlabel('Training GS')
    for name,j in formal.items():
        evaluations=[r for r in j['evaluations'] if r['split']=='holdout']
        if j['lane']=='aligned':
            control=formal.get(f"control.{j['seed']}",{}).get('evaluations',[])
            evaluations=[r for r in control if r['split']=='holdout' and r['gs']<200]+evaluations
        for ax,k,scale in zip(panels[:,1],('p99','censored','severe'),(1000,1,1)):
            ax.plot([r['gs'] for r in evaluations],[r['metrics'][k]*scale for r in evaluations],
                    marker='s' if j['seed']==BOUNDED_SEEDS[0] else 'o',ls='-' if j['seed']==BOUNDED_SEEDS[0] else '--',
                    ms=4,color=COLORS[j['lane']],alpha=.8)
            ax.grid(alpha=.2)
    panels[0,1].set_title('Independent evaluation')
    panels[-1,1].set_xlabel('Training GS');save(fig,'08_p99_censor_severe')

    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for name,j in formal.items():
        for i,episode in enumerate(j['training']):
            rows=episode['rows'];x=[r['gs'] for r in rows]
            completed=[r['true_completed_sum']/r['true_completed']*1000 if r['true_completed'] else np.nan for r in rows]
            penalized=[r['penalized_delay_sum']/r['requests']*1000 if r['requests'] else np.nan for r in rows]
            for ax,ys in zip(axes,(completed,penalized,[r['holding']+r['switch'] for r in rows])):
                ax.plot(x,ys,lw=.75,color=COLORS[j['lane']],alpha=.8,label=name if not i else None)
    for ax,y in zip(axes,('Completed E2E (ms)','Penalized E2E (ms)','Holding + switch cost')):
        ax.set_ylabel(y);ax.grid(alpha=.2)
    if formal:axes[0].legend(frameon=False,ncol=2)
    axes[-1].set_xlabel('Training GS');save(fig,'09_training_e2e_and_total_cost')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--protect',action='store_true')
    mode.add_argument('--seal',action='store_true')
    args=parser.parse_args()
    if args.protect:protect()
    elif args.seal:seal()
    else:
        jobs=compact_evidence();history=core.read(ROOT/'historical_diagnostics.json')
        core.write(ROOT/'lightweight_evidence.json',jobs)
        figures(jobs,history)
