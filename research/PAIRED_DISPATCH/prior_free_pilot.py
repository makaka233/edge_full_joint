"""Measure the registered prior-free deployment pilot against the original cold-scheduler D/S training."""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path

from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST import evaluate as frozen
from scripts.prepare_joint_inputs import prepare

PROTOCOL=json.loads(Path(__file__).with_name('prior_free_pilot_protocol.json').read_text())
SEEDS=PROTOCOL['seeds']; POINTS=PROTOCOL['gs']
METRICS=('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal','worst_reward')

def cases(h):return {str(i):(s,i,h) for s,i in PROTOCOL['known_fixed_demands']}
def read(p):return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def save(p,x):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,x[0]);w.writeheader();w.writerows(x)

@dataclass(frozen=True)
class Job(frozen.Job):
    horizon: int
    @property
    def checkpoint(self):return self.root/'snapshots'/str(self.seed)/f'{self.gs}.pt'


def jobs(a,arm):
    result=[]
    for h in (16,168):
        out=(a.root if arm=='prior_free' else a.controls)/f'frozen_{h}'
        for g in (POINTS if h==16 else (64,)):
            for s in SEEDS:
                model=a.root if arm=='prior_free' else (a.onset if g!=64 else a.native)
                result.extend(Job(model,out,arm,s,g,c,h) for c in cases(h))
        if arm=='native':
            result.extend(Job(a.onset if h==16 else a.native,out,'cap10.5',SEEDS[0],0,c,h) for c in cases(h))
    return result


def check(job,state):
    if (state.get('kind'),state.get('seed'),state.get('checkpoint_gs'))!=('frozen_snapshot',job.seed,job.gs):
        raise ValueError(f'Wrong checkpoint {job.folder}')
    spec=state['state']['d_architecture'];scheduler=state['state']['s']['outcome_ranker']
    if not scheduler.get('cold_start') or scheduler.get('cold_sampling')!='resident-count':raise ValueError('Original cold S was not retained')
    meta=read(job.checkpoint.with_suffix('.json'))
    if meta['arm']!=('prior-free-matrix' if job.arm=='prior_free' else 'direct-matrix'):raise ValueError(f'Wrong D backend {job.checkpoint}')
    if job.arm=='prior_free' and 'initial_active_probability' not in spec:raise ValueError('Missing prior-free D propensity')


def evaluate(j):
    j.output.mkdir(exist_ok=True,parents=True)
    frozen.evaluate(j,cases=cases(j.horizon),restore_candidate=lambda path:restored(path)[0],show_reward=False)


def controls(a):
    ready=jobs(a,'native');todo=[]
    for j in ready:
        j.output.mkdir(parents=True,exist_ok=True)
        if (j.folder/'summary.json').exists():continue
        archive=a.onset/'frozen' if j.horizon==16 else a.reference_frozen
        source=replace(j,output=archive)
        if (source.folder/'summary.json').exists():
            x=read(source.folder/'summary.json')
            if x['weights']!=frozen.checksum(j.checkpoint) or x['periods']!=j.horizon:raise ValueError('Archived weights or horizon differ')
            shutil.copytree(source.folder,j.folder)
        else:todo.append(j)
    if todo:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=frozen._worker_init) as pool:list(pool.map(evaluate,todo))
    for h in (16,168):
        r=frozen.verify([j for j in ready if j.horizon==h],cases=cases(h),validate_snapshot=check)
        write(a.controls/f'verification_{h}.json',r)


def train(a):
    def seed_run(s):
        cmd=[sys.executable,'-u','-m','research.DST_ZERO_FRONTIER.train','--arm','prior-free-matrix','--scheduler','cold-outcome-ranker',
             '--windows','64','--root',str(a.root),'--seed',str(s),'--initial-active-probability',str(a.probability),'--snapshots',*[str(g) for g in POINTS]]
        with (a.root/f'train_{s}.log').open('x') as stream:subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(seed_run,SEEDS))


def run_frozen(a):
    todo=[j for j in jobs(a,'prior_free') if not (j.folder/'summary.json').is_file()];pending={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=frozen._worker_init) as pool:
        while todo or pending:
            for j in list(todo):
                if len(pending)>=a.workers:break
                if j.checkpoint.with_suffix('.json').is_file():
                    pending[pool.submit(evaluate,j)]=j;todo.remove(j)
            if pending:
                done,_=wait(pending,timeout=3,return_when=FIRST_COMPLETED)
                for f in done:
                    j=pending.pop(f);f.result();print('Frozen',j.horizon,j.seed,j.gs,j.case,flush=True)
            elif todo:
                if not a.follow:raise FileNotFoundError(todo[0].checkpoint)
                for j in todo:
                    stop=a.root/'training'/'workers'/'paired'/str(j.seed)/'stop.json'
                    if stop.exists():raise RuntimeError(f'Unreached checkpoints after {stop}')
                time.sleep(3)


def training_rows(base,arm):
    rows=[]
    for seed in SEEDS:
        folder=base/'training'/'episodes'/'paired'/str(seed)/'training'
        for file in sorted(folder.glob('*.json')):
            rec=read(file)
            if rec['meta']['training_start']>=64:continue
            for r in rec['rows']:
                rows.append(dict(arm=arm,seed=seed,case=rec['meta']['case_id'],gs=r['training_gs'],period=r['period'],
                    requests=r['requests'],reward=r['raw_reward'],mean_ms=r['penalized_e2e_ms'],holding=r['holding_cost'],
                    switch=r['switch_or_initial_cost'],severe=int(r['raw_reward']<=-20),censored=r['censored'],dropped=r['dropped'],backlog=r['backlog_out']))
    return sorted(rows,key=lambda r:(r['seed'],r['gs']))


def figures(output,records,windows,probability):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from statistics import mean
    font=next((f.name for f in font_manager.fontManager.ttflist if f.name.startswith('Noto Sans CJK')),None)
    if font:plt.rcParams['font.family']=font
    def lang(en,zh):return zh if font else en
    colors={'native':'#34628c','prior_free':'#b84b2c'}
    labels={'native':lang('Original D','原生 D'),'prior_free':lang(f'Prior-free D (p={probability})',f'去先验 D（p={probability}）')}
    fig,axes=plt.subplots(2,2,figsize=(10,6.7),sharex=True)
    for j,case in enumerate(cases(16)):
        data=[r for r in records if r['horizon']==16 and r['case']==case]
        for i,(metric,unit) in enumerate((('reward',lang('Mean raw reward','平均原始 Reward')),
                                          ('mean_ms',lang('Penalized E2E (ms)','惩罚时延（ms）')))):
            ax=axes[i,j]
            for arm,color in colors.items():
                model=[r for r in data if r['arm']==arm]
                for seed in SEEDS:
                    single=sorted([r for r in model if r['seed']==seed],key=lambda r:r['gs'])
                    ax.plot([r['gs'] for r in single],[r[metric] for r in single],color=color,lw=.75,alpha=.35)
                averages=[mean(r[metric] for r in model if r['gs']==g) for g in POINTS]
                ax.plot(POINTS,averages,color=color,marker='o',ms=3.5,lw=1.8,label=labels[arm])
            rule=next(r for r in data if r['arm']=='cap10.5')
            ax.axhline(rule[metric],color='.35',ls=':',label=lang('Fixed physical rule','固定物理策略'))
            ax.set_ylabel(unit);ax.set_xticks(POINTS);ax.grid(axis='y',alpha=.22)
            if not i:ax.set_title(f'{lang("Demand","需求")} {case}')
            else:ax.set_xlabel(lang('Training GS','训练 GS'))
    fig.suptitle(lang('Frozen policies on the same 16 windows · thin lines show individual model seeds',
                     '冻结策略，同一批 16 个请求窗口   |   细线为各训练种子'))
    handles,leg=axes[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(output/'fixed_16_curves.png',dpi=155);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for ax,seed in zip(axes,SEEDS):
        for arm,color in colors.items():
            series=[r for r in windows if r['arm']==arm and r['seed']==seed]
            ax.plot([r['gs'] for r in series],[r['reward'] for r in series],lw=1.1,color=color,label=labels[arm])
        ax.grid(axis='y',alpha=.22);ax.set_title(f'{lang("Model seed","模型种子")} {seed}')
        ax.set_ylabel(lang('Raw window reward','逐窗原始 Reward'))
    axes[-1].set_xlabel(lang('Training GS','训练 GS'))
    handles,leg=axes[0].get_legend_handles_labels();fig.legend(handles,leg,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(output/'raw_training_reward.png',dpi=155);plt.close(fig)


def report(a):
    import torch
    plan=jobs(a,'prior_free')+jobs(a,'native');out=a.root/'report';out.mkdir(exist_ok=True)
    receipt={};outputs=[];contrasts=[];counts=[]
    for h in (16,168):
        rr=[j for j in plan if j.horizon==h]
        receipt[str(h)]=frozen.verify(rr,cases=cases(h),validate_snapshot=check)
        for j in rr:outputs.append(dict(horizon=h,**read(j.folder/'summary.json')))
    for r in outputs:
        if r['arm']!='prior_free':continue
        b=next(b for b in outputs if (b['arm'],b['horizon'],b['seed'],b['gs'],b['case'])==('native',r['horizon'],r['seed'],r['gs'],r['case']))
        contrasts.append(dict(horizon=r['horizon'],seed=r['seed'],gs=r['gs'],case=r['case'],**{k:r[k]-b[k] for k in METRICS}))
    raw=training_rows(a.root,'prior_free');old=training_rows(a.native,'native');pairs=[]
    for l,r in zip(raw,old,strict=True):
        if tuple(l[k] for k in ('seed','gs','case','period','requests'))!=tuple(r[k] for k in ('seed','gs','case','period','requests')):
            raise ValueError('Physical training demand or main clock mismatch')
        pairs.append(dict(seed=l['seed'],gs=l['gs'],case=l['case'],**{k:l[k]-r[k] for k in ('reward','mean_ms','severe','censored','dropped','holding','switch','backlog')}))
    if len(pairs)!=128:raise ValueError('Incomplete paired 64-GS pilot')
    risk=[]
    for seed in SEEDS:
        for arm,rr in [('prior_free',raw),('native',old)]:
            g=[r for r in rr if r['seed']==seed];costs=sorted(r['reward'] for r in g);tail=costs[:math.ceil(len(g)*.1)]
            risk.append(dict(arm=arm,seed=seed,windows=len(g),severe=sum(r['severe'] for r in g),worst_reward=costs[0],
                worst_gs=min(g,key=lambda r:r['reward'])['gs'],mean_worst_decile=sum(tail)/len(tail),
                total_censored=sum(r['censored'] for r in g),total_dropped=sum(r['dropped'] for r in g),peak_backlog=max(r['backlog'] for r in g)))
        for gs in POINTS:
            for arm,source in [('prior_free',a.root),('native',a.onset if gs!=64 else a.native)]:
                folder=source/'snapshots'/str(seed);meta=read(folder/f'{gs}.json')
                model=torch.load(folder/f'{gs}.pt',map_location='cpu',weights_only=False)['state'];arch=model['d_architecture'];s=model['s']
                if arm=='prior_free' and not math.isclose(arch['initial_active_probability'],a.probability):raise ValueError('Wrong initialization propensity')
                worker=(a.root if arm=='prior_free' else a.native)/'training'/'workers'/'paired'/str(seed)
                fit_file=worker/'online_deployment.jsonl'
                fits=[json.loads(line) for line in fit_file.read_text().splitlines()] if fit_file.exists() else []
                fits=[f for f in fits if f.get('cycle')==-1 and f['gs']<=gs]
                if arm=='prior_free' and fits:raise ValueError('Unexpected engineered D auxiliary fits in the prior-free arm')
                raw_fit_file=worker/'return_deployment_updates.jsonl'
                raw_fits=[json.loads(l) for l in raw_fit_file.read_text().splitlines()] if raw_fit_file.exists() else []
                raw_fits=[f for f in raw_fits if f['cycle']==-1 and f['gs']<=gs]
                if raw_fits and not meta.get('return_only_credit'):
                    raise ValueError('Return-only auxiliary updates absent from checkpoint registration')
                counts.append(dict(arm=arm,seed=seed,gs=gs,architecture=arch['kind'],d_checkpoint_hash=meta['hashes']['D'],
                   scheduler_groups=s['groups_measured'],scheduler_actions_measured=s['actions_measured'],
                   engineered_D_refits=len(fits),return_only_D_refits=len(raw_fits),
                   extra_D_physical_windows=sum(f['auxiliary_physical_windows'] for f in fits+raw_fits),
                   nominal_initial_probability=arch.get('initial_active_probability'),**meta['counts']))
    save(out/'training_windows.csv',raw+old);save(out/'training_paired_differences.csv',pairs)
    save(out/'matched_frozen_differences.csv',contrasts);save(out/'frozen.csv',outputs);save(out/'safety.csv',risk);save(out/'software_counts.csv',counts)
    figures(out,outputs,raw+old,a.probability)
    write(out/'verification.json',receipt);print('Verified',len(raw),'candidate training windows and',len(contrasts),'candidate frozen runs',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('controls','train','evaluate','report','all'),default='all')
    p.add_argument('--root',required=True,type=Path);p.add_argument('--native',type=Path,default=Path('/tmp/factual_dst/native'))
    p.add_argument('--reference-frozen',type=Path,default=Path('/tmp/factual_dst/frozen'))
    p.add_argument('--onset',type=Path,default=Path('/tmp/paired_dispatch/onset/cold'))
    p.add_argument('--controls',type=Path,default=Path('/tmp/prior_free_d_controls'))
    p.add_argument('--workers',type=int,choices=(1,2),default=2);p.add_argument('--follow',action='store_true')
    p.add_argument('--probability',type=float,choices=(.25,.5),default=.5)
    a=p.parse_args();prepare();a.root=a.root.resolve();a.root.mkdir(parents=True,exist_ok=True);a.controls.mkdir(parents=True,exist_ok=True)
    reg=a.root/'registration.json'
    if reg.exists() and read(reg)!=PROTOCOL:raise ValueError('Different pilot protocol at this output')
    if not reg.exists():write(reg,PROTOCOL)
    treatment=a.root/'initialization_treatment.json';expected={'nominal_initial_active_probability':a.probability,'seeds':SEEDS,'gs':POINTS}
    if treatment.exists() and read(treatment)!=expected:raise ValueError('Output belongs to another propensity')
    if not treatment.exists():write(treatment,expected)
    if a.phase in ('all','controls'):controls(a)
    if a.phase in ('all','train'):train(a)
    if a.phase in ('all','evaluate'):run_frozen(a)
    if a.phase in ('all','report'):report(a)
