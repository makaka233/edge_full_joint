"""P31 controlled *training-only* antithetic physical return experiment.

No online candidate pool or surrogate delay cost: D's neural score tensor alone
produces each legal matrix; the native simulator settles real requests. All
training cases are H982/H983; held-out H986/H987 are used exactly once at end.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import outcome
from edge_joint import matched_service as native
from research.FRAMEWORK_CONTINUITY import joint
from research.D_LEARNED.policy import decode_scores
from phase25.dt.policy import configure as configure_dt
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase30.environment.profile import install_profile
from phase30.joint.run import FIXED_GUMBEL_SEED
from scripts import exp088_run as phy, exp115_parallel

BASE = Path(__file__).resolve().parents[1]  # unzipped P30 root at research dir
RESULT_COLS = ('period','requests','reward_raw','e2e_penalized','holding_cost','switch_cost','censored','drops','backlog_out','trace_sha256')


def probe(seed: int, case: int, n: int, learner, layout: np.ndarray) -> dict:
    """Execute all n requested windows and a trailing settlement window; deterministic paired traffic."""
    ck,e=world(key(case))
    cfg=replace(learner.cfg, freeze_ds=True)
    model=(cfg,learner.d,learner.s,learner.gate)
    sim=None;ctx=phy.context();previous=None;records=[]
    for p in range(1,n+2):
        e.w.t=24*(p-1)
        prep=dict(candidate=layout,demand=e.w.node_demand(),decode_seconds=0.,x=None,audit=None)
        sim,row,cohort=phy.step(e,sim,ctx,p,ck,model,prep,int(p==1),finalize=False)
        if records:phy.settle(e,records[-1],previous)
        if p<=n:records.append(row)
        previous=cohort
    requests=sum(r['requests'] for r in records)
    stats=dict(seed=seed,case=case,periods=n,replicas=int(layout.sum()),
               reward=float(np.mean([r['reward_raw'] for r in records])),
               e2e_ms=float(1000*sum(r['e2e_penalized']*r['requests'] for r in records)/max(requests,1)),
               holding=float(np.mean([r['holding_cost'] for r in records])),
               switching=float(np.mean([r['switch_cost'] for r in records])),
               requests=requests,censored=sum(r['censored'] for r in records),
               drops=sum(r['drops'] for r in records),max_backlog=max(r['backlog_out'] for r in records),
               fingerprints=[(int(r['requests']),r['trace_sha256']) for r in records],
               rows=[{c:r[c] for c in RESULT_COLS} for r in records])
    return stats


def prepare(seed: int, work: Path):
    native.install('multi');torch.set_num_threads(1)
    learner=joint.init(seed); outcome.configure(learner);configure_dt(learner)
    files=BASE/f'phase30/joint/raw/{seed}'
    begin=torch.load(files/'train0/checkpoint-0.pt',weights_only=True,map_location='cpu')
    mature=torch.load(files/'train1/checkpoint-168.pt',weights_only=True,map_location='cpu')
    learner.d.load_state_dict(begin['D'])
    learner.s.online.load_state_dict(mature['S'])
    learner.s.online.freeze()
    return learner


def run(seed:int,steps:int,windows:int, sigma:float,lr:float, output:Path):
    output.mkdir(parents=True,exist_ok=False)
    learner=prepare(seed,output)
    base_params={n:p.detach().clone() for n,p in learner.d.named_parameters()}
    # Stage A tests D's direct 896-cell learning control. Observation-dependent
    # weights stay exactly as at the random initialized checkpoint; no oracle labels.
    actor=learner.d.original
    for p in learner.d.parameters():p.requires_grad_(False)
    actor.cell_bias.requires_grad_(True)
    optimizer=torch.optim.Adam([actor.cell_bias],lr=lr)
    rng=np.random.default_rng(native.key(seed,'P31-antithetic'))
    training=[];evaluation=[]
    native_root=native.ROOT
    g=outcome.scheduler_module.request_gumbels
    def fixed_gumbels(k,*more):return g(FIXED_GUMBEL_SEED,*more)
    with TemporaryDirectory() as td,ExitStack() as stack:
        native.ROOT=Path(td)
        stack.enter_context(install_profile())
        stack.enter_context(patch.object(exp115_parallel,'plan_guard',lambda *_:nullcontext()))
        stack.enter_context(outcome.install(learner,train=False,out=output/'scheduler'))
        stack.enter_context(patch.object(outcome.scheduler_module,'request_gumbels',fixed_gumbels))
        def fixed_eval(case,tag):
            _,env=world(key(case))
            with torch.no_grad():layout=decode_scores(env,learner.d(env).numpy()).matrix
            val=probe(seed,case,windows,learner,layout)
            data={k:v for k,v in val.items() if k not in ('rows','fingerprints')}
            data['tag']=tag;data['phase']='calibration' if case in (982,983) else 'holdout'
            evaluation.append(data)
            (output/f'{tag}-{case}-windows.json').write_text(json.dumps(val['rows'],indent=2,allow_nan=False)+'\n')
            return data
        for case in (982,983,986,987):fixed_eval(case,'initial')
        for idx in range(steps):
            case=(982,983)[idx%2]
            ck,env=world(key(case))
            mean=learner.d(env).view(28,32)
            eps=torch.as_tensor(rng.normal(size=(28,32)),dtype=torch.float32)
            with torch.no_grad():
                plus=decode_scores(env,(mean+sigma*eps).numpy()).matrix
                minus=decode_scores(env,(mean-sigma*eps).numpy()).matrix
            plus_r=probe(seed,case,windows,learner,plus)
            minus_r=probe(seed,case,windows,learner,minus)
            assert plus_r['fingerprints']==minus_r['fingerprints'], 'paired demands differ'
            gain=plus_r['reward']-minus_r['reward']
            # Antithetic score-function estimator on actor *output*; true original
            # paid physical reward is the only objective. No precomputed placements.
            optimizer.zero_grad(set_to_none=True)
            loss=-(float(gain)/(2*sigma))*(mean*eps).sum()
            loss.backward()
            before=float(actor.cell_bias.grad.norm())
            torch.nn.utils.clip_grad_norm_([actor.cell_bias],1.0)
            optimizer.step()
            with torch.no_grad():
                actor.cell_bias.copy_(torch.minimum(torch.maximum(actor.cell_bias,base_params['original.cell_bias']-0.25),base_params['original.cell_bias']+0.25))
            entry=dict(step=idx+1,case=case,gain_reward=gain,plus_reward=plus_r['reward'],minus_reward=minus_r['reward'],plus_e2e=plus_r['e2e_ms'],minus_e2e=minus_r['e2e_ms'],plus_replicas=plus_r['replicas'],minus_replicas=minus_r['replicas'],raw_gradient=before,loss=float(loss.detach()),plus_censored=plus_r['censored'],minus_censored=minus_r['censored'],plus_drops=plus_r['drops'],minus_drops=minus_r['drops'])
            training.append(entry)
            for branch, value in [('plus',plus_r),('minus',minus_r)]:
                (output/f'train-{idx+1}-{case}-{branch}-windows.json').write_text(json.dumps(value['rows'],indent=2,allow_nan=False)+'\n')
            (output/'progress.json').write_text(json.dumps(training,indent=2)+'\n')
            print('TRAIN',seed,entry,flush=True)
            if (idx+1)%max(2,steps//2)==0:
                for c in (982,983):
                    v=fixed_eval(c,f'step{idx+1}')
                    print('CAL',seed,c,idx+1,v['reward'],v['e2e_ms'],v['replicas'],flush=True)
        for c in (986,987):
            # Only frozen actor after every training choice is fixed, no selecting
            # checkpoint/parameters using holdout demand.
            v=fixed_eval(c,'final')
            print('HOLDOUT',seed,c,v['reward'],v['e2e_ms'],v['replicas'],flush=True)
        for c in (986,987):
            ref=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
            value=probe(seed,c,windows,learner,ref)
            (output/f'static224-{c}-windows.json').write_text(json.dumps(value['rows'],indent=2,allow_nan=False)+'\n')
            evaluation.append({**{k:v for k,v in value.items() if k not in ('rows','fingerprints')},'tag':'static224','phase':'holdout'})
    native.ROOT=native_root
    torch.save(learner.d.state_dict(),output/'last_D_local.pt')
    report=dict(seed=seed,method='paired-physical-antithetic-score-gradient',sigma=sigma,lr=lr,steps=steps,windows=windows,training=training,evaluation=evaluation,baseline_source='P30 train0 checkpoint-0 D and train1 checkpoint-168 mature S; no changes to S, physics or reward',holdout_not_selected=True)
    (output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FINISHED',seed,output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261113);p.add_argument('--steps',type=int,default=6);p.add_argument('--windows',type=int,default=8);p.add_argument('--sigma',type=float,default=.25);p.add_argument('--lr',type=float,default=.012);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.seed,a.steps,a.windows,a.sigma,a.lr,a.out)
