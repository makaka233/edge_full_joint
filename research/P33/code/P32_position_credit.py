"""P32: physically measured *position* contributions to full stage deployment.

At test/inference time the original D outputs one complete 28x32 matrix via
unmodified legal decode. Training-only counterfactuals isolate same-stage
position relocation while keeping the per-stage replica counts unchanged.
No quotas, static candidate pool, altered physics, reward shaping, PPO, or
holdout-guided choice is introduced.
"""
from __future__ import annotations
import argparse, csv, json, hashlib, time, os
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
import outcome
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok
from research.FRAMEWORK_CONTINUITY import joint
from research.D_LEARNED.policy import decode_scores
from phase25.dt.policy import configure as configure_dt
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase30.environment.profile import install_profile
from phase30.joint.run import FIXED_GUMBEL_SEED
from scripts import exp088_run as phy, exp115_parallel

BASE=Path(__file__).resolve().parents[1]
COLS=('period','requests','reward_raw','e2e_penalized','holding_cost','switch_cost','censored','drops','backlog_in','backlog_out','trace_sha256','active_matrix','action')


def initialize(seed):
    native.install('multi');torch.set_num_threads(1)
    learner=joint.init(seed);outcome.configure(learner);configure_dt(learner)
    folder=BASE/f'phase30/joint/raw/{seed}'
    first=torch.load(folder/'train0/checkpoint-0.pt',map_location='cpu',weights_only=True)
    last=torch.load(folder/'train1/checkpoint-168.pt',map_location='cpu',weights_only=True)
    learner.d.load_state_dict(first['D'])
    learner.s.online.load_state_dict(last['S'])
    learner.s.online.freeze()
    return learner


def replay(learner,layout,case,windows,seed):
    ck,e=world(key(case))
    assert layout.shape == (e.K,e.N) and layout.any(1).all()
    assert capacity_ok(layout,e.spec,e.capacity)
    cfg=replace(learner.cfg, freeze_ds=True)
    model=(cfg,learner.d,learner.s,learner.gate)
    sim=None;ctx=phy.context();previous=None;rows=[]
    for p in range(1,windows+2):
        e.w.t=24*(p-1)
        prep=dict(candidate=layout,demand=e.w.node_demand(),decode_seconds=0.,x=None,audit=None)
        sim,row,cohort=phy.step(e,sim,ctx,p,ck,model,prep,int(p==1),finalize=False)
        if rows:phy.settle(e,rows[-1],previous)
        if p<=windows:rows.append(row)
        previous=cohort
    req=sum(r['requests'] for r in rows)
    return dict(case=case,seed=seed,windows=windows,replicas=int(layout.sum()),
        e2e_ms=1000*sum(r['requests']*r['e2e_penalized'] for r in rows)/max(req,1),
        reward=float(np.mean([r['reward_raw'] for r in rows])),
        holding=float(np.mean([r['holding_cost'] for r in rows])),
        switching=float(np.mean([r['switch_cost'] for r in rows])),
        requests=req,censored=int(sum(r['censored'] for r in rows)),
        drops=int(sum(r['drops'] for r in rows)),
        max_backlog=int(max(r['backlog_out'] for r in rows)),
        trace=[(int(r['requests']),r['trace_sha256']) for r in rows],
        raw=[{k:r[k] for k in COLS} for r in rows])


def relocate(env,base,seed,move_count,mode):
    """Generate one training-only complete legal counterfactual by stage-internal swaps.

    The same *stage-wise* counts are preserved for causal isolation. This is
    never used as inference decoder or as a deployment quota.
    """
    mat=base.copy()
    used=mat.T@env.spec
    rng=np.random.default_rng(native.key(seed,'P32-position',mode,move_count))
    potential=[]
    sec=np.asarray(env.w.stage_node_work)/env.w.nodes[None,:,0]
    q=env.w.node_demand().sum(axis=0)[env.w.stage_service]
    for k in range(env.K):
        for src in np.flatnonzero(mat[k]):
            for dst in np.flatnonzero(~mat[k]):
                if np.any(used[dst]+env.spec[k]>env.capacity[dst]+1e-8):continue
                # Scores are *not* outcomes: purely physical exploratory proposals.
                gap=(sec[k,src]-sec[k,dst])*max(.01,q[k])
                if mode=='faster':
                    priority=float(gap+rng.normal(scale=.02))
                elif mode=='slower':
                    priority=float(-gap+rng.normal(scale=.02))
                elif mode=='random':
                    priority=float(rng.random())
                else:raise ValueError(mode)
                potential.append((priority,k,src,dst))
    potential.sort(reverse=True)
    selected=[]
    banned=set()
    for _,k,src,dst in potential:
        if len(selected)>=move_count:break
        # Do not repeatedly move the same stage: test spatial diversity.
        if k in banned or not mat[k,src] or mat[k,dst]:continue
        if np.any(used[dst]+env.spec[k]>env.capacity[dst]+1e-8):continue
        mat[k,src]=False;mat[k,dst]=True
        used[src]-=env.spec[k];used[dst]+=env.spec[k]
        selected.append(dict(stage=int(k),src=int(src),dst=int(dst)))
        banned.add(k)
    assert np.array_equal(mat.sum(1),base.sum(1))
    assert np.array_equal(mat.sum(),base.sum()) and capacity_ok(mat,env.spec,env.capacity)
    return mat,selected


def physical_context(learner,temp,out):
    stack=ExitStack()
    native.ROOT=Path(temp)
    stack.enter_context(install_profile())
    stack.enter_context(patch.object(exp115_parallel,'plan_guard',lambda *_:nullcontext()))
    stack.enter_context(outcome.install(learner,train=False,out=out/'s'))
    original=outcome.scheduler_module.request_gumbels
    stack.enter_context(patch.object(outcome.scheduler_module,'request_gumbels',lambda *args:original(FIXED_GUMBEL_SEED,*args[1:])))
    return stack


def save(out,arm,val):
    out.mkdir(parents=True,exist_ok=True)
    (out/f'{arm}-H{val["case"]}-raw.json').write_text(json.dumps(val['raw'],ensure_ascii=False,indent=2)+'\n')
    clean={k:v for k,v in val.items() if k not in ('raw','trace')}
    clean['fingerprint_sha256']=hashlib.sha256(repr(val['trace']).encode()).hexdigest()
    return clean


def run_diagnosis(seed,cases,windows,moves,out):
    out.mkdir(parents=True,exist_ok=False)
    learner=initialize(seed)
    root=native.ROOT
    records=[]
    with TemporaryDirectory() as td:
        with physical_context(learner,td,out):
            _,env=world(key(982)) # only calibration demand for candidate construction
            static=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
            with torch.no_grad():
                d0=decode_scores(env,learner.d(env).numpy()).matrix
            variants={'D0':d0,'static224':static}
            for base_name,base in [('D0',d0),('static224',static)]:
                for mode in ('random','faster','slower'):
                    matrix,changes=relocate(env,base,seed,moves,mode)
                    variants[f'{base_name}-{mode}']=matrix
                    (out/f'{base_name}-{mode}-moves.json').write_text(json.dumps(changes,indent=2)+'\n')
                    # Also verify no stage count changed.
                    assert np.array_equal(base.sum(1),matrix.sum(1))
            np.savez_compressed(out/'calibration_layouts.npz',**variants)
            for case in cases:
                prior=None
                for name,layout in variants.items():
                    t=time.monotonic()
                    val=replay(learner,layout,case,windows,seed)
                    if prior is None: prior=val['trace']
                    assert val['trace']==prior,(seed,case,name,'request fingerprint mismatch')
                    item=save(out,name,val);item.update(arm=name,physical_seconds=time.monotonic()-t)
                    records.append(item)
                    print('POS',seed,case,name,'rep',item['replicas'],'e2e',round(item['e2e_ms'],3),'reward',round(item['reward'],6),'seconds',round(item['physical_seconds'],1),flush=True)
                    (out/'progress.json').write_text(json.dumps(records,indent=2)+'\n')
    native.ROOT=root
    (out/'result.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--cases',type=int,nargs='+',default=[986,987]);ap.add_argument('--windows',type=int,default=2);ap.add_argument('--moves',type=int,default=12);ap.add_argument('--out',type=Path,required=True)
    v=ap.parse_args();run_diagnosis(v.seed,v.cases,v.windows,v.moves,v.out)
