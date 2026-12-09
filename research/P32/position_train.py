"""P32 experimental stage--node credit update from native physical outcomes.

Research-only, not an accepted RL algorithm. D's inference is a SINGLE original
28x32 output, decoded by the original unrestricted legal projection.
Counterfactual add / remove / same-stage move is used exclusively to collect
training credit; it is not a deployment candidate pool at inference.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok
from research.D_LEARNED.policy import decode_scores
from phase26.eval.run import world
from phase29.eval.study import key
from phase32.position_credit import BASE, initialize, replay, physical_context, save


def design_move(env, base, rng, step):
    """Proposal conditioned ONLY on calibration demand/legality, not holdout or rewards.

    Among feasible moves, sample stage based on observed request-stage pressure;
    choose add/remove/relocate with a fixed cadence to measure both placement
    and count value. No fixed replica quota or inference-time candidates.
    """
    row=np.asarray(base.sum(1),dtype=int)
    used=base.T@env.spec
    q=env.w.node_demand().sum(0)[env.w.stage_service]
    p=np.sqrt(np.maximum(q,1e-9));p=p/p.sum()
    types=('swap','swap','remove','swap','add','swap')
    kind=types[step%len(types)]
    for attempt in range(300):
        k=int(rng.choice(len(row),p=p))
        srcs=np.flatnonzero(base[k]);dsts=np.flatnonzero(~base[k]);
        eligible=np.array([n for n in dsts if np.all(used[n]+env.spec[k]<=env.capacity[n]+1e-9)],dtype=int)
        if kind=='remove' and len(srcs)<=1:continue
        if kind=='add' and not len(eligible):continue
        if kind=='swap' and not len(eligible):continue
        changed=base.copy();src=None;dst=None
        if kind in ('swap','remove'):
            src=int(rng.choice(srcs));changed[k,src]=False
        if kind in ('swap','add'):
            dst=int(rng.choice(eligible));changed[k,dst]=True
        assert changed.any(1).all() and capacity_ok(changed,env.spec,env.capacity)
        return changed,dict(kind=kind,stage=k,src=src,dst=dst,attempts=attempt+1)
    raise RuntimeError(f'Cannot find legal {kind} move')


def update_pairwise(learner,optimizer,env,base_params,move,advantage,tau):
    """A sign-bounded physical preference update, deliberately NOT claimed unbiased PG."""
    actor=learner.d.original
    k,src,dst=move['stage'],move['src'],move['dst']
    raw=learner.d(env).reshape(28,32)
    direction=torch.zeros_like(raw)
    if src is not None:direction[k,src]=-1
    if dst is not None:direction[k,dst]=1
    normalized=float(np.tanh(advantage/tau))
    optimizer.zero_grad(set_to_none=True)
    loss=-normalized*(raw*direction).sum()
    loss.backward()
    grad=float(actor.cell_bias.grad.norm())
    torch.nn.utils.clip_grad_norm_([actor.cell_bias],1.0)
    optimizer.step()
    with torch.no_grad():
        actor.cell_bias.copy_(base_params+(actor.cell_bias-base_params).clamp(-.6,.6))
    return dict(grad=grad,loss=float(loss.detach()),preference_weight=normalized)


def run(seed,steps,train_windows,eval_windows,out,lr,tau):
    out.mkdir(parents=True,exist_ok=False)
    learner=initialize(seed)
    for p in learner.d.parameters():p.requires_grad_(False)
    learner.d.original.cell_bias.requires_grad_(True)
    base_params=learner.d.original.cell_bias.detach().clone()
    optimizer=torch.optim.Adam([learner.d.original.cell_bias],lr=lr)
    rng=np.random.default_rng(native.key(seed,'P32-site-credit-v1'))
    original_root=native.ROOT
    training=[];evaluations=[]
    started=time.monotonic()
    try:
        with TemporaryDirectory() as td:
            with physical_context(learner,td,out):
                def measure(case,tag):
                    _,env=world(key(case))
                    with torch.no_grad(): layout=decode_scores(env,learner.d(env).numpy()).matrix
                    val=replay(learner,layout,case,eval_windows,seed)
                    entry=save(out,tag,val)
                    entry.update(tag=tag,phase='holdout' if case>=994 else 'calibration')
                    evaluations.append(entry)
                    return entry
                # Holdout evaluations happen only before and after training, never used to choose steps/updates.
                for case in (994,995):
                    p=measure(case,'initial')
                    print('EVAL_INIT',seed,case,round(p['e2e_ms'],4),round(p['reward'],6),p['replicas'],flush=True)
                for step in range(steps):
                    case=(982,983)[step%2]
                    _,env=world(key(case))
                    with torch.no_grad(): baseline=decode_scores(env,learner.d(env).numpy()).matrix
                    changed,move=design_move(env,baseline,rng,step)
                    a=replay(learner,baseline,case,train_windows,seed)
                    b=replay(learner,changed,case,train_windows,seed)
                    assert a['trace']==b['trace'],'Exogenous request mismatch'
                    adv=b['reward']-a['reward']
                    upd=update_pairwise(learner,optimizer,env,base_params,move,adv,tau)
                    item=dict(seed=seed,update=step+1,case=case,kind=move['kind'],stage=move['stage'],source=move['src'],target=move['dst'],requests=a['requests'],replicas_base=a['replicas'],replicas_candidate=b['replicas'],reward_base=a['reward'],reward_candidate=b['reward'],delta_reward=float(adv),delta_e2e_ms=float(b['e2e_ms']-a['e2e_ms']),holding_delta=b['holding']-a['holding'],switching_delta=b['switching']-a['switching'],censored_base=a['censored'],censored_candidate=b['censored'],drops_base=a['drops'],drops_candidate=b['drops'],**upd)
                    for tag,v in [('baseline',a),('candidate',b)]:save(out,f'train-{step+1:02d}-{tag}',v)
                    training.append(item)
                    (out/'progress.json').write_text(json.dumps(training,indent=2)+'\n')
                    print('STEP',seed,step+1,case,move['kind'],move['stage'],move['src'],move['dst'],'delta',round(adv,7),'e2e_delta',round(item['delta_e2e_ms'],4),'rep',a['replicas'],'->',b['replicas'],flush=True)
                for case in (994,995):
                    p=measure(case,'final')
                    print('EVAL_FINAL',seed,case,round(p['e2e_ms'],4),round(p['reward'],6),p['replicas'],flush=True)
    finally:
        native.ROOT=original_root
    torch.save(learner.d.state_dict(),out/'last_D_local.pt')
    report=dict(seed=seed,steps=steps,train_windows=train_windows,eval_windows=eval_windows,lr=lr,tau=tau,training=training,evaluation=evaluations,
        original_reward_unchanged=True,original_decoder_unchanged=True,training_cases=[982,983],holdout_cases=[994,995],
        method='training-only physical single-stage action preference; learner infers original free-count full 28x32 matrix',
        accepted=False,seconds=time.monotonic()-started)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE',seed,'sec',round(report['seconds'],1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--steps',type=int,default=12)
    ap.add_argument('--train-windows',type=int,default=4);ap.add_argument('--eval-windows',type=int,default=8)
    ap.add_argument('--lr',type=float,default=.12);ap.add_argument('--tau',type=float,default=.015)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();run(args.seed,args.steps,args.train_windows,args.eval_windows,args.out,args.lr,args.tau)