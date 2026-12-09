"""P35: genuinely fresh-start D-only *online physical* 8-GS episodes.

- Loads only P30 D checkpoint at GS0 (random initialization); frozen mature S336
  is an explicit *isolation control*, NOT an all-agent-from-zero joint run.
- At each iteration: one fresh demand case, original D actor proposes one legal
  28x32 layout; an independent training-only legal perturbation is generated
  without looking at Reward. Paired original native 8-GS physical replays share
  exactly the same arrivals and scheduler RNG, then both comparison learners
  update on the SAME physical evidence and using the SAME optimizer budget.
- `decoder` actor uses full P33 signed comparison + changed-cell margin;
  `rank` actor uses the signed comparison without changed-cell margin.
- No physics/reward modifications, hard replica quotas, inference-time candidate
  search, PPO, static oracle fitting, arbitrary demand switching in a single
  training Reward curve, or selection of the best holdout checkpoint.
- Episodes reset between unique training demand cases; do NOT call this a
  continuous 128 GS trajectory or full from-zero D/S/T joint training.
"""
from __future__ import annotations
import argparse, csv, copy, hashlib, json, time, traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok
from research.D_LEARNED.policy import decode_scores
from phase32.position_credit import initialize, physical_context, replay
from phase33.build_dataset import sample_layout, matrix_hex
from phase26.eval.run import unpack, world
from phase29.eval.study import key


def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str,allow_nan=False)+'\n')


def write_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,keys);wr.writeheader();wr.writerows(rows)


def new_optimizer(actor,bias_lr,feature_lr):
    return torch.optim.AdamW([
        {'params':[actor.original.cell_bias],'lr':bias_lr},
        {'params':[p for name,p in actor.original.named_parameters() if name!='cell_bias'],'lr':feature_lr}],weight_decay=1e-4)


def update_actor(actor,optimizer,pairs,seen,round_steps,method,case_to_env,original_scores,args,rng):
    logs=[]
    assert method in ('decoder','rank')
    for j in range(round_steps):
        batch=rng.choice(len(pairs),size=min(8,len(pairs)),replace=False)
        optimizer.zero_grad(set_to_none=True)
        loss=torch.tensor(0.,requires_grad=False)
        used=0
        for q in batch:
            p=pairs[int(q)];env=case_to_env[p['case']]
            a=torch.as_tensor(unpack(p['base_hex']),dtype=torch.float32)
            b=torch.as_tensor(unpack(p['candidate_hex']),dtype=torch.float32)
            diff=b-a
            changes=diff.abs().sum()
            if not changes.item():continue
            true_gain=float(p['gain'])
            weight=float(np.clip(abs(true_gain)/.01,.05,2.0))
            sign=1. if true_gain>0 else -1.
            score=actor(env).reshape(28,32)
            rank=F.softplus(-2*sign*(score*diff).sum()/changes)
            correct=b if sign>0 else a
            if method=='decoder':
                margin=F.relu(.12-(correct*2-1)*score)*diff.abs()
                hinge=(margin.square().sum()/changes)
                term=rank+.7*hinge
            else:term=rank
            loss=loss+weight*term
            used+=1
        if not used:continue
        loss=loss/used
        # Fixed weight-regularization controls both arms equally; no hard
        # replica restriction or per-stage quota. D still emits all 896 logits.
        trust=0.
        for case,env in case_to_env.items():
            trust=trust+(actor(env).reshape(28,32)-original_scores[case]).square().mean()
        loss=loss+.12*trust/max(1,len(case_to_env))
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(actor.parameters(),3.,error_if_nonfinite=True))
        optimizer.step()
        logs.append(dict(round=seen,step=j+1,method=method,loss=float(loss.detach()),raw_grad=grad,used=used))
    return logs


def policy_matrix(actor,case):
    _,env=world(key(case))
    with torch.no_grad():mat=decode_scores(env,actor(env).detach().numpy()).matrix
    assert mat.shape==(28,32) and mat.any(axis=1).all() and capacity_ok(mat,env.spec,env.capacity)
    return mat


def evaluate(learner,models,case,windows,seed,out,checkpoint):
    raw=[];metrics=[];ref=None;d0=None
    for arm,model in models.items():
        mat=policy_matrix(model,case)
        if arm=='D0':d0=mat
        result=replay(learner,mat,case,windows,seed)
        if ref is None:ref=result['trace']
        assert ref==result['trace'],f'Paired requests differ at case {case}'
        path=out/f'eval-r{checkpoint}-{arm}-H{case}-raw.json'
        dump(path,result['raw'])
        metrics.append(dict(seed=seed,checkpoint=checkpoint,case=case,arm=arm,eval_windows=windows,
            requests=result['requests'],e2e_ms=result['e2e_ms'],reward=result['reward'],
            holding=result['holding'],switching=result['switching'],replicas=int(mat.sum()),
            censored=result['censored'],drops=result['drops'],max_backlog=result['max_backlog'],
            changed_cells_from_D0=(int((mat!=d0).sum()) if d0 is not None else 0),
            replica_delta_from_D0=(int(mat.sum()-d0.sum()) if d0 is not None else 0),
            fingerprint=hashlib.sha256(repr(ref).encode()).hexdigest(),
            raw_file=path.name))
    return metrics


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    assert not(set(args.train_cases)&set(args.eval_cases))
    assert len(set(args.train_cases))==len(args.train_cases)
    assert args.rounds<=len(args.train_cases)
    assert args.windows==8, 'P35 physical 8-GS diagnostic protocol is frozen.'
    torch.set_num_threads(1)
    learner=initialize(args.seed)
    for param in learner.s.online.parameters():param.requires_grad_(False)
    assert not any(param.requires_grad for param in learner.s.online.parameters())
    original=copy.deepcopy(learner.d).eval()
    actors={'decoder':copy.deepcopy(learner.d).train(), 'rank':copy.deepcopy(learner.d).train()}
    optimizers={k:new_optimizer(v,args.bias_lr,args.feature_lr) for k,v in actors.items()}
    stream=np.random.default_rng(native.key(args.seed,'P35-v1-onpolicy-pairs'))
    batches={k:np.random.default_rng(native.key(args.seed,'P35-v1-update',k)) for k in actors}
    collected=[];trainrows=[];evrows=[];optimrows=[];scores={};seen={}
    root=native.ROOT
    st=time.monotonic();last_round=0;status='incomplete';error=None
    try:
        with TemporaryDirectory() as temp:
            with physical_context(learner,temp,args.out):
                for case in args.train_cases[:args.rounds]:
                    _,env=world(key(case))
                    seen[case]=env
                    for method,actor in actors.items():
                        if method not in scores:scores[method]={}
                        if case not in scores[method]:
                            scores[method][case]=actor(env).detach().reshape(28,32).clone()
                for checkpoint in (0,):
                    for case in args.eval_cases:
                        evrows.extend(evaluate(learner,{'D0':original,**actors},case,args.eval_windows,args.seed,args.out,checkpoint))
                write_csv(args.out/'evaluation.csv',evrows)
                for rnd in range(1,args.rounds+1):
                    last_round=rnd
                    case=args.train_cases[rnd-1]
                    env=seen[case]
                    base=policy_matrix(actors['decoder'],case)
                    proposal,moves=sample_layout(env,base,stream,rnd-1)
                    assert np.array_equal(base.shape,proposal.shape)
                    before=replay(learner,base,case,args.windows,args.seed)
                    after=replay(learner,proposal,case,args.windows,args.seed)
                    assert before['trace']==after['trace']
                    for arm,val in [('base',before),('candidate',after)]:
                        dump(args.out/f'train-r{rnd:02}-{arm}-H{case}-raw.json',val['raw'])
                    entry=dict(seed=args.seed,round=rnd,case=case,windows=args.windows,
                        base_hex=matrix_hex(base),candidate_hex=matrix_hex(proposal),
                        base_reward=before['reward'],candidate_reward=after['reward'],gain=after['reward']-before['reward'],
                        base_e2e_ms=before['e2e_ms'],candidate_e2e_ms=after['e2e_ms'],
                        base_replicas=int(base.sum()),candidate_replicas=int(proposal.sum()),
                        changed_cells=int((base!=proposal).sum()),
                        moved_positions=sum(x['kind']=='swap' for x in moves),
                        holding_delta=after['holding']-before['holding'],switching_delta=after['switching']-before['switching'],
                        censored_base=before['censored'],censored_candidate=after['censored'],
                        drops_base=before['drops'],drops_candidate=after['drops'],
                        request_sha256=hashlib.sha256(repr(before['trace']).encode()).hexdigest())
                    collected.append(entry)
                    with (args.out/'true_reward_pairs.jsonl').open('a') as f:
                        f.write(json.dumps(entry,ensure_ascii=False)+'\n')
                    for row,label in [(before,'base'),(after,'candidate')]:
                        for p in row['raw']:
                            trainrows.append(dict(round=rnd,seed=args.seed,case=case,arm=label,
                                period=p['period'],reward_raw=p['reward_raw'],
                                requests=p['requests'],e2e_penalized=p['e2e_penalized'],
                                holding_cost=p['holding_cost'],switch_cost=p['switch_cost'],
                                censored=p['censored'],drops=p['drops'],trace_sha256=p['trace_sha256']))
                    for method,actor in actors.items():
                        for c,e in seen.items():
                            if c not in scores[method]:scores[method][c]=actor(e).detach().reshape(28,32).clone()
                        optimrows.extend(update_actor(actor,optimizers[method],collected,rnd,args.updates_per_round,
                            method, {c:seen[c] for c in args.train_cases[:rnd]},scores[method],args,batches[method]))
                    write_csv(args.out/'training_raw.csv',trainrows)
                    write_csv(args.out/'optimizer_updates.csv',optimrows)
                    print('P35 PAIR',args.seed,rnd,'H'+str(case),'gain',round(entry['gain'],6),
                          'cells',entry['changed_cells'],'moves',entry['moved_positions'],
                          'replicas',entry['base_replicas'],'->',entry['candidate_replicas'],
                          'elapsed',round(time.monotonic()-st,2),flush=True)
                    if rnd in args.eval_at:
                        for case_eval in args.eval_cases:
                            evrows.extend(evaluate(learner,{'D0':original,**actors},case_eval,args.eval_windows,args.seed,args.out,rnd))
                        write_csv(args.out/'evaluation.csv',evrows)
                        for method,actor in actors.items():
                            torch.save(actor.state_dict(),args.out/f'{method}-r{rnd}-local-only.pt')
                    dump(args.out/'progress.json',dict(seed=args.seed,last_round=rnd,pairs=len(collected),
                        elapsed_seconds=time.monotonic()-st,physical_training_windows=2*args.windows*rnd,
                        optimizer_steps_per_method=args.updates_per_round*rnd,
                        complete=False))
        status='complete'
    except Exception as exc:
        error={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
        dump(args.out/'ERROR.json',error)
        raise
    finally:
        native.ROOT=root
        dump(args.out/'receipt.json',dict(seed=args.seed,training_cases=args.train_cases[:args.rounds],eval_cases=args.eval_cases,
            physical_windows_per_comparison=args.windows,each_round_measures_base_and_candidate=True,
            completed_rounds=len(collected),planned_rounds=args.rounds,status=status,error=error,
            elapsed_seconds=time.monotonic()-st,optimizer_steps_per_method=len(optimrows)//2,
            equal_physical_budget_for_training_arms=True,all_actors_start_from_P30_random_D0=True,
            frozen_S336_is_explicit_isolation_control=True,not_full_DST_joint_training=True,
            experiments_are_independent_8_GS_episodes_not_one_continuous_trajectory=True,
            original_physics_reward_and_legality_unchanged=True,no_hard_replica_quota=True,
            no_inference_candidate_search=True,heldout_unused_for_training=True,
            raw_reward_not_smoothed_or_spliced=True))
        write_csv(args.out/'training_raw.csv',trainrows)
        write_csv(args.out/'optimizer_updates.csv',optimrows)
        write_csv(args.out/'evaluation.csv',evrows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--train-cases',type=int,nargs='+',default=list(range(1040,1056)))
    p.add_argument('--eval-cases',type=int,nargs='+',default=[1060,1061])
    p.add_argument('--rounds',type=int,default=16)
    p.add_argument('--windows',type=int,default=8)
    p.add_argument('--eval-windows',type=int,default=8)
    p.add_argument('--eval-at',type=int,nargs='+',default=[4,8,16])
    p.add_argument('--updates-per-round',type=int,default=10)
    p.add_argument('--bias-lr',type=float,default=.01)
    p.add_argument('--feature-lr',type=float,default=.0003)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
