"""P34 extra real-reward sample ablation, original P33 actor optimizer from real complete-matrix Reward preferences.

The training target is the realized physical net-Reward ordering of two FULL
legal matrices. No target comes from the independent static solver. The model
retains all 28x32 unrestricted actions and its original legal decoder.
This pilot is an off-policy preference-gradient diagnostic, NOT a proven
unbiased SAC/PG update or accepted joint D/S/T solution.
"""
from __future__ import annotations
import argparse,csv,json,time,hashlib,copy,signal
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from phase34.old_critic_same_budget import read_pairs
from phase32.position_credit import initialize,physical_context,replay,save
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from research.D_LEARNED.policy import decode_scores
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok

@contextmanager
def physical_timeout(seconds):
    def alarm(signum,frame):raise TimeoutError(f'Physical evaluation exceeded {seconds}s per replay')
    old=signal.signal(signal.SIGALRM,alarm)
    signal.alarm(seconds)
    try:yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,old)


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    native.install('multi')
    learner=initialize(args.seed)
    initial_actor=copy.deepcopy(learner.d).eval()
    rows=[r for r in read_pairs(args.train) if r['seed']==args.seed]
    assert rows,'No completed physical Reward pairs for this seed'
    assert set(int(r['case']) for r in rows).issubset(set(range(978,990)))
    root=native.ROOT
    rng=np.random.default_rng(native.key(args.seed,'P33-paired-offpolicy-v1'))
    torch.manual_seed(native.key(args.seed,'P33-preference-learn-v1'))
    snapshots=[];evals=[];logs=[];start=time.monotonic()
    try:
        with TemporaryDirectory() as td:
            with physical_context(learner,td,args.out):
                actors={}
                for case in sorted(set(int(r['case']) for r in rows)):
                    _,e=world(key(case)); actors[case]=e
                initial_scores={case:learner.d(e).detach().reshape(28,32) for case,e in actors.items()}
                initial_matrices={case:decode_scores(e,initial_scores[case].numpy()).matrix for case,e in actors.items()}
                # Same optimizer budget, all score-generating network parameters trainable.
                parameters=[{'params':[learner.d.original.cell_bias], 'lr':args.bias_lr},
                            {'params':[p for n,p in learner.d.original.named_parameters() if n!='cell_bias'], 'lr':args.feature_lr}]
                optimizer=torch.optim.AdamW(parameters,weight_decay=1e-4)
                for it in range(args.steps):
                    indices=rng.choice(len(rows),size=min(args.batch,len(rows)),replace=False)
                    optimizer.zero_grad(set_to_none=True)
                    loss=torch.zeros(())
                    npos=0
                    for j in indices:
                        r=rows[int(j)];case=int(r['case']);e=actors[case]
                        a=torch.tensor(unpack(r['base_hex']),dtype=torch.float32)
                        b=torch.tensor(unpack(r['candidate_hex']),dtype=torch.float32)
                        diff=b-a
                        changes=diff.abs().sum()
                        if changes==0:continue
                        gain=float(r['gain']);adv=float(np.clip(abs(gain)/args.scale,0.05,2.0))
                        preferred=b if gain>0 else a
                        z=learner.d(e).reshape(28,32)
                        # Ranking all changed cells by complete-layout paid physical net gain.
                        signed=torch.sign(torch.tensor(gain))
                        ranking=torch.nn.functional.softplus(-signed*(z*diff).sum()/changes*2)
                        # Decoder consistency: reinforce correct on/off side for
                        # CELLS INVOLVED in physically useful changed layouts.
                        # NO fixed replica count and NO constraints on other cells.
                        target_sign=(preferred*2-1)
                        hinge=torch.relu(args.margin-target_sign*z)*diff.abs()
                        location=(hinge.square().sum()/changes)
                        loss=loss+adv*(ranking+args.hinge_weight*location)
                        npos+=1
                    loss=loss/max(npos,1)
                    # Soft trust region in all 896 real logits; not a replica quota.
                    trust=0.
                    for case,e in actors.items():
                        now=learner.d(e).reshape(28,32)
                        trust=trust+(now-initial_scores[case]).square().mean()
                    loss=loss+args.trust_weight*trust/max(len(actors),1)
                    loss.backward()
                    grad=float(torch.nn.utils.clip_grad_norm_(learner.d.parameters(),3.0))
                    optimizer.step()
                    if it==0 or (it+1)%args.log_every==0 or it==args.steps-1:
                        with torch.no_grad():
                            case=982
                            e=actors[case]
                            score=learner.d(e).reshape(28,32)
                            mat=decode_scores(e,score.numpy()).matrix
                            reference=initial_matrices[case]
                            cnt_diff=int(mat.sum()-reference.sum())
                            moved=int(((mat!=reference).sum()-abs(cnt_diff))/2)
                            record=dict(step=it+1,loss=float(loss.detach()),raw_gradient_norm=grad,
                                changed_cells=int((mat!=reference).sum()),replica_delta=cnt_diff,
                                apparent_relocations=moved,
                                original_replica_count=int(reference.sum()),new_replica_count=int(mat.sum()),
                                observed_score_delta=float((score-initial_scores[case]).abs().mean()))
                            logs.append(record)
                            print('ACTOR',args.seed,it+1,'loss',round(record['loss'],4),
                                  'changed',record['changed_cells'],'count_delta',cnt_diff,'moves',moved,flush=True)
                # Never inspect or train on final test cases before actor training finishes.
                for case in args.holdout:
                    assert case>=998, 'Fresh holdout cases must be >=998'
                    _,e=world(key(case))
                    with torch.no_grad():
                        changed=decode_scores(e,learner.d(e).numpy()).matrix
                    assert changed.any(1).all() and capacity_ok(changed,e.spec,e.capacity)
                    # Rebuild original independent D0 from fixed checkpoint in memory.
                    with torch.no_grad():
                        previous=decode_scores(e,initial_actor(e).numpy()).matrix
                    assert previous.any(1).all() and capacity_ok(previous,e.spec,e.capacity)
                    try:
                        with physical_timeout(args.max_eval_seconds):
                            a=replay(learner,previous,case,args.holdout_windows,args.seed)
                        with physical_timeout(args.max_eval_seconds):
                            b=replay(learner,changed,case,args.holdout_windows,args.seed)
                    except TimeoutError as exc:
                        ev=dict(seed=args.seed,case=case,status='physical_timeout',message=str(exc),
                            nrep_original=int(previous.sum()),nrep_updated=int(changed.sum()))
                        evals.append(ev)
                        (args.out/f'timeout-H{case}.json').write_text(json.dumps(ev,indent=2)+'\n')
                        print('HOLDOUT_TIMEOUT',args.seed,case,str(exc),flush=True)
                        continue
                    assert a['trace']==b['trace'], 'Holdout paired requests are not identical'
                    save(args.out,'initial',a);save(args.out,'updated',b)
                    changed_cells=int((previous!=changed).sum())
                    step_count=int(changed.sum()-previous.sum())
                    row=dict(seed=args.seed,case=case,training_steps=args.steps,physical_train_pairs=len(rows),
                        windows=args.holdout_windows,changed_cells=changed_cells,stage_replica_mismatches=int((previous.sum(1)!=changed.sum(1)).sum()),
                        nrep_original=int(previous.sum()),nrep_updated=int(changed.sum()),
                        e2e_original_ms=a['e2e_ms'],e2e_updated_ms=b['e2e_ms'],
                        delta_e2e_ms=b['e2e_ms']-a['e2e_ms'],
                        reward_original=a['reward'],reward_updated=b['reward'],
                        gain_reward=b['reward']-a['reward'],
                        holding_delta=b['holding']-a['holding'],switching_delta=b['switching']-a['switching'],
                        censored_original=a['censored'],censored_updated=b['censored'],drops_original=a['drops'],drops_updated=b['drops'],
                        queue_original=a['max_backlog'],queue_updated=b['max_backlog'],
                        request_fingerprint=hashlib.sha256(repr(a['trace']).encode()).hexdigest())
                    evals.append(row)
                    print('HOLDOUT',args.seed,case,'count',row['nrep_original'],row['nrep_updated'],
                          'e2e',round(a['e2e_ms'],3),'->',round(b['e2e_ms'],3),'gain',round(row['gain_reward'],5),flush=True)
    finally:native.ROOT=root
    (args.out/'training_logs.json').write_text(json.dumps(logs,indent=2)+'\n')
    (args.out/'holdout.json').write_text(json.dumps(evals,indent=2)+'\n')
    report=dict(seed=args.seed,train_cases=sorted(set(int(r['case']) for r in rows)),
        holdout_cases=args.holdout,train_pairs=len(rows),train_steps=args.steps,
        windows=args.holdout_windows,seconds=time.monotonic()-start,hyperparams=vars(args),
        method='full-matrix physical return preference with decode-consistency and unchanged physical reward',
        validation_is_only_exploratory=True,no_fixed_replica_quota=True,no_online_candidates=True,
        no_model_accepted_yet=True)
    report['hyperparams']={k:str(v) if isinstance(v,Path) else v for k,v in report['hyperparams'].items()}
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    torch.save(learner.d.state_dict(),args.out/'D_last_local_only.pt')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',nargs='+',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=160);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--bias-lr',type=float,default=.01);p.add_argument('--feature-lr',type=float,default=.0003)
    p.add_argument('--scale',type=float,default=.01);p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--trust-weight',type=float,default=.12);p.add_argument('--hinge-weight',type=float,default=.7)
    p.add_argument('--log-every',type=int,default=40)
    p.add_argument('--holdout',type=int,nargs='*',default=[])
    p.add_argument('--holdout-windows',type=int,default=4)
    p.add_argument('--max-eval-seconds',type=int,default=45)
    a=p.parse_args();run(a)
