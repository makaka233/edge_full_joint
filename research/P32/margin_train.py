"""P32 actor-control diagnostic: paid physical outcome -> stage-node position margin.

Training-only stage-internal relocations hold stage counts fixed to identify
placement credit. Final policy is the original unrestricted full D decoder.
This is an ACTOR CONTROL PILOT, not a validated unbiased policy-gradient RL agent.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from edge_joint import matched_service as native
from research.D_LEARNED.policy import decode_scores
from phase26.eval.run import world
from phase29.eval.study import key
from phase32.position_credit import initialize,replay,physical_context,save
from phase32.position_train import design_move


def enforce_position(learner,env,move,adv,tol=0.0005,margin=0.30):
    """Update two *learnable scores* only after a measured positive net return.

    Tested on independent real simulator only. No expert target layouts.
    The final count is NOT constrained; actuator only learns position preference.
    """
    if adv<=tol:
        return {'applied':False,'reason':'no_clear_positive_training_reward'}
    k,src,dst=move['stage'],move['src'],move['dst']
    with torch.no_grad():
        before=learner.d(env).view(28,32).clone()
        layout_before=decode_scores(env,before.numpy()).matrix
        assert layout_before[k,src] and not layout_before[k,dst]
        biases=learner.d.original.cell_bias
        # A signed hinge update on two learned scores. The original legal
        # decoder is NOT replaced, and no expert placement is supplied.
        biases[k,src].sub_(max(0.0,float(before[k,src])+margin))
        biases[k,dst].add_(max(0.0,margin-float(before[k,dst])))
        after=learner.d(env).view(28,32)
        layout_after=decode_scores(env,after.numpy()).matrix
        realized=bool(layout_after[k,dst] and not layout_after[k,src])
        return dict(applied=True,realized=realized,score_src_before=float(before[k,src]),score_dst_before=float(before[k,dst]),
                    score_src_after=float(after[k,src]),score_dst_after=float(after[k,dst]),
                    counts_before=int(layout_before.sum()),counts_after=int(layout_after.sum()),
                    changed_cells=int((layout_before!=layout_after).sum()),
                    same_stage_move=bool(layout_after[k,dst] and not layout_after[k,src] and layout_after[k].sum()==layout_before[k].sum()))


def run(seed,steps,train_windows,eval_windows,out,tol,margin):
    out.mkdir(parents=True,exist_ok=False)
    learner=initialize(seed)
    rng=np.random.default_rng(native.key(seed,'P32-margin-site-v1'))
    root=native.ROOT;training=[];evaluation=[];started=time.monotonic()
    try:
        with TemporaryDirectory() as td:
            with physical_context(learner,td,out):
                def eval_case(case,tag):
                    _,env=world(key(case))
                    with torch.no_grad():layout=decode_scores(env,learner.d(env).numpy()).matrix
                    val=replay(learner,layout,case,eval_windows,seed)
                    data=save(out,tag,val)
                    data.update(tag=tag,case=case,phase='holdout')
                    evaluation.append(data)
                    print('EVAL',seed,tag,case,round(data['e2e_ms'],4),round(data['reward'],7),data['replicas'],flush=True)
                for c in (996,997):eval_case(c,'initial')
                for idx in range(steps):
                    case=(982,983)[idx%2]
                    _,env=world(key(case))
                    with torch.no_grad():layout=decode_scores(env,learner.d(env).numpy()).matrix
                    # Explicitly a location-only exploration action, not a quota
                    # imposed on the actor or deployed inference matrix.
                    candidate,move=design_move(env,layout,rng,idx if idx%6 in (0,1,3,5) else idx+3)
                    if move['kind']!='swap':
                        # Ensure the action under audit is a *position relocation*.
                        # The sampler is reused solely to enumerate legal pairs.
                        for retry in range(50):
                            candidate,move=design_move(env,layout,rng,idx+6*retry)
                            if move['kind']=='swap':break
                        else: raise RuntimeError('no legal position swap sampled')
                    before=replay(learner,layout,case,train_windows,seed)
                    proposed=replay(learner,candidate,case,train_windows,seed)
                    assert before['trace']==proposed['trace']
                    gain=proposed['reward']-before['reward']
                    u=enforce_position(learner,env,move,gain,tol,margin)
                    for tag,v in [('base',before),('swap',proposed)]:save(out,f'train{idx+1:02d}-{tag}',v)
                    rec=dict(update=idx+1,case=case,seed=seed,source=move['src'],target=move['dst'],stage=move['stage'],
                             replicas_base=before['replicas'],replicas_swap=proposed['replicas'],gain_reward=gain,
                             gain_ms=before['e2e_ms']-proposed['e2e_ms'],raw_reward_base=before['reward'],raw_reward_swap=proposed['reward'],
                             censored_base=before['censored'],censored_swap=proposed['censored'],drops_base=before['drops'],drops_swap=proposed['drops'],**u)
                    training.append(rec)
                    (out/'progress.json').write_text(json.dumps(training,indent=2)+'\n')
                    print('STEP',seed,idx+1,case,move['stage'],move['src'],move['dst'],'gain',round(gain,6),'applied',u['applied'],'realized',u.get('realized'),'total_after',u.get('counts_after'),flush=True)
                for c in (996,997):eval_case(c,'final')
    finally:
        native.ROOT=root
    torch.save(learner.d.state_dict(),out/'last_D_local.pt')
    report=dict(seed=seed,training=training,evaluation=evaluation,train_windows=train_windows,eval_windows=eval_windows,
                min_gain=tol,score_margin=margin,steps=steps,seconds=time.monotonic()-started,
                frozen_S_336=True,no_hard_replica_limits=True,inference_decoder_unchanged=True,holdout_cases=[996,997],train_cases=[982,983],accepted=False)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE',seed,round(report['seconds'],1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--steps',type=int,default=12)
    ap.add_argument('--train-windows',type=int,default=4);ap.add_argument('--eval-windows',type=int,default=8)
    ap.add_argument('--tol',type=float,default=.0005);ap.add_argument('--margin',type=float,default=.3)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    run(a.seed,a.steps,a.train_windows,a.eval_windows,a.out,a.tol,a.margin)