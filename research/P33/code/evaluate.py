"""Frozen physical holdout: D0 vs learned complete-matrix D vs location-only audit.

Location-only mask is a *diagnostic constructed after inference* and is not a
candidate pool or a constraint in the learned inference path.
All masks share the same S, request keys, and original cost/queue/KKT engine.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase32.position_credit import initialize,physical_context,replay,save,BASE
from phase33.fit_preferences import physical_timeout
from research.D_LEARNED.policy import decode_scores


def position_only(env, original, proposed):
    """Keep exact per-stage D0 counts, execute only *paired on/off* learned site moves.

    This isolates spatial effects from copy-count effects in a physical replay;
    the freely generated proposed layout itself is never changed at inference.
    """
    out=original.copy();used=out.T@env.spec
    moves=[]
    for k in range(env.K):
        src=np.flatnonzero(original[k]&~proposed[k])
        dst=np.flatnonzero(~original[k]&proposed[k])
        # Never invent position destinations not selected by the learned D.
        for a,b in zip(src,dst):
            a,b=int(a),int(b)
            out[k,a]=False;used[a]-=env.spec[k]
            if np.all(used[b]+env.spec[k]<=env.capacity[b]+1e-8):
                out[k,b]=True;used[b]+=env.spec[k]
                moves.append(dict(stage=k,src=a,dst=b))
            else:
                out[k,a]=True;used[a]+=env.spec[k]
    assert np.array_equal(out.sum(1),original.sum(1))
    assert capacity_ok(out,env.spec,env.capacity) and out.any(1).all()
    return out,moves


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    model=initialize(args.seed)
    d0=copy.deepcopy(model.d).eval()
    model.d.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
    model.d.eval()
    p30_ref=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
    original_root=native.ROOT
    results=[];start=time.monotonic()
    try:
        with TemporaryDirectory() as td:
            with physical_context(model,td,args.out):
                for case in args.cases:
                    _,env=world(key(case))
                    with torch.no_grad():
                        a=decode_scores(env,d0(env).numpy()).matrix
                        b=decode_scores(env,model.d(env).numpy()).matrix
                    c,moves=position_only(env,a,b)
                    arms={'D0':a,'P33-trained':b,'P33-position-only-audit':c,'static224':p30_ref}
                    arms={k:v for k,v in arms.items() if k in args.arms}
                    assert all(capacity_ok(m,env.spec,env.capacity) and m.any(1).all() for m in arms.values())
                    # Save actual generated matrices, allowing independent checks of every change.
                    np.savez_compressed(args.out/f'matrices_H{case}.npz',**arms)
                    prior=None
                    for name,layout in arms.items():
                        tic=time.monotonic()
                        try:
                            with physical_timeout(args.max_seconds):
                                r=replay(model,layout,case,args.windows,args.seed)
                            if prior is None:prior=r['trace']
                            assert r['trace']==prior, 'Identical requests violated'
                            item=save(args.out,name,r)
                            item.update(method=name,seed=args.seed,case=case,
                                wall_seconds=time.monotonic()-tic,distinct_moves=len(moves),
                                difference_cells_from_D0=int((a!=layout).sum()),
                                changes_replica_count=int(layout.sum()-a.sum()),
                                changed_stage_replica_counts=int((layout.sum(1)!=a.sum(1)).sum()),
                                valid=True,completed=True)
                            results.append(item)
                            print('EVAL',args.seed,case,name,'rep',item['replicas'],
                                  'e2e',round(item['e2e_ms'],4),'reward',round(item['reward'],6),
                                  'physical_s',round(item['wall_seconds'],1),flush=True)
                        except TimeoutError as exc:
                            item=dict(method=name,seed=args.seed,case=case,valid=False,completed=False,
                                reason='physical_timeout',message=str(exc),wall_seconds=time.monotonic()-tic)
                            results.append(item)
                            print('EVAL_TIMEOUT',args.seed,case,name,round(item['wall_seconds'],1),flush=True)
                        (args.out/'progress.json').write_text(json.dumps(results,indent=2)+'\n')
    finally:native.ROOT=original_root
    (args.out/'result.json').write_text(json.dumps(results,indent=2)+'\n')
    (args.out/'receipt.json').write_text(json.dumps(dict(seed=args.seed,cases=args.cases,windows=args.windows,
        time_seconds=time.monotonic()-start,eval_model_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        original_physics_unchanged=True,no_holdout_feedback_to_learner=True,
        count_matched_is_diagnostic_only=True),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--cases',nargs='+',type=int,default=[1004,1005])
    p.add_argument('--windows',type=int,default=8);p.add_argument('--max-seconds',type=int,default=45)
    p.add_argument('--arms',nargs='+',default=['D0','P33-trained','P33-position-only-audit','static224'])
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a)
