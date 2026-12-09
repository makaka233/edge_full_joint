"""P34 frozen full-matrix actor comparison with native physical physics and equal requests.

P33 weights vs P34 extra-data actor vs identical D0 and static224. Position-only
is a causality diagnostic, NEVER an inference quota or online candidate pool.
"""
from __future__ import annotations
import argparse,hashlib,json,time,copy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from phase33.evaluate import position_only
from phase32.position_credit import initialize,physical_context,replay,save,BASE
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from research.D_LEARNED.policy import decode_scores
from edge_joint.adaptive_physics import capacity_ok
from edge_joint import matched_service as native

def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    model=initialize(args.seed)
    d0=copy.deepcopy(model.d).eval()
    p33=copy.deepcopy(model.d).eval();p33.load_state_dict(torch.load(args.p33_weights,weights_only=True,map_location='cpu'))
    p34=copy.deepcopy(model.d).eval();p34.load_state_dict(torch.load(args.p34_weights,weights_only=True,map_location='cpu'))
    ref=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
    root=native.ROOT;rows=[];tm=time.monotonic()
    try:
        with TemporaryDirectory() as tmp, physical_context(model,tmp,args.out):
            for case in args.cases:
                _,env=world(key(case))
                with torch.no_grad():
                    d=decode_scores(env,d0(env).numpy()).matrix
                    q=decode_scores(env,p33(env).numpy()).matrix
                    z=decode_scores(env,p34(env).numpy()).matrix
                m,moves=position_only(env,d,z)
                variants={'D0':d,'P33':q,'P34_augmented':z,'P34_position_only_diagnostic':m,'static224':ref}
                assert all(capacity_ok(v,env.spec,env.capacity) and v.any(1).all() for v in variants.values())
                assert np.array_equal(m.sum(1),d.sum(1))
                np.savez_compressed(args.out/f'matrices_H{case}.npz',**variants)
                trace=None
                for name,layout in variants.items():
                    val=replay(model,layout,case,args.windows,args.seed)
                    if trace is None:trace=val['trace']
                    assert val['trace']==trace
                    out=save(args.out,name,val)
                    out.update(arm=name,seed=args.seed,case=case,windows=args.windows,
                        count_delta=int(layout.sum()-d.sum()),changed_cells=int((d!=layout).sum()),
                        location_only_moves=len(moves),physical_pair_equal_requests=True)
                    rows.append(out)
                    (args.out/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
                    print('P34_ACTOR_EVAL',args.seed,case,name,'e2e',round(val['e2e_ms'],4),
                        'reward',round(val['reward'],6),'replicas',val['replicas'],flush=True)
    finally:
        native.ROOT=root
        (args.out/'result.json').write_text(json.dumps(rows,indent=2)+'\n')
        (args.out/'receipt.json').write_text(json.dumps(dict(seed=args.seed,cases=args.cases,windows=args.windows,
            completed_arms=len(rows),wall_seconds=time.monotonic()-tm,case_is_untrained=True,
            p33_sha256=hashlib.sha256(args.p33_weights.read_bytes()).hexdigest(),
            p34_sha256=hashlib.sha256(args.p34_weights.read_bytes()).hexdigest(),
            original_reward=True,all_raw_included=True,validation_did_not_update_actors=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--cases',type=int,nargs='+',required=True);p.add_argument('--windows',type=int,default=8)
    p.add_argument('--p33-weights',type=Path,required=True);p.add_argument('--p34-weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);run(p.parse_args())
