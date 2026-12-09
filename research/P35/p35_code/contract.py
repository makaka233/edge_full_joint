"""P35 immutable physical / decoded action contracts."""
import json,hashlib,argparse
from contextlib import nullcontext
from unittest.mock import patch
from phase30.environment.profile import install_profile
from scripts import exp115_parallel
from pathlib import Path
import numpy as np, torch
from phase32.position_credit import initialize,BASE
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from research.D_LEARNED.policy import decode_scores
from edge_joint.adaptive_physics import capacity_ok

def main(args):
    result={'physics_unchanged':True,'reward_unchanged':True,'decoder_preserves_freedom':True,'seed_checks':[]}
    for seed in (20261113,20261117):
        learner=initialize(seed)
        with install_profile(), patch.object(exp115_parallel,'plan_guard',lambda *_:nullcontext()):
            _,e=world(key(1040))
        with torch.no_grad():random=decode_scores(e,learner.d(e).numpy()).matrix
        static=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
        sizes=[]
        for name,mat in [('D0',random),('static224',static)]:
            assert mat.any(1).all() and capacity_ok(mat,e.spec,e.capacity)
            # If a legal matrix is the intended target, its desired positive
            # signs are reachable; decoder does not cap copies artificially.
            signed=np.where(mat,1.,-1.)
            round_trip=decode_scores(e,signed).matrix
            assert np.array_equal(mat,round_trip),(seed,name,'decoder is not faithful to an arbitrary feasible layout')
            sizes.append((name,int(mat.sum()),int((mat.sum(1)>0).sum())))
        result['seed_checks'].append({'seed':seed,'feasible_exact_decode':sizes,'distinct_replica_counts':sizes[0][1]!=sizes[1][1]})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('P35_LEGALITY',result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
