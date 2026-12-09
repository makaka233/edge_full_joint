"""P33 contract checks: no altered simulator/decoder, true physical labels and action control."""
from __future__ import annotations
import argparse,json,hashlib,copy
from pathlib import Path
import numpy as np,torch
from tempfile import TemporaryDirectory
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok
from research.D_LEARNED.policy import decode_scores
from phase32.position_credit import initialize,physical_context
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase33.full_value import observe,CompleteMatrixValue
from phase33.evaluate import position_only
from phase33.train_critic import read_pairs


def run(args):
    torch.set_num_threads(1)
    pairs=read_pairs(args.pairs)
    assert len(pairs)>=50
    assert not any(r['case']>=1000 for r in pairs)
    assert any(r['gain']>0 for r in pairs) and any(r['gain']<0 for r in pairs)
    learner=initialize(20261113)
    before=copy.deepcopy(learner.d)
    orig=native.ROOT
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    try:
        with TemporaryDirectory() as td:
            with physical_context(learner,td,out):
                _,env=world(key(982))
                with torch.no_grad():x=decode_scores(env,before(env).numpy()).matrix
                assert x.shape==(28,32) and x.any(1).all() and capacity_ok(x,env.spec,env.capacity)
                model=CompleteMatrixValue(width=16)
                inp=torch.tensor(x.astype(float),requires_grad=True,dtype=torch.float32)
                v=model(observe(env),inp)
                assert torch.isfinite(v)
                v.backward()
                assert torch.isfinite(inp.grad).all()
                assert float(inp.grad.abs().sum())>1e-7
                # Pick an actually different, legal TRAINING matrix to verify exact full-mask input.
                row=next(r for r in pairs if r['case']==982 and r['seed']==20261113)
                xx=unpack(row['base_hex']);yy=unpack(row['candidate_hex'])
                assert capacity_ok(xx,env.spec,env.capacity) and capacity_ok(yy,env.spec,env.capacity)
                assert np.any(xx!=yy)
                location,moves=position_only(env,xx,yy)
                assert np.array_equal(location.sum(1),xx.sum(1)) and capacity_ok(location,env.spec,env.capacity)
                # Actor can exactly express any legal target by signed scores -- no cardinality quota.
                desired=np.where(yy,+1.0,-1.0)
                decoded=decode_scores(env,desired).matrix
                assert np.array_equal(decoded,yy), 'Legal decoder must preserve signed full target'
                metrics=dict(checked_pairs=len(pairs),support_positive_and_negative=True,
                    original_d0_replicas=int(x.sum()),
                    critic_gradients_finite_and_nonzero=True,decoder_exact_reachability=True,
                    full_matrix_shape=[28,32],position_only_keeps_each_stage_count=True,
                    sampled_movements=len(moves),train_cases=sorted(set(r['case'] for r in pairs)))
    finally:native.ROOT=orig
    (out/'contracts.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pairs',nargs='+',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();run(a)
