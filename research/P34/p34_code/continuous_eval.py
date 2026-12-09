"""P34 full 168-GS physical evaluation of frozen complete placement strategies.

Each independent arm uses exactly one genuine continuous 168-window trajectory,
with fixed mature S336 and KEEP after initial placement.  No training, scoring
or candidate pool in inference. This **does not** establish dynamic redeployment
learning.  All raw per-GS Reward lines and failures are retained.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np,torch
from phase32.position_credit import initialize,physical_context,BASE
from phase30.joint.run import frozen_timing
from phase25.dt.policy import observe_layouts
from phase29.eval.study import key
from scripts import exp115_train,exp088_run as physics
from research.FRAMEWORK_CONTINUITY import joint
from edge_joint import matched_service as native
from phase26.eval.run import unpack

def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    model=initialize(args.seed)
    if args.arm in ('P33','P34'):
        path = args.p33_weights if args.arm=='P33' else args.p34_weights
        model.d.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    model.d.eval();model.s.online.freeze()
    frozenD=joint.fingerprint(model.d)
    frozenS=joint.fingerprint(model.s.online)
    ref=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
    t=time.monotonic();root=native.ROOT
    try:
        with TemporaryDirectory() as td:
            with physical_context(model,td,args.out),observe_layouts(),frozen_timing('KEEP'):
                cs=exp115_train.make_case(*key(args.case),168)
                if args.arm=='static224':
                    original=physics.observation
                    def forced(e,sim,ctx,p,c,model,**kwargs):
                        kwargs['placement_transform']=lambda *_:ref.copy()
                        return original(e,sim,ctx,p,c,model,**kwargs)
                    with patch.object(physics,'observation',forced):
                        joint.simulate(model,cs,args.out,train=False)
                else:
                    joint.simulate(model,cs,args.out,train=False)
        assert frozenD==joint.fingerprint(model.d) and frozenS==joint.fingerprint(model.s.online)
        summary=json.loads((args.out/'summary.json').read_text())
        import csv
        rows=list(csv.DictReader((args.out/'windows.csv').open()))
        assert len(rows)==168
        # Every physical deployment command after the initial layout is KEEP.
        actions=[row['action'] for row in rows]
        assert actions[0]=='BOOTSTRAP' and all(a=='KEEP' for a in actions[1:]), actions[:15]
        summary.update(arm=args.arm,model_seed=args.seed,holdout_case=args.case,all_windows=168,
            experiment_wall_seconds=time.monotonic()-t,forced_keep_after_opening=True,
            s_frozen=True,d_frozen=True,t_not_trained=True,original_reward_unchanged=True,
            source_p30='2cd3d839dbb5a7d94055baac9603cc9f937fc282',
            windows_sha256=hashlib.sha256((args.out/'windows.csv').read_bytes()).hexdigest())
        (args.out/'P34_receipt.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
        print('P34_CONTINUOUS',args.seed,args.case,args.arm,summary['reward'],summary['task_penalized'],summary['redeploy'],round(time.monotonic()-t,2),flush=True)
    except BaseException as e:
        (args.out/'P34_error.json').write_text(json.dumps({'seed':args.seed,'case':args.case,'arm':args.arm,'error':repr(e),
            'elapsed_seconds':time.monotonic()-t},indent=2)+'\n')
        raise
    finally:native.ROOT=root
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--case',type=int,required=True);ap.add_argument('--arm',choices=['D0','P33','P34','static224'],required=True)
    ap.add_argument('--p33-weights',type=Path);ap.add_argument('--p34-weights',type=Path);ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())
