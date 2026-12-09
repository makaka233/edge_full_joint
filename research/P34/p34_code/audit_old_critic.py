"""Evaluate an actually completed P33 critic_0 checkpoint on P34 fresh holdout.

This checkpoint trained for 200 steps on exactly the same 80 physical train
pairs. Later ensemble fits were interrupted; never invent their predictions.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np,torch
from scipy.stats import spearmanr
from tempfile import TemporaryDirectory
from phase34.old_critic_same_budget import pack_dataset,read_pairs
from phase33.full_value import CompleteMatrixValue
from phase32.position_credit import initialize,physical_context
from edge_joint import matched_service as native
from phase34.structural_critic import prediction_metrics

def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    rows=read_pairs(args.validation)
    learner=initialize(20261113)
    before=native.ROOT
    try:
        with TemporaryDirectory() as td,physical_context(learner,td,args.out):dataset=pack_dataset(rows)
    finally:native.ROOT=before
    a,xa,b,xb,truth=dataset
    model=CompleteMatrixValue(width=args.width)
    model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True));model.eval()
    torch.set_num_threads(1)
    with torch.no_grad():
        pred=((model.forward_features(*b,xb)-model.forward_features(*a,xa))/100).numpy()
    t=truth.numpy()/100
    full=prediction_metrics(t,pred)
    only=np.array([int(r['replica_change'])==0 for r in rows])
    loc=prediction_metrics(t[only],pred[only])
    output=dict(model='P33 CompleteMatrixValue(width=32), only model 0 completed',n_train=80,
                training_steps=200,validation_cases=sorted(set(r['case'] for r in rows)),
                full=full,location_only=loc)
    (args.out/'metrics.json').write_text(json.dumps(output,indent=2)+'\n')
    with (args.out/'predictions.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['seed','case','true_reward_gain','pred_reward_gain','replica_change']);wr.writeheader()
        for row,y,v in zip(rows,t,pred):wr.writerow(dict(seed=row['seed'],case=row['case'],
           true_reward_gain=float(y),pred_reward_gain=float(v),replica_change=row['replica_change']))
    print('P33_CRITIC_HOLDOUT',json.dumps(output),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validation',nargs='+',type=Path,required=True)
    p.add_argument('--width',type=int,default=32);p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
