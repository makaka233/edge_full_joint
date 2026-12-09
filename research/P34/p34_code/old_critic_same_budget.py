"""Train a COMPLETE-matrix value estimator on paired native physical Reward.

No held-out demand is used for training or checkpoint selection. The critic
is a surrogate; frozen independent physical evaluation remains authoritative.
"""
from __future__ import annotations
import argparse,csv,json,time,random
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from phase33.full_value import CompleteMatrixValue,observe,matrix_features
from phase32.position_credit import initialize,physical_context
from phase26.eval.run import unpack,world
from phase29.eval.study import key
from edge_joint import matched_service as native


def read_pairs(paths):
    rows=[]
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():continue
            r=json.loads(line)
            assert 0 < r['windows']<=8
            assert r['case'] in range(978,990) or r['case']>=1000, f'Unexpected case {r["case"]}'
            # Old and newly sampled P33 physical pairs are both genuine.
            assert r.get('base_hex') and r.get('candidate_hex')
            rows.append(r)
    return rows


def pack_features(obs, x):
    features=matrix_features(obs,torch.tensor(x.astype(float),dtype=torch.float32))
    return tuple(t.detach() for t in features),torch.tensor(x.astype(float),dtype=torch.float32)


def pack_dataset(rows):
    envs={};bycase={}
    for case in sorted(set(int(r['case']) for r in rows)):
        _,env=world(key(case))
        envs[case]=env;bycase[case]=observe(env)
    groups=[]
    for row in rows:
        case=int(row['case']);obs=bycase[case]
        x=unpack(row['base_hex']); y=unpack(row['candidate_hex'])
        assert x.any(1).all() and y.any(1).all()
        fa,xa=pack_features(obs,x);fb,xb=pack_features(obs,y)
        groups.append((fa,xa,fb,xb,float(row['gain'])*100))
    def stack(group):
        a=[torch.stack([x[0][i] for x in group]) for i in range(4)]
        b=[torch.stack([x[2][i] for x in group]) for i in range(4)]
        return a,torch.stack([x[1] for x in group]),b,torch.stack([x[3] for x in group]),torch.tensor([x[4] for x in group])
    return stack(groups)


def train(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    rows=read_pairs(args.train)
    validation=read_pairs(args.validation)
    if not rows or not validation:raise RuntimeError('Need real train and independent calibration pairs')
    assert all(r['case']<1000 for r in rows), 'Never train the critic on fresh holdout H>=1000'
    assert set(r['case'] for r in rows).isdisjoint(set(r['case'] for r in validation)), 'Case overlap between critic train and validation'
    learner=initialize(20261113)
    native_root=native.ROOT
    with TemporaryDirectory() as td:
        with physical_context(learner,td,args.out):
            tr=pack_dataset(rows);va=pack_dataset(validation)
    native.ROOT=native_root
    result=[];models=[]
    for nnseed in range(args.ensemble):
        torch.manual_seed(41000+nnseed)
        model=CompleteMatrixValue(width=args.width)
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.decay)
        tr_a,tr_x,tr_b,tr_y,tr_delta=tr
        val_a,val_x,val_b,val_y,val_delta=va
        t0=time.monotonic();train_curve=[]
        for it in range(args.steps):
            model.train();optimizer.zero_grad(set_to_none=True)
            pred=model.forward_features(*tr_b,tr_y)-model.forward_features(*tr_a,tr_x)
            loss=torch.nn.functional.smooth_l1_loss(pred,tr_delta,beta=.3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
            optimizer.step()
            if it%50==0 or it==args.steps-1:train_curve.append(dict(step=it+1,loss=float(loss.item())))
        model.eval()
        with torch.no_grad():
            y_tr=(model.forward_features(*tr_b,tr_y)-model.forward_features(*tr_a,tr_x)).numpy()
            y_va=(model.forward_features(*val_b,val_y)-model.forward_features(*val_a,val_x)).numpy()
        t_tr=tr_delta.numpy();t_va=val_delta.numpy()
        def stats(y,truth):
            from scipy.stats import spearmanr
            corr=float(spearmanr(y,truth).statistic) if len(y)>2 else float('nan')
            return dict(mae_reward=float(np.mean(np.abs(y-truth))/100),
                sign_accuracy=float(np.mean(np.sign(y)==np.sign(truth))),
                spearman=corr,pairs=len(y),
                target_abs_mean_reward=float(np.mean(np.abs(truth))/100),
                predicted_std_reward=float(np.std(y)/100))
        score=dict(model_seed=nnseed,train=stats(y_tr,t_tr),validation=stats(y_va,t_va),training_curve=train_curve,
            elapsed_seconds=time.monotonic()-t0)
        result.append(score)
        torch.save(model.state_dict(),args.out/f'critic_{nnseed}.pt')
        models.append(model)
        print('CRITIC',nnseed,'train',score['train'],'calibration_validation',score['validation'],flush=True)
    (args.out/'metrics.json').write_text(json.dumps(dict(training_cases=sorted(set(r['case'] for r in rows)),validation_cases=sorted(set(r['case'] for r in validation)),
        n_train=len(rows),n_calibration_validation=len(validation),models=result,
        no_holdout_training=True,architecture='complete-layout aggregate stage+node+cell plus co-location, mean physical Reward delta'),indent=2)+'\n')
    # Exact, inspectable pairwise predicted-vs-physical records.
    with (args.out/'validation_predictions.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['seed','case','true_gain','pred_gain_0','pred_gain_1','pred_gain_2']);writer.writeheader()
        for j,row in enumerate(validation):
            d={'seed':row['seed'],'case':row['case'],'true_gain':row['gain']}
            for i,model in enumerate(models):
                with torch.no_grad(): d[f'pred_gain_{i}']=float((model.forward_features(*[z[j] for z in va[2]],va[3][j])-model.forward_features(*[z[j] for z in va[0]],va[1][j])).item()/100)
            writer.writerow(d)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',nargs='+',type=Path,required=True)
    p.add_argument('--validation',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--ensemble',type=int,default=3)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--width',type=int,default=32)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--decay',type=float,default=0.0001)
    a=p.parse_args();train(a)
