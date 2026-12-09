"""P34: physics-structured difference value predictor for complete D matrices.

Learns marginal *native paid Reward* from same-state, same-request A/B comparisons.
It is a **diagnostic surrogate** until held-out subtle moves are calibrated.
No learned critic is allowed to select online layouts in this version.
"""
from __future__ import annotations
import json,argparse,hashlib,time,math,csv
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
import numpy as np,torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from scipy.stats import spearmanr
from phase33.full_value import observe
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase32.position_credit import initialize,physical_context
from edge_joint import matched_service as native

EPS=1e-7
LABELS=[
    'replicas', 'replicas_demand_weighted', 'inverse_replicas_demand',
    'stage_cpu_mean', 'stage_cpu_p90', 'stage_cpu_variance',
    'best_service_cpu', 'cpu_load_l2', 'cpu_load_l3', 'cpu_load_max',
    'cpu_load_p90', 'cpu_load_var', 'cpu_load_min', 'cpu_load_entrop',
    'node_stage_colocation', 'node_load_cross',
    'ram_mean_fraction','ssd_mean_fraction','ram_max_fraction','ssd_max_fraction',
    'ram_variance','ssd_variance','ram_cpu_cov',
    'ingress_path', 'ingress_path_p90','chain_path','chain_path_p90',
    'stage_replica_variance','stage_replica_max','stage_coverage_regions',
    'traffic_weighted_cpu_count', 'traffic_weighted_capacity',
    'top_node_load_sum', 'shortest_service_spread',
]

def vector(ob,x):
    x=np.asarray(x,float).reshape(28,32)
    repl=x.sum(1)
    assert np.all(repl>=1)
    p=x/np.maximum(repl[:,None],EPS)
    rate=ob.stage_rate.numpy().astype(float)
    rate=rate/np.maximum(rate.sum(),EPS)
    sec=ob.cpu_seconds.numpy()
    cpu=ob.node_cpu.numpy()
    footprint=ob.footprint.numpy()
    cap=ob.capacity.numpy()
    path=ob.path.numpy()
    out=ob.output_mbit.numpy()
    origin=ob.stage_origin.numpy()
    origin/=np.maximum(origin.sum(1,keepdims=True),EPS)
    stagecpu=(p*sec).sum(1)
    varcpu=((sec-stagecpu[:,None])**2*p).sum(1)
    load=(p*sec*rate[:,None]).sum(0)
    used=(x.T@footprint)/np.maximum(cap,EPS)
    stageco=x.sum(0)
    ingress=np.einsum('kn,nm,km->k',origin,path,p)*out
    chains=np.asarray([(p[a]@path@p[b])*out[a] for a,b in ob.chain_edges],float)
    cr=np.asarray([rate[a] for a,b in ob.chain_edges],float)
    chn=(chains*cr) if len(chains) else np.zeros((1,),float)
    # Node competition and shared resources, rather than independent fastest sites.
    load_entrop=-np.sum(np.where(load>0,load*np.log(load+EPS),0))/max(np.sum(load),EPS)
    loadp=np.percentile(load,[90]);
    q=np.percentile(stagecpu,[90]);
    nodecpu_per_stage=(p*cpu[None,:]).sum(1)
    region=np.zeros((28,4))
    for z in range(4):region[:,z]=(x[:,8*z:8*(z+1)].sum(1)>0)
    # Speed-dispersion among deployed nodes indicates location alternatives.
    speed_spread=np.sqrt(np.maximum(varcpu,0.0))
    vals=[
        x.sum(), np.dot(repl,rate),np.dot(1/repl,rate),
        np.dot(stagecpu,rate),float(q[0]),np.dot(varcpu,rate),
        np.dot((sec*x+1e8*(1-x)).min(1),rate),
        np.sum(load**2),np.sum(load**3),np.max(load),float(loadp[0]),np.var(load),
        np.min(load),load_entrop,np.sum(stageco**2),np.dot(stageco,load),
        np.mean(used[:,0]),np.mean(used[:,1]),np.max(used[:,0]),np.max(used[:,1]),
        np.var(used[:,0]),np.var(used[:,1]),np.cov(used[:,0],load)[0,1],
        np.dot(ingress,rate),np.percentile(ingress,90),np.sum(chn),np.percentile(chn,90),
        np.var(repl),np.max(repl),np.dot(region.sum(1),rate),
        np.dot(repl*nodecpu_per_stage,rate),np.dot(nodecpu_per_stage,rate),
        np.sort(load)[-4:].sum(),np.dot(speed_spread,rate)
    ]
    assert len(vals)==len(LABELS)
    return np.asarray(vals,dtype=float)

def read_rows(paths):
    rows=[]
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():rows.append(json.loads(line))
    return rows

def prepare(rows):
    learner=initialize(20261113)
    orig=native.ROOT
    try:
        with TemporaryDirectory() as td,physical_context(learner,td,Path(td)):
            ob={c:observe(world(key(c))[1]) for c in sorted({int(r['case']) for r in rows})}
    finally:native.ROOT=orig
    f=[];labels=[];groups=[];spec=[]
    for row in rows:
        if not row.get('base_hex') or not row.get('candidate_hex'):raise ValueError('Missing actual layouts')
        o=ob[int(row['case'])]
        base=unpack(row['base_hex']);cand=unpack(row['candidate_hex'])
        assert base.shape==cand.shape==(28,32)
        f.append(vector(o,cand)-vector(o,base))
        labels.append(float(row['gain']))
        groups.append(int(row['case']))
        spec.append(dict(seed=int(row['seed']),case=int(row['case']),
            replica_change=int(cand.sum()-base.sum()),changed_cells=int((cand!=base).sum()),
            stage_count_change=int((cand.sum(1)!=base.sum(1)).sum()),
            gain=float(row['gain'])))
    return np.vstack(f),np.asarray(labels),np.asarray(groups),spec

def prediction_metrics(y,yp):
    y=np.asarray(y);yp=np.asarray(yp)
    valid=np.isfinite(y)&np.isfinite(yp)
    y=y[valid];yp=yp[valid]
    if len(y)==0:return dict(pairs=0)
    corr=spearmanr(y,yp).statistic if len(y)>2 and np.std(y)>1e-9 and np.std(yp)>1e-9 else float('nan')
    return dict(pairs=int(len(y)),mae_reward=float(np.mean(abs(y-yp))),
        sign_accuracy=float(np.mean(np.sign(y)==np.sign(yp))),
        spearman=float(corr),
        reward_abs_mean=float(np.mean(abs(y))),
        predicted_std=float(np.std(yp)))

def choose_alpha(X,y,groups,alpha_grid):
    logo=LeaveOneGroupOut()
    folds=list(logo.split(X,y,groups))
    records=[]
    for a in alpha_grid:
        errs=[];sign=[]
        for tr,va in folds:
            model=Pipeline([('scale',StandardScaler(with_mean=False)),('ridge',Ridge(alpha=a,fit_intercept=False))])
            model.fit(X[tr],y[tr]);v=model.predict(X[va]);errs.append(np.mean((v-y[va])**2));sign.append(np.mean(np.sign(v)==np.sign(y[va])))
        records.append(dict(alpha=a,logo_mse=float(np.mean(errs)),logo_sign=float(np.mean(sign))))
    best=min(records,key=lambda z:(z['logo_mse'],z['alpha']))
    return best['alpha'],records

def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    tr=read_rows(args.train);val=read_rows(args.validation)
    assert set(int(r['case']) for r in tr).isdisjoint(set(int(r['case']) for r in val))
    assert set(int(r['case']) for r in tr).issubset(set([978,979,980,981,982,983,988,989]))
    x,y,g,ms=prepare(tr)
    a,b,h,vs=prepare(val)
    grid=[.01,.1,1,10,100,1000]
    alpha,cvs=choose_alpha(x,y,g,grid)
    model=Pipeline([('scale',StandardScaler(with_mean=False)),('ridge',Ridge(alpha=alpha,fit_intercept=False))])
    model.fit(x,y)
    train_pred=model.predict(x); val_pred=model.predict(a)
    # Paired opposite-order and exact A==B zero-advantage sanity checks.
    assert np.max(abs(model.predict(-a)+model.predict(a)))<1e-10
    assert np.max(abs(model.predict(np.zeros_like(a))))<1e-12
    data=dict(train_cases=sorted(set(map(int,g))),validation_cases=sorted(set(map(int,h))),
              training_pairs=len(y),validation_pairs=len(b),
              selected_ridge_alpha=float(alpha),leave_case_out_cv=cvs,
              train=prediction_metrics(y,train_pred),validation=prediction_metrics(b,val_pred),
              validation_location_only=prediction_metrics(b[[i for i,s in enumerate(vs) if s['replica_change']==0]],val_pred[[i for i,s in enumerate(vs) if s['replica_change']==0]]),
              training_reward_is_native=True,original_physics_unchanged=True,
              uses_no_validation_for_alpha_selection=True,
              is_diagnostic_not_accepted_policy=True,feature_names=LABELS)
    (args.out/'metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with (args.out/'predictions.csv').open('w',newline='') as f:
        names=['seed','case','replica_change','changed_cells','stage_count_change','gain','prediction','abs_error','correct_sign']
        wr=csv.DictWriter(f,fieldnames=names);wr.writeheader()
        for row,pred in zip(vs,val_pred):
            wr.writerow({**row,'prediction':float(pred),'abs_error':float(abs(row['gain']-pred)),
                        'correct_sign':int(np.sign(row['gain'])==np.sign(pred))})
    (args.out/'coefficients.json').write_text(json.dumps({k:float(v) for k,v in zip(LABELS,model.named_steps['ridge'].coef_)},indent=2)+'\n')
    print('P34',json.dumps({k:v for k,v in data.items() if k in ('train','validation','validation_location_only','selected_ridge_alpha','training_pairs','validation_pairs')}),flush=True)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',nargs='+',type=Path,required=True)
    p.add_argument('--validation',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
