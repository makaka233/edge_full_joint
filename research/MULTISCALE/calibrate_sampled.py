"""State-matched short-horizon calibration of native stratified probes.

The EXACT reference continuously executes eight 24-second cells (192s)
with the same exogenous records as sampled cells; the sampled alternative
runs 4 independent native windows. Exact queues span cell boundaries.

This validates a 192s slice only, NOT all 7200 physical seconds. Failed
congested cases must be kept as evidence, never converted into D/T labels.
"""
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import argparse,json
import numpy as np
import torch

from edge_joint.multiscale.representative import RegenerativeGate
from research.MULTISCALE.representative_native import run_probe


def match_one(seed:int, *, pressure:float=1., out=None):
    from scripts.prepare_joint_inputs import prepare
    from scripts.train_paired_joint import configure
    from scripts.exp115_train import make_case
    from edge_joint import matched_service as native
    from edge_joint.adaptive_physics import PeriodSimulator
    from edge_joint.adaptive_training import request_metrics
    from edge_d.user_lifecycle import LifecycleDemandWorld
    from research.D_LEARNED.policy import install,decode_scores
    from edge_joint.matched_service import key
    prepare()
    configure(Path(out or 'runs/results/MULTISCALE_CALIBRATION')/f'private_{seed}_{pressure}')
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    L=native.Learners(seed);install(L)
    case=make_case(seed,'T',0,168)
    env=native.world(case,candidate)
    env.w.scale*=float(pressure)
    env.w.t=0.
    # Match the *sampled* zero-update behavior layout used in the training
    # runner, not an unrelated deterministic mean decode (historically 28 vs
    # 400+ replicas under different inference modes).
    with torch.no_grad():
        dmean=L.d(env)
        rng=np.random.default_rng(key(seed,'stage8','Ddraw'))
        scores=dmean+L.cfg.sigma*torch.as_tensor(
            rng.normal(size=dmean.shape),dtype=dmean.dtype)
        layout=decode_scores(env,scores.numpy()).matrix
    exact=PeriodSimulator(env,layout,L.s.scheduler(np.random.default_rng(0),0.),1,L.s.version,False,
                          observe_placement=True)
    exact.scheduler_observation=getattr(L.s,'observe_dispatch',None)
    # 8 independently identified Poisson increments, all replayed EXACTLY in
    # selected probe windows. S is greedy/frozen to avoid behavior-RNG drift.
    chunks=[]
    for sub in range(8):
        start=sub*24.
        arrivals=LifecycleDemandWorld.arrivals(env.w,start,start+24.,
             np.random.default_rng(key(seed,'REPRESENTATIVE-V1','arrival',0,sub)))
        chunks.append(arrivals)
        exact.add_arrivals(arrivals)
    exact.run_until(192.+env.tail)
    exact.verify()
    fully=[];censored=0;all_n=0
    for i,arrivals in enumerate(chunks):
        by_time=[r for r in exact.requests if i*24.<=r.arrival.time<(i+1)*24.]
        if len(arrivals)!=len(by_time):raise AssertionError('Reference lost an exogenous request')
        m=request_metrics(by_time,(i+1)*24.+env.tail,env.failure_penalty)
        all_n+=len(arrivals)
        if len(arrivals):fully.extend(m['penalized_delays'])
        censored+=len(m['censored'])
    exact_mean=float(np.mean(fully)) if fully else None
    exact_p99=float(np.quantile(fully,.99)) if fully else None
    # Four of eight mutually disjoint 24s sampling cells. Their original
    # arrivals and actual physical simulation rules are identical to reference.
    g=RegenerativeGate(horizon=192.,micro_seconds=24.,minimum=4,maximum=4,
       max_utilization=.95,max_ci_halfwidth_seconds=.080,min_requests=100)
    pp=[];observations=[]
    for ix,sub in enumerate((0,2,4,6)):
        fn=L.s.scheduler(np.random.default_rng(0),0.)
        if hasattr(L.s,'observe_dispatch'):fn.observe_dispatch=L.s.observe_dispatch
        p,_,info=run_probe(env,layout,fn,gs=0,index=ix,start=sub*24.,
                        seconds=24.,seed=seed,policy_version=L.s.version,record_s=False)
        pp.append(p);observations.append(dict(sub=sub,**asdict(p),info=info))
    estimate=g.evaluate(pp,start=0.,holding_cost=0.,switching_cost=0.,delay_weight=1.)
    error=(abs(estimate.mean_e2e_seconds-exact_mean) if exact_mean is not None and
           estimate.mean_e2e_seconds is not None else None)
    return dict(kind='independent_192s_state_matched_original_CPU_policy_and_wired_KKT_calibration',seed=seed,
        demand_multiplier=float(pressure),duration_seconds=192,
        exact_arrivals=all_n,exact_censored=censored,exact_penalized_mean=exact_mean,
        exact_p99=exact_p99,exact_active_after_tail=exact.active_requests,
        estimate=asdict(estimate),error_mean_seconds=error,
        holds_for_full_7200=False,no_guaranteed_p99_error_bound=True,
        tested_state_only=True,probe_cells=[0,2,4,6],observations=observations)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--seeds',type=int,nargs='+',default=[13,17])
    a.add_argument('--factors',type=float,nargs='+',default=[1.0,1.35])
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    v=[]
    for pressure in args.factors:
        for seed in args.seeds:
            x=match_one(seed,pressure=pressure,out=args.out.parent)
            v.append(x)
            print('calibrated',seed,pressure,'error',x['error_mean_seconds'],
                 'eligible',x['estimate']['status'],flush=True)
    output=dict(cases=v,states=len(v),source='original_native_configured_CPU_and_wired_KKT_full_192s_paired',
        verified_7200s=False,full_macro_reward_certified=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
