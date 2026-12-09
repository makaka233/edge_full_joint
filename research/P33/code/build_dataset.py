"""Collect repeatable true physical-Reward pairs for P33, never from test cases.

Historical P32 raw pairs may be imported as extra train-only data, but this
script does not depend on them. No optimization during replay; training pairs
are sampled independently of the physical outcomes.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok
from research.D_LEARNED.policy import decode_scores
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase32.position_credit import initialize,physical_context,replay,save


def matrix_hex(x):
    return np.packbits(np.asarray(x,dtype=np.uint8).reshape(-1)).tobytes().hex()


def sample_layout(env,base,rng,index):
    """Sample add/removal/location moves without consulting any Reward or optimizer.

    Some proposals have multiple same-stage swaps, exposing node competition.
    *No* requirement that stage counts are preserved during inference.
    """
    candidate=base.copy();usage=candidate.T@env.spec
    rates=env.w.node_demand().sum(0)[env.w.stage_service]
    probs=np.sqrt(rates.clip(min=1e-6));probs/=probs.sum()
    changes=[]
    nmove=(1,4,8,12)[index%4]
    for j in range(nmove):
        kind=('swap','swap','add','swap','remove')[(index+j)%5]
        success=False
        for trial in range(200):
            k=int(rng.choice(env.K,p=probs))
            present=np.flatnonzero(candidate[k]);absent=np.flatnonzero(~candidate[k]);
            ok=absent[np.all(usage[absent]+env.spec[k]<=env.capacity[absent]+1e-9,axis=1)]
            if kind=='add' and not len(ok):continue
            if kind=='remove' and len(present)<=1:continue
            if kind=='swap' and not len(ok):continue
            src=None;dst=None
            if kind!='add':src=int(rng.choice(present))
            if kind!='remove':dst=int(rng.choice(ok))
            if src is not None:candidate[k,src]=0;usage[src]-=env.spec[k]
            if dst is not None:candidate[k,dst]=1;usage[dst]+=env.spec[k]
            changes.append(dict(kind=kind,stage=k,src=src,dst=dst))
            success=True;break
        if not success:continue
    assert candidate.any(1).all() and capacity_ok(candidate,env.spec,env.capacity)
    assert not np.array_equal(candidate,base)
    return candidate,changes


def run(seed, cases, pairs, windows, out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    learner=initialize(seed)
    rng=np.random.default_rng(native.key(seed,'P33-matrix-value-data-v1'))
    original=native.ROOT
    collected=[];cache={};start=time.monotonic()
    try:
        with TemporaryDirectory() as td:
            with physical_context(learner,td,out):
                for i in range(pairs):
                    case=cases[i%len(cases)]
                    _,env=world(key(case))
                    with torch.no_grad():
                        baseline=decode_scores(env,learner.d(env).numpy()).matrix
                    candidate,moves=sample_layout(env,baseline,rng,i)
                    h=matrix_hex(baseline)
                    if (case,h) not in cache:
                        cache[(case,h)]=replay(learner,baseline,case,windows,seed)
                        save(out,f'base-{case}-{seed}',cache[(case,h)])
                    a=cache[(case,h)]
                    b=replay(learner,candidate,case,windows,seed)
                    assert a['trace']==b['trace'],('REQUESTS_MISMATCH',seed,case,i)
                    bb=save(out,f'candidate-{i+1:03d}',b)
                    row=dict(seed=seed,case=case,index=i+1,windows=windows,base_hex=h,
                        candidate_hex=matrix_hex(candidate),moves=moves,
                        base_reward=a['reward'],candidate_reward=b['reward'],
                        gain=b['reward']-a['reward'],base_e2e=a['e2e_ms'],candidate_e2e=b['e2e_ms'],
                        holding_delta=b['holding']-a['holding'],switching_delta=b['switching']-a['switching'],
                        censored_base=a['censored'],censored_candidate=b['censored'],
                        drops_base=a['drops'],drops_candidate=b['drops'],
                        request_trace_sha256=hashlib.sha256(repr(a['trace']).encode()).hexdigest(),
                        raw_file=f'candidate-{i+1:03d}-H{case}-raw.json')
                    collected.append(row)
                    with (out/'pairs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    print('PAIR',seed,i+1,'case',case,'cells',(candidate!=baseline).sum(),'gain',round(row['gain'],5),
                          'e2e',round(row['candidate_e2e']-row['base_e2e'],4),
                          'elapsed',round(time.monotonic()-start,1),flush=True)
    finally:native.ROOT=original
    (out/'receipt.json').write_text(json.dumps(dict(seed=seed,completed_pairs=len(collected),cases=cases,
        windows=windows,seconds=time.monotonic()-start,no_physics_modifications=True,all_failed_samples_kept=True),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--cases',nargs='+',type=int,default=[978,979,980,981,982,983]);p.add_argument('--pairs',type=int,default=24)
    p.add_argument('--windows',type=int,default=4);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();run(args.seed,args.cases,args.pairs,args.windows,args.out)
