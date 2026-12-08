"""Rebuild the policy-independent delay floor for original, continuously trained trajectories."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from edge_d.physical import hasharr
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from research.DST_ARCHITECTURE_AUDIT.physical_floor import IngressSimulator,GA_MATRIX,decode_matrix
from research.FACTUAL_DST.summarize import native_continuous_gs
from scripts import exp115_train
from scripts.prepare_joint_inputs import prepare

SEEDS=(20261113,20261117)


def load_lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def reconstruct(part,index,n,spec):
    case=exp115_train.make_case(20261113,part,index,h=n)
    env=native._world(case,spec)
    world=env.w
    sim=IngressSimulator(world,decode_matrix(GA_MATRIX,(env.K,env.N)),scheduler=None,collect=False)
    solo=solo_delay_bounds(world,np.ones((env.K,env.N),dtype=bool))
    radio=world.stages[[chain[0] for chain in world.c.services],1][None,:]/world.nodes[:,3][:,None]
    fee_units=((env.spec[:,None,:]/env.capacity[None,:,:]).sum(axis=2)*env.cost['resource_normalizer']/env.N).min(axis=1).sum()
    bounds=[0]
    rows=[]
    for i in range(n):
        start=24.*i
        arrivals=world.arrivals(start,start+24.,None)
        bounds.append(bounds[-1]+len(arrivals))
        rows.append(dict(case=case['id'],part=part,index=index,period=i+1,trace_sha256=hasharr(arrivals),
                         requests=len(arrivals)))
        sim.add_arrivals(arrivals)
        sim.run_until(start+24.)
        if i+1<n:
            world.advance()
            world.t=start+24.
    sim.run_until(n*24+env.tail)
    if sim.active_requests:raise RuntimeError('Incomplete independent ingress simulation')
    for i,r in enumerate(rows):
        ingress,delay,solo_part=[],[],[]
        for req in sim.requests[bounds[i]:bounds[i+1]]:
            a=req.arrival
            own=req.first_ready-a.time
            chain=solo[a.access,a.service]-radio[a.access,a.service]
            scored=min(own+chain,(i+1)*24+env.tail-a.time+env.failure_penalty)
            ingress.append(own);solo_part.append(chain);delay.append(scored)
        w=env.cost['delay_weight']
        mean_delay=float(np.mean(delay)) if delay else 0.
        fixed_min_cost=fee_units*(env.cost['holding_weight']+(env.cost['switch_weight'] if i==0 else 0))
        r.update(ingress_ms=1000*(np.mean(ingress) if ingress else 0),
                 unloaded_chain_ms=1000*(np.mean(solo_part) if solo_part else 0),
                 exogenous_floor_ms=1000*mean_delay,delay_weight=w,
                 exogenous_reward_component=-w*mean_delay,minimum_fee=fixed_min_cost,
                 upper_reward=-w*mean_delay-fixed_min_cost)
    return rows


def history(folders,source,part,index,n):
    if part=='DS':
        return source[(index-4)*8:(index-3)*8]
    return load_lines(folders/f'timing.{index}.jsonl')


def main(root,original):
    root.mkdir(exist_ok=True,parents=True)
    prepare()
    native.install('multi')
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    paths={s:original/'training/workers/paired'/str(s) for s in SEEDS}
    sources={s:load_lines(folder/'native.jsonl') for s,folder in paths.items()}
    assert all(len(v)==42*8 for v in sources.values())
    result=[]
    with TemporaryDirectory(dir=root) as temp:
        native.ROOT=Path(temp)
        for part,index,n in ([('DS',i,8) for i in range(4,46)]+[('T',0,168),('T',1,168)]):
            floor=reconstruct(part,index,n,spec)
            for seed in SEEDS:
                obs=history(paths[seed],sources[seed],part,index,n)
                if part=='DS':
                    episode=json.loads((original/'training/episodes/paired'/str(seed)/'training'/f'ds_{index:04}.json').read_bytes())
                    gs=[v['training_gs'] for v in episode['rows']]
                else:
                    gs=[native_continuous_gs(index,p) for p in range(1,n+1)]
                for factual,base,clock in zip(obs,floor,gs,strict=True):
                    if any(factual[k]!=base[k] for k in ('requests','trace_sha256','period')):
                        raise ValueError(f'Training demands differ: {seed} {part} {index} {clock}')
                    mean=1000*factual['e2e_penalized']
                    fee=factual['holding_cost']+factual['switch_cost']
                    reward=factual['reward_raw']
                    if (mean+1e-7<base['exogenous_floor_ms'] or reward>base['upper_reward']+1e-8 or
                            abs(reward+base['delay_weight']*mean/1000+fee)>1e-8):
                        raise ValueError('Physical relaxation or accounting failed')
                    result.append(dict(**base,gs=clock,seed=seed,phase=('DS' if part=='DS' else 'T'),
                        stage=('33–64' if clock<=64 else '65–96' if clock<=96 else '97–368' if clock<=368 else '369–704'),
                        reward=reward,mean_ms=mean,fee=fee,backlog_out=factual['backlog_out'],
                        censored=factual['censored'],action=factual['action'],
                        reward_after_floor=reward-base['exogenous_reward_component']))
    df=pd.DataFrame(result).sort_values(['seed','gs'])
    for _,x in df.groupby('seed'):
        assert list(x.gs)==list(range(33,705))
    df.to_csv(root/'training_windows_with_exogenous_floor.csv',index=False)
    rows=[]
    for key,x in df.groupby(['stage','phase','seed']):
        raw=x.reward;exo=x.exogenous_reward_component;res=x.reward_after_floor
        rows.append(dict(stage=key[0],phase=key[1],seed=int(key[2]),windows=len(x),raw_sd=raw.std(),
             exogenous_sd=exo.std(),residual_sd=res.std(),fixed_coefficient_variance_reduction=1-res.var()/raw.var(),
             correlation_with_exogenous_component=raw.corr(exo),request_count_correlation=raw.corr(x.requests),
             fee_sd=x.fee.std(),censored=int(x.censored.sum()),mean_reward=raw.mean(),mean_ms=x.mean_ms.mean(),
             mean_residual=res.mean()))
    pd.DataFrame(rows).to_csv(root/'training_phase_statistics.csv',index=False)
    jumps=[]
    for key,x in df.groupby(['seed','case']):
        x=x.sort_values('period')
        for (_,a),(_,b) in zip(x.iloc[:-1].iterrows(),x.iloc[1:].iterrows()):
            jumps.append(dict(seed=key[0],case=key[1],phase=a.phase,prior_gs=a.gs,next_gs=b.gs,
                              previous_reward=a.reward,next_reward=b.reward,next_ceiling=b.upper_reward,
                              decline=b.reward<a.reward,unavoidable_decline=b.upper_reward<a.reward-1e-8))
    pd.DataFrame(jumps).to_csv(root/'adjacent_windows.csv',index=False)
    (root/'verified.json').write_text(json.dumps(dict(seeds=SEEDS,physical_cases=44,
            first_gs=33,last_gs=704,unique_windows=672,matched_training_rows=len(df),all_trace_digests_match=True),indent=2))
    print('Verified',len(df),'native training windows using independent physical input hashes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    a=p.parse_args()
    main(a.root.resolve(),a.original.resolve())
