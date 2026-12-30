"""J0 paired online joint learning. Boot inputs contain no weights, optimizer or prior history."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import time

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from research.REBUILD192 import joint_direction, path_score
from research.REBUILD192.paired_runs import require
from simulation.catalog192 import draw, key, provision
from simulation.world192 import STEP, OUT
from training import jointclock192 as clocks
from training.learn192 import add_json, forecast_step, learn_response, vector, check_finite
from training.run192 import start, write


STEPS=36
RUNS={'joint0_check':(1932230,2),'joint0_a':(1932231,48)}
PANELS=tuple(range(19612000,19612004))
MODULES=('T','D','S')
RATE=.04


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def parameters(model):
    return np.concatenate((vector(model.t).numpy(),vector(model.d).numpy(),model.s))


@torch.no_grad()
def change(model,direction):
    old=parameters(model)
    require(direction.shape==old.shape and direction.dtype==old.dtype==np.float64 and
            np.isfinite(direction).all(),'invalid direction')
    widths=clocks.counts_of(model)
    new=old-RATE*direction
    require(np.isfinite(new).all(),'parameters')
    t,d,s=clocks.parts(new,widths)
    vector_to_parameters(torch.from_numpy(t.copy()),model.t.parameters())
    vector_to_parameters(torch.from_numpy(d.copy()),model.d.parameters())
    model.s=s.copy()
    np.testing.assert_array_equal(parameters(model),new)
    return dict(zip(MODULES,(float(np.linalg.norm(x)) for x in clocks.parts(new-old,widths)),strict=True))


def same_state(actual,expected):
    require(type(actual) is type(expected),'checkpoint types')
    if isinstance(expected,torch.Tensor):
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    elif isinstance(expected,dict):
        require(actual.keys()==expected.keys(),'checkpoint fields')
        for k,v in expected.items():
            same_state(actual[k],v)
    elif isinstance(expected,(list,tuple)):
        for a,b in zip(actual,expected,strict=True):
            same_state(a,b)
    else:
        require(actual==expected,'checkpoint value')


def save(folder,model,opt,u,seed):
    tmp=folder/f'w{u:05d}.tmp'
    path=tmp.with_suffix('.pt')
    require(not path.exists() and not tmp.exists(),'checkpoint exists')
    state=dict(variant='J0',u=u,seed=seed,actor=model.d.state_dict(),trigger=model.t.state_dict(),
        scheduler=torch.from_numpy(model.s),prediction=model.prediction.state_dict(),
        response=model.response.state(),counts=torch.from_numpy(model.counts),
        population=torch.from_numpy(model.population),forecast_optimizer=opt.state_dict(),
        policy=model.stamp(),torch_rng=torch.get_rng_state())
    torch.save(state,tmp)
    # Read-only serialization test, with no continuation path.
    checked=torch.load(tmp,weights_only=True,map_location='cpu')
    same_state(checked,state)
    tmp.rename(path)
    return sha(path)


def inputs(seed,u,pair):
    index=key('fit',seed,('joint-learning',u,pair))
    estate=provision(draw('fit',index))
    return estate,estate.exogenous(STEPS*STEP)


def collect(engine,model,pool,seed,u,repeat=False):
    policy=model.stamp()
    settings=[inputs(seed,u,i) for i in range(2)]
    require(settings[0][0].index!=settings[1][0].index,'system key collision')
    jobs=[pool.submit(clocks.rollout,engine,model,s,tape,side,seed)
          for s,tape in settings for side in (0,1)]
    episodes=[j.result() for j in jobs]
    if repeat:
        require(u==1,'repeat initialization')
        twin,_=clocks.fresh(seed)
        for i,e in enumerate(episodes):
            same=clocks.rollout(engine,twin,*settings[i//2],i%2,seed)
            clocks.check_duplicate(e,same)
    require(policy==model.stamp() and all(e.policy_id==policy for e in episodes),'batch version')
    pairs=list(zip(episodes[::2],episodes[1::2],strict=True))
    widths=clocks.counts_of(model)
    scores=[path_score.score_pair(a,b,t_width=widths[0],s_width=widths[2]) for a,b in pairs]
    return episodes,pairs,scores


def fit(model,opt,episodes):
    before=parameters(model)
    require(len(episodes)==4 and all(e.row['steps']==STEPS for e in episodes),'batch length')
    for a,b in zip(episodes[::2],episodes[1::2],strict=True):
        for k in ('opening','history'):
            np.testing.assert_array_equal(a.arrays[k],b.arrays[k])
    views=[SimpleNamespace(tape=e.arrays,row=e.row) for e in episodes]
    loss=learn_response(model.response,views,True)
    demand=forecast_step(model.prediction,opt,views,4)
    c=np.stack([e.arrays['history'][:STEP].sum((0,1)) for e in episodes[::2]])
    pop=np.stack([e.arrays['opening'].sum(0) for e in episodes[::2]])
    model.counts=np.concatenate([model.counts,c],axis=0)
    model.population=np.concatenate([model.population,pop],axis=0)
    require(len(model.counts)==len(model.population) and np.isfinite([loss,demand]).all(),'learning')
    check_finite(vector(model.prediction))
    np.testing.assert_array_equal(parameters(model),before)
    return dict(response_loss=loss,prediction_loss=demand)


def physical(episodes):
    rows=[e.row for e in episodes]
    require(len(rows)>0 and all(r['requests']>0 and r['steps']==STEPS for r in rows),'zero exposure')
    def total(k):
        return sum(r[k] for r in rows)
    cost=total('total')
    require(cost>0 and np.isfinite(cost),'total')
    bad=[r for r in rows if r['backlog']>10000 or r['elapsed_physical']>STEPS*7200+900]
    return dict(episodes=len(rows),requests=total('requests'),area=cost,
                raw_return=-cost/len(rows),delay=cost/total('requests'),failures=len(bad),
                severe=sum(r['backlog']>10000 for r in rows),peak=max(r['backlog'] for r in rows),
                flagged_area=sum(r['total'] for r in bad),calls=total('calls'),changes=total('changes'),
                D=total('calls')+len(rows),T=total('opportunities'),S=total('decisions'),
                S_free=total('free'),S_drain=sum(e.s_report['drain_free'] for e in episodes),
                ties=total('ties'),max_error=max(r['replay_error'] for r in rows),
                engine=total('engine_s'),copies=total('copies')/len(rows))


def measure(folder,u,episodes,scores):
    rows=[]
    for e in episodes:
        stamp=f"{u:05d}_{e.row['index']}_{e.s_arm}"
        entry=clocks.evidence(folder,'e'+stamp,e)
        entry.update(update=u,bounded=-e.row['delay']/(1+e.row['delay']))
        rows.append(entry)
    f=folder/f'g{u:05d}.npz'
    np.savez_compressed(f,**{k:np.stack([getattr(item,k) for item in scores])
        for k in ('raw','paired','raw_intervals','paired_intervals')})
    return rows,sha(f)


def train_step(folder,engine,model,opt,pool,seed,u,repeat):
    before=time.perf_counter()
    old=model.stamp()
    episodes,pairs,scores=collect(engine,model,pool,seed,u,repeat)
    seconds=time.perf_counter()-before
    widths=clocks.counts_of(model)
    direction,checks=joint_direction.combine(scores,widths)
    pressure=joint_direction.severe_projection(scores,pairs,widths)
    stats=physical(episodes)
    rows,sha_score=measure(folder,u,episodes,scores)
    require(old==model.stamp() and stats['max_error']<=1.e-7,'old distribution')
    drift=change(model,direction)
    loss=fit(model,opt,episodes)
    require(len(model.counts)==2*u,'past observation count')
    stamp=save(folder,model,opt,u,seed)
    for row in rows:
        add_json(folder/'episodes.jsonl',row)
    info=dict(update=u,previous=old,current=model.stamp(),weights=stamp,score_sha=sha_score,
              checks=checks,drift=drift,pressure=pressure,rollout_s=seconds,
              seconds=time.perf_counter()-before,**loss,**stats)
    add_json(folder/'updates.jsonl',info)
    print(u,'delay %.6g peak %d D %d T %d S %d seconds %.2f'%(
        stats['delay'],stats['peak'],stats['D'],stats['T'],stats['S'],info['seconds']),flush=True)
    return info

def cases(snapshot,initial):
    """Evaluation-only interventions. All other weights and physical estimates stay at endpoint."""
    from dataclasses import replace
    out={f'all{u}':v for u,v in snapshot.items()}
    end=snapshot[48]
    for name,field in zip(MODULES,('t','d','s'),strict=True):
        out['initial'+name]=replace(end,**{field:getattr(initial,field)})
    return out


def trend(rows):
    require(tuple(q['index'] for q in rows)==PANELS,'complete evaluation')
    groups=tuple(rows[0]['arms'])
    require(groups==('all0','all16','all48','initialT','initialD','initialS') and
            all(tuple(r['arms'])==groups for r in rows),'arms')
    outcome={}
    costs={}
    for k in groups:
        values=[r['arms'][k]['row'] for r in rows]
        costs[k]=np.asarray([r['total'] for r in values])
        n=sum(r['requests'] for r in values)
        outcome[k]=dict(requests=n,delay=float(costs[k].sum())/n,
            failed=sum(r['backlog']>10000 or r['elapsed_physical']>7200*STEPS+900 for r in values),
            calls=sum(r['calls'] for r in values),changes=sum(r['changes'] for r in values))
    signals={}
    for old,new in [('all0','all16'),('all16','all48')]+[(k,'all48') for k in groups[3:]]:
        gain=costs[old]-costs[new]
        wins=int((gain>0).sum())
        signals[old]=dict(new=new,saving=float(gain.sum())/outcome[new]['requests'],wins=wins,
            passes=bool(gain.sum()>0 and wins>=3 and outcome[new]['failed']<=outcome[old]['failed']))
    return dict(levels=outcome,changes=signals)


def validate(folder,engine,models,pool):
    alternatives=cases(models,models[0])
    rows=[]
    for index in PANELS:
        s=provision(draw('dev',index))
        tape=s.exogenous(STEPS*STEP)
        seed=key('dev',index,'eval')
        futures={tag:pool.submit(clocks.rollout,engine,m,s,tape,0,seed) for tag,m in alternatives.items()}
        arms={tag:j.result() for tag,j in futures.items()}
        require(len({(a.external_id,a.row['hash'],a.row['requests'],a.s_key) for a in arms.values()})==1,
                'external panel changed')
        for a in arms.values():
            for k in ('opening','history'):
                np.testing.assert_array_equal(a.arrays[k],arms['all0'].arrays[k])
        entries={tag:clocks.evidence(folder,f'dev_{index}_{tag}',arm) for tag,arm in arms.items()}
        rows.append(dict(index=index,arms=entries))
        write(folder/f'dev_{index}.json',rows[-1])
        del arms,futures
    result=trend(rows)
    write(folder/'development.json',result)
    return result


def pilot_guard(seed):
    if seed==1932231:
        folder=OUT/'joint0_check'
        result=json.loads((folder/'summary.json').read_bytes())
        prior=json.loads((folder/'design.json').read_bytes())
        require(result['updates']==2 and result['repeat'] and result['max_error']<=1.e-7
                and min(result['nonzero'].values())==2 and prior['seed']==1932230 and
                prior['modules']==hashes(),'engineering check first')


def hashes():
    return {p.name:sha(p) for p in (Path(__file__),Path(clocks.__file__),
               Path(joint_direction.__file__),Path(path_score.__file__),Path('research/REBUILD192/JOINT0.md'))}


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True,choices=tuple(RUNS))
    cli.add_argument('--workers',type=int,required=True,choices=(1,2,3,4))
    args=cli.parse_args(argv)
    seed,budget=RUNS[args.run]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pilot_guard(seed)
    folder=start(args)
    t=time.perf_counter()
    engine=clocks.snapshot(folder)
    model,opt=clocks.fresh(seed)
    repeat=budget==2
    initial=save(folder,model,opt,0,seed)
    write(folder/'design.json',dict(seed=seed,budget=budget,steps=STEPS,rate=RATE,panels=PANELS,
          repeat_first_batch=repeat,init=initial,modules=hashes(),widths=clocks.counts_of(model)))
    snapshots={0:deepcopy(model)}
    results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in range(1,budget+1):
            v=train_step(folder,engine,model,opt,pool,seed,u,repeat and u==1)
            results.append(v)
            if u in (16,48):
                snapshots[u]=deepcopy(model)
        wall=time.perf_counter()-t
        panel=None if repeat else validate(folder,engine,snapshots,pool)
    def total(k):
        return sum(r[k] for r in results)
    steps={k:sum(r['drift'][k]>0 for r in results) for k in MODULES}
    outcome=(None if repeat else min(steps.values())==budget and
             all(panel['changes'][k]['passes'] for k in ('all0','all16')))
    write(folder/'summary.json',dict(updates=len(results),nonzero=steps,repeat=repeat,seed=seed,
        max_error=max(v['max_error'] for v in results),delay=total('area')/total('requests'),
        flagged_share=total('flagged_area')/total('area'),episodes=total('episodes'),
        failures=total('failures'),requests=total('requests'),T=total('T'),S=total('S'),
        S_drain=total('S_drain'),D=total('D'),changes=total('changes'),
        early_improvement=outcome,training_s=wall,wall_s=time.perf_counter()-t))
    print(args.run,'finished',steps,outcome,flush=True)
