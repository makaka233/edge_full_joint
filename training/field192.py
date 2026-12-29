"""Controlled from-zero unit-exposure experiment for the signed ContextActor.

H3 remains immutable. All simulation, sampling, gradients, physical accounting,
serialization and evaluation are the same functions called by H3. Separating
the loop explicitly avoids changing either live training or sealed evaluators.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from simulation.catalog192 import key, draw, provision
from simulation.world192 import STEP
from training.agent192 import ContextActor, Forecast, Response
from training.learn192 import (add_json, vector, check_finite, save, rollout,
                               optimize, learn_response, forecast_step)
from training.run192 import start, write


def initial(seed):
    torch.manual_seed(seed)
    actor = ContextActor()
    torch.manual_seed(key('fit',seed,'forecast'))
    network = Forecast()
    opt = torch.optim.AdamW(network.parameters(),lr=.008,weight_decay=0.)
    response = Response()
    response.extend = True
    response.work = True
    response.scale = response.unit = False
    return actor, network, opt, response


def draw_batch(settings, pool, step, actor, network, response):
    jobs = []
    for i in range(settings.pairs):
        index=key('fit',settings.seed,('estate',step,i))
        s=provision(draw('fit',index))
        tape=s.exogenous(STEP*settings.steps)
        for arm in (0,1):
            jobs.append(pool.submit(rollout,s,tape,actor,network,response,step,arm,settings))
    return [f.result() for f in jobs]


def train(settings):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=start(settings)
    t0=time.perf_counter()
    actor,network,opt,response=initial(settings.seed)
    save(folder,0,actor,network,opt,response,settings.seed)
    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        for u in range(1,settings.updates+1):
            t=time.perf_counter()
            episodes=draw_batch(settings,pool,u,actor,network,response)
            for e in episodes:
                suffix=f"{u:05d}_{e.row['index']}_{e.row['arm']}"
                np.savez_compressed(folder/f'e{suffix}.npz',**e.tape)
                add_json(folder/'episodes.jsonl',e.row)
            forward=time.perf_counter()-t
            direction,stats=optimize(actor,episodes)
            before=vector(actor)
            vector_to_parameters(before-settings.lr*direction,actor.parameters())
            check_finite(vector(actor))
            stats['delta']=float((before-vector(actor)).norm())
            stats['physics_loss']=learn_response(response,episodes,True)
            stats['demand_loss']=forecast_step(network,opt,episodes,4)
            save(folder,u,actor,network,opt,response,settings.seed)
            delay=sum(e.row['total'] for e in episodes)/sum(e.row['requests'] for e in episodes)
            stats.update(update=u,delay=delay,mean_reward=np.mean([e.row['reward'] for e in episodes]),
                peak=max(e.row['backlog'] for e in episodes),copies=np.mean([e.row['copies'] for e in episodes]),
                rates=np.mean([e.rate.sum((1,2)) for e in episodes]),seconds=time.perf_counter()-t,
                rollouts=forward,cumulative=time.perf_counter()-t0)
            add_json(folder/'updates.jsonl',stats)
            print(u,'cost %.5g peak %d reward %.3f copies %.1f wall %.2f'%
                    (delay,stats['peak'],stats['mean_reward'],stats['copies'],stats['seconds']),flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-t0,updates=settings.updates,
        episodes=settings.updates*settings.pairs*2,deployments=settings.updates*settings.pairs*2*settings.steps))


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    for k in ('seed','steps','updates','workers','pairs'):
        p.add_argument('--'+k,type=int,required=True)
    # Existing independent checkpoint validation explicitly verifies these switches.
    for k in ('extend','metered','work','context'):
        p.add_argument('--'+k,action='store_true',required=True)
    args=p.parse_args(argv)
    if not 1<=args.steps<=336 or min(args.pairs,args.updates,args.workers)<1:raise ValueError('budget')
    args.factor=False
    args.lr=.04
    train(args)
