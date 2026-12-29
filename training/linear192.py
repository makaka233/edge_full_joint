"""Fresh, low-dimensional Actor control for the locked H3 policy study.

The forecast, measured response, exact conditional sampler and policy gradient
are shared functions. There is no checkpoint path into train().
"""
import argparse, hashlib, json, math, time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn.utils import vector_to_parameters
from simulation.catalog192 import draw,provision,key,M
from simulation.world192 import OUT,STEP
from training.agent192 import Forecast,Response
from training.run192 import start,write
from training.learn192 import (add_json,vector,rollout,optimize,check_finite,save,
                              learn_response,forecast_step)

STAMP=dict(params=30,scale=False,extend=True,metered=True)
STAMP['class']='LinearActor'

class LinearActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.static=nn.Parameter(torch.empty(18).uniform_(-1/math.sqrt(18*16),1/math.sqrt(18*16)))
        self.dynamic=nn.Parameter(torch.empty(11).uniform_(-1/math.sqrt(32),1/math.sqrt(32)))
        self.stop=nn.Parameter(torch.empty(1).uniform_(-.25,.25))
        self.double()

    def forward(self,z):
        b=(z@self.static).flatten()-math.log(z.shape[1])
        w=self.dynamic.expand(b.numel(),-1)
        return torch.cat((b,self.stop)),torch.cat((w,w.new_zeros(1,w.shape[1])))

def fresh(seed):
    torch.manual_seed(seed)
    actor=LinearActor()
    torch.manual_seed(key('fit',seed,'forecast'))
    fore=Forecast()
    resp=Response()
    resp.extend=True
    resp.work=False
    return actor,fore,resp

def directory(a):
    path=start(a)
    write(path/'policy.json',STAMP)
    return path

def train(a):
    a.factor=False
    if not (1<=a.steps<=336 and a.pairs>=1 and a.updates>=1 and a.lr==.04):
        raise ValueError('bad control budget')
    d=directory(a)
    t0=time.perf_counter()
    actor,fore,resp=fresh(a.seed)
    opt=torch.optim.AdamW(fore.parameters(),lr=.008,weight_decay=0.)
    save(d,0,actor,fore,opt,resp,a.seed)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for u in range(1,a.updates+1):
            t=time.perf_counter()
            jobs=[]
            for i in range(a.pairs):
                s=provision(draw('fit',key('fit',a.seed,('estate',u,i))))
                tape=s.exogenous(STEP*a.steps)
                for arm in (0,1):
                    jobs.append(pool.submit(rollout,s,tape,actor,fore,resp,u,arm,a))
            episodes=[j.result() for j in jobs]
            for e in episodes:
                np.savez_compressed(d/f"e{u:05d}_{e.row['index']}_{e.row['arm']}.npz",**e.tape)
                add_json(d/'episodes.jsonl',e.row)
            forward=time.perf_counter()-t
            direction,stats=optimize(actor,episodes)
            before=vector(actor)
            vector_to_parameters(before-a.lr*direction,actor.parameters())
            check_finite(vector(actor))
            stats['delta']=float((before-vector(actor)).norm())
            stats['physics_loss']=learn_response(resp,episodes,True)
            stats['demand_loss']=forecast_step(fore,opt,episodes,4)
            save(d,u,actor,fore,opt,resp,a.seed)
            D=sum(e.row['total'] for e in episodes)/sum(e.row['requests'] for e in episodes)
            stats.update(update=u,delay=D,mean_reward=np.mean([e.row['reward'] for e in episodes]),
                peak=max(e.row['backlog'] for e in episodes),copies=np.mean([e.row['copies'] for e in episodes]),
                rates=np.mean([e.rate.sum((1,2)) for e in episodes]),seconds=time.perf_counter()-t,
                rollouts=forward,cumulative=time.perf_counter()-t0)
            add_json(d/'updates.jsonl',stats)
            print(u,'all %.5g peak %d wall %.2f'%(D,stats['peak'],stats['seconds']),flush=True)
    write(d/'summary.json',dict(wall=time.perf_counter()-t0,updates=a.updates,
          episodes=a.updates*a.pairs*2,deployments=a.updates*a.pairs*2*a.steps))

def get(src,step,*,snapshot=False):
    if not src.isidentifier() or step<0:raise ValueError('source')
    folder=OUT/src
    if json.loads((folder/'policy.json').read_text('utf8'))!=STAMP:raise ValueError('wrong policy')
    if not (folder/'summary.json').is_file() and not snapshot:raise ValueError('incomplete run')
    argv=json.loads((folder/'run.json').read_text('utf8'))['argv']
    if argv[1:5]!=['study192','controls','shared','learn']:raise ValueError('training source required')
    seed=int(argv[argv.index('--seed')+1])
    with (folder/'updates.jsonl').open('rb') as log:
        for u in range(1,step+1):
            s=log.readline()
            if not s.endswith(b'\n') or json.loads(s)['update']!=u:raise ValueError('incomplete step')
    path=folder/f'w{step:05d}.pt'
    w=torch.load(path,weights_only=True,map_location='cpu')
    if w['seed']!=seed or w['update']!=step:raise ValueError('wrong weights')
    actor,fore,resp=fresh(seed)
    actor.load_state_dict(w['actor'])
    fore.load_state_dict(w['forecast'])
    for k,v in w['response'].items():setattr(resp,k,v.numpy())
    return actor.eval(),fore.eval(),resp,hashlib.sha256(path.read_bytes()).hexdigest()

def validate(a):
    groups={}
    for label in a.groups:
        src,k,mode=label.split(':')
        if mode!='base' or label.replace(':','-') in groups:raise ValueError('group')
        groups[label.replace(':','-')]=get(src,int(k),snapshot=a.snapshot)
    folder=directory(a)
    write(folder/'sources.json',{key:v[-1] for key,v in groups.items()})
    t=time.perf_counter()
    def case(i):
        s=provision(draw('dev',i))
        tape=s.exogenous(STEP*a.steps)
        args=SimpleNamespace(seed=key('dev',i,'eval'),factor=False,steps=a.steps)
        rows={}
        for name,(actor,fore,resp,_) in groups.items():
            e=rollout(s,tape,actor,fore,resp,None,0,args)
            np.savez_compressed(folder/f'{i}_{name}_0.npz',**e.tape)
            rows[name]=[e.row]
        if len({x[0]['hash'] for x in rows.values()})!=1:raise ValueError('external mismatch')
        write(folder/f'{i}.json',rows)
        return rows
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        cases=list(pool.map(case,range(a.first,a.first+a.systems)))
    result={}
    for name in groups:
        rows=[c[name][0] for c in cases]
        n=sum(r['requests'] for r in rows)
        result[name]=dict(requests=n,delay=sum(r['total'] for r in rows)/n,median=np.median([r['delay'] for r in rows]),
             peak=max(r['backlog'] for r in rows),severe=sum(r['backlog']>10000 for r in rows),
             copies=np.mean([r['copies'] for r in rows]),cases=len(rows))
        print(name,result[name],flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-t,results=result))

def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    sub=p.add_subparsers(dest='cmd',required=True)
    learn=sub.add_parser('learn')
    val=sub.add_parser('validate')
    for q in [learn,val]:
        q.add_argument('--run',required=True)
        q.add_argument('--workers',type=int,default=4)
        q.add_argument('--steps',type=int,required=True)
    learn.add_argument('--pairs',type=int,required=True)
    learn.add_argument('--updates',type=int,required=True)
    learn.add_argument('--seed',type=int,required=True)
    learn.add_argument('--lr',type=float,default=.04,choices=[.04])
    val.add_argument('--first',type=int,required=True)
    val.add_argument('--systems',type=int,required=True)
    val.add_argument('--groups',nargs='+',required=True)
    val.add_argument('--snapshot',action='store_true')
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (train if args.cmd=='learn' else validate)(args)
