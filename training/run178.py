"""REBUILD178. Direct stochastic policy gradients on naturally settled rollouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from training.flow178 import World,engine,ROOT
from agents.policy178 import Policy,SIGMA,FIELDS,ROUTE_FIELDS


def uniform_seed(*keys):
    return int(np.random.SeedSequence(keys).generate_state(1)[0])


def json_data(path, obj, append=False):
    data=json.dumps(obj,ensure_ascii=False,allow_nan=False)
    if append:
        with path.open('a',encoding='utf8') as f:
            f.write(data+'\n')
    else:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(data+'\n','utf8')
        os.replace(tmp,path)


def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()


def clock():
    return datetime.now(timezone.utc).isoformat()


def inputs(dll):
    files=['agents/policy178.py','agents/reach178.py','training/flow178.py',
           'training/deployment.py','training/run178.py',dll]
    return {str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}


def rollout(net,dll,seed,step,lanes,horizon):
    """Common environment and paired innovations. All actions actually run."""
    scene=uniform_seed(seed,step,0)
    tracks=[[] for _ in range(lanes)]
    with ExitStack() as scope:
        flows=[scope.enter_context(World(dll,scene,horizon)) for _ in tracks]
        pool=scope.enter_context(ThreadPoolExecutor(max_workers=lanes))
        for k in range(horizon):
            work=[]
            for i,(env,hist) in enumerate(zip(flows,tracks)):
                s=env.observe()
                prev=hist[-1]['y'] if hist else None
                # The two marginal path laws agree. Opposite Gaussian directions
                # and common categorical uniforms give dependent real trajectories.
                noise=uniform_seed(seed,step,1,k,i//2)
                sign=1-2*(i%2)
                a=net.draw(s,noise,prev,sign=sign)
                work.append(pool.submit(env.step,a['x']))
                hist.append(dict(s=s,action=a,seed=noise,sign=sign))
            for env,hist,fut in zip(flows,tracks,work):
                hist[-1].update(y=fut.result(),fp=env.fingerprint())
            if len({(h[-1]['fp'][0],h[-1]['y']['arrived']) for h in tracks})!=1:
                raise RuntimeError("different external demand in real rollouts")
    return scene,tracks


def returns(tracks):
    # Each coordinate is a real stage-resource (or access) residence time.
    # Include the terminal settlement exactly once.
    n=len(tracks)
    if n<4 or n%2:
        raise ValueError("at least two independent pairs are needed")
    area=np.asarray([[r['y']['dwell'] for r in h] for h in tracks],np.float64)
    future=area[:,::-1].cumsum(1)[:,::-1]
    true_cost=np.asarray([[r['y']['cost'] for r in h] for h in tracks])
    np.testing.assert_allclose(area.sum(-1),true_cost,rtol=3e-8,atol=1e-4)
    # Never use the correlated sibling as an action-independent baseline.
    outside=(future.sum(0)-future-future[np.arange(n)^1])/(n-2)
    return future,(future-outside)/1.e8


def vectors(params):
    return torch.cat([x.detach().flatten() for x in params])


class Trial:
    def __init__(self,seed,route=False):
        torch.manual_seed(seed)
        self.net=Policy(route=route)
        self.opt=torch.optim.Adam([
            {'params':[self.net.base], 'lr':.16},
            {'params':[p for p in self.net.parameters() if p is not self.net.base], 'lr':.003}
        ],betas=(.85,.97))
        self.step=0

    def save(self,folder):
        path=folder/f'step_{self.step:04d}.pt'
        tmp=path.with_suffix('.tmp')
        torch.save(dict(step=self.step,net=self.net.state_dict(),optimizer=self.opt.state_dict()),tmp)
        os.replace(tmp,path)
        return path

    def load(self,path):
        c=torch.load(path,map_location='cpu',weights_only=False)
        self.net.load_state_dict(c['net'])
        self.opt.load_state_dict(c['optimizer'])
        self.step=c['step']

    def learn(self,tracks):
        future,adv=returns(tracks)
        n=len(tracks)
        self.opt.zero_grad(set_to_none=True)
        old=vectors(self.net.parameters())
        replay=0.
        path_score=[]
        for i,h in enumerate(tracks):
            for k,r in enumerate(h):
                prev=h[k-1]['y'] if k else None
                a=r['action']
                b=self.net.draw(r['s'],r['seed'],prev,sign=r['sign'],record=a)
                replay=max(replay,float(np.abs(b['logp']-a['logp']).max()),abs(b['logz']-a['logz']))
                score=self.net.score(r['s'],prev,b)
                (score*float(adv[i,k].sum()/n)).backward()
                path_score.append(b['dz'])
        if replay>1.e-7:
            raise RuntimeError('on-policy probability mismatch')
        # Exact resource decomposition of the global Gaussian score gradient.
        # Export the whole array before the update, including signed cancellation.
        delta=np.asarray(path_score).T@adv.reshape(-1,3024)/n
        np.testing.assert_allclose(self.net.base.grad.numpy(),delta.sum(1),atol=3e-3,rtol=1.e-4)
        norm=float(torch.nn.utils.clip_grad_norm_(self.net.parameters(),100.,error_if_nonfinite=True))
        self.opt.step()
        self.step+=1
        if self.net.route:
            self.net.anneal.fill_(self.step)
        new=vectors(self.net.parameters())
        if not torch.isfinite(new).all():
            raise ArithmeticError("nonfinite policy")
        return delta,dict(norm=norm,displacement=float((new-old).norm()),replay=replay,
                          global_weights=self.net.base.detach().tolist(),
                          return_mean=float(future.sum(2).mean()))


def record(folder,step,tracks,delta):
    flat=sum(tracks,[])
    data=dict(fingerprint=np.array([r['fp'] for r in flat],dtype=np.uint64),
              draws=np.array([r['seed'] for r in flat]),sign=np.array([r['sign'] for r in flat]),
              score_by_resource=delta)
    for kind in ('s','action','y'):
        for key in flat[0][kind]:
            if key in ('p3','routes'):
                continue
            seq=[r[kind][key] for r in flat]
            name=kind+'_'+key
            if key in ('logp','actions','entropy','choices'):
                data[name]=np.concatenate(seq)
                data['length']=np.asarray([len(a) for a in seq])
            else:
                data[name]=np.stack(seq)
    data['s_routes']=flat[0]['s']['routes'].astype(np.uint8)
    file=folder/f'episode_{step:04d}.npz'
    with file.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**data)
    os.replace(file.with_suffix('.tmp'),file)
    y=[h[-1]['y'] for h in tracks]
    arrivals=sum(int(r['arrived']) for r in y)
    if any(r['arrived']!=r['completed'] or r['pending'] or not r['done'] for r in y):
        raise RuntimeError("unfinished training cohort")
    means=[float(r['delay']/r['arrived']) for r in y]
    end=data['y_boundary_pending']
    dwell=data['y_dwell']
    return dict(trace=file.name,arrivals=arrivals,completed=arrivals,
                mean_s=float(dwell.sum()/arrivals),individual=means,
                cpu_s=float(dwell[:,:704].sum()/arrivals),
                wire_s=float(dwell[:,704:2992].sum()/arrivals),tail=float(data['y_tail'].sum()),
                pending_median=float(np.median(end)),pending_peak=int(end.max()),
                pending_10k=int((end>10000).sum()),copies=data['action_x'].sum(2).mean(0).tolist(),
                mean_replicas=float(data['action_x'].sum((1,2)).mean()),
                length=len(flat),entropy=float(data['action_entropy'].sum()/len(flat)))


def iterate(trial,dll,args,folder,periods=None):
    start=monotonic()
    step=trial.step+1
    scene,tracks=rollout(trial.net,dll,args.seed,step,args.lanes,periods or args.periods)
    arrived=monotonic()
    delta,diag=trial.learn(tracks)
    row=record(folder,step,tracks,delta)
    file=trial.save(folder)
    row.update(diag,step=step,seed=scene,utc=clock(),collection=arrived-start,
               seconds=monotonic()-start,checkpoint=file.name)
    return row


def verify(trial,folder,dll,args):
    first=iterate(trial,dll,args,folder,periods=2)
    other=Trial(args.seed+1,args.route)
    other.load(folder/first['checkpoint'])
    # Compare *both* the next random paths and the actual resulting physical runs.
    branch=folder/'resume'
    branch.mkdir()
    a=iterate(trial,dll,args,folder,periods=2)
    b=iterate(other,dll,args,branch,periods=2)
    with np.load(folder/a['trace']) as f,np.load(branch/b['trace']) as g:
        for key in f.files:
            np.testing.assert_array_equal(f[key],g[key])
    for k,v in trial.net.state_dict().items():
        torch.testing.assert_close(v,other.net.state_dict()[k],rtol=0,atol=0)
    for k,v in trial.opt.state_dict()['state'].items():
        for name,u in v.items():
            torch.testing.assert_close(u,other.opt.state_dict()['state'][k][name],rtol=0,atol=0)
    result=dict(verification_only=True,seed=args.seed,exact_resume=True,
                first=first,second=a)
    json_data(folder/'verified.json',result)
    print(json.dumps(result))


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['verify178','train178','evaluate178'])
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,default=178001)
    p.add_argument('--lanes',type=int,default=4)
    p.add_argument('--periods',type=int)
    p.add_argument('--updates',type=int,default=96)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seconds',type=int,default=7200)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--route',action='store_true',
                   help='178B route-set observations and separate termination law')
    p.add_argument('--source')
    p.add_argument('--steps',nargs='+',type=int)
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(argv)
    if (ROOT/args.run).resolve().parent!=ROOT.resolve() or not args.run:
        p.error("run must be a single unique folder name")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.command=='evaluate178':
        from training.assess178 import evaluate
        args.periods=args.periods or 168
        if not args.source or not args.steps or not args.seeds:
            p.error("specify source, steps and seeds")
        return evaluate(args)
    args.periods=args.periods or 3
    if args.lanes%2 or args.lanes<4 or min(args.seconds,args.updates,args.periods)<1:
        p.error("invalid training configuration")
    dll=engine()
    folder=ROOT/args.run
    trial=Trial(args.seed,args.route)
    if args.command=='verify178':
        folder.mkdir()
        return verify(trial,folder,dll,args)
    start=monotonic()
    key=dict(source=inputs(dll),lanes=args.lanes,periods=args.periods,seed=args.seed,
             threads=args.threads,torch=str(torch.__version__))
    elapsed=0.
    if args.route:
        key.update(route=True)
    if args.resume:
        info=json.loads((folder/'run.json').read_text('utf8'))
        last=json.loads((folder/'latest.json').read_text('utf8'))
        if info['key']!=key:
            raise RuntimeError("incompatible run")
        trial.load(folder/last['checkpoint'])
        elapsed=last['elapsed']
    else:
        folder.mkdir()
        trial.save(folder)
        json_data(folder/'run.json',dict(key=key,commit=revision(),start=clock(),
                 config=vars(args),fields=ROUTE_FIELDS if args.route else FIELDS,noise=SIGMA,
                 parameters=sum(q.numel() for q in trial.net.parameters())))
    while trial.step<args.updates:
        if elapsed+monotonic()-start>=args.seconds or (folder/'pause').exists():
            break
        periods=args.periods
        if args.route and (trial.step+1)%8==0:
            periods*=3
        row=iterate(trial,dll,args,folder,periods=periods)
        row.update(periods=periods)
        row.update(elapsed=elapsed+monotonic()-start,version=revision())
        json_data(folder/'latest.json',row)
        json_data(folder/'updates.jsonl',row,True)
        print(json.dumps({k:row[k] for k in ['step','mean_s','individual','pending_10k',
                      'mean_replicas','replay','elapsed']}),flush=True)
    json_data(folder/'stop.json',dict(elapsed=elapsed+monotonic()-start,step=trial.step,
                                    goal=args.updates,utc=clock()))
