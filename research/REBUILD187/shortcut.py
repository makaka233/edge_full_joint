"""A diagnostic, never used in training or as a label. No repaired actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from agents.policy185 import Actor
from simulation.catalog187 import table187
from training.flow187 import World, engine, ROOT
from training.run178 import uniform_seed
from training.eval180 import _publish, _directory


class TestLaw(Actor):
    def forward(self,s,prev):
        out=list(super().forward(s,prev))
        out[0]=out[0]+torch.as_tensor(np.where(s['contract']>0,-12.,0.))[None,:]
        return tuple(out)


def test(branch,action):
    with branch:
        y=branch.step(action)
        n=int(y['arrived'])
        z=y['dwell']
        assert y['completed']==n and not y['pending']
        return dict(n=n,fp=int(branch.fingerprint()[0]),ms=y['cost']*1000/n,
                    parts_ms=[v.sum()*1000/n for v in (z[:704],z[704:2992],z[2992:])],
                    peak=y['boundary_pending'],copies=int(action.sum()),x=np.packbits(action).tobytes().hex())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',type=int,required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--count',type=int,default=8)
    args=parser.parse_args()
    target=_directory(ROOT,args.run)
    target.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(187061)
    dll=engine()
    model=TestLaw('graph','uniform')
    results=[]
    with ThreadPoolExecutor(args.workers) as pool:
        for seed in range(187101,187101+args.count):
            with World(dll,seed,1,args.mode,table187()) as world:
                s=world.observe()
                actions=[model.draw(s,uniform_seed(187,seed,i,0))['x'] for i in range(4)]
                runs=list(pool.map(test,[world.fork() for _ in actions],actions))
                assert len({(r['n'],r['fp']) for r in runs})==1
                for i,r in enumerate(runs):
                    r.update(seed=seed,lane=i,mode=args.mode,exposed=int(actions[i][:,s['contract']>0].sum()))
                _publish(target/f'{seed}.json',runs)
                results.extend(runs)
                print(seed,[(round(r['ms'],1),r['peak'],r['exposed']) for r in runs],flush=True)
    z=np.array([r['ms'] for r in results])
    report=dict(config=vars(args),runtime=dll.name,raw=results,
                ms=float(np.average(z,weights=[r['n'] for r in results])),
                median=float(np.median(z)),severe=sum(r['peak']>10000 for r in results))
    _publish(target/'summary.json',report)
    print(report['ms'],report['median'],report['severe'])


if __name__=='__main__':
    main()
