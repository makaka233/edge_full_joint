"""Matched, real prefix-fork diagnostics, separate from training and evaluation.

A fixed behavior snapshot supplies 2 paths from the same prefix. Only the
first path of each pair is continued as the next observational boundary.
Neither predicted result nor test performance chooses either path.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from time import monotonic

import numpy as np
import torch
from training.bridge177 import ROOT, Stream, build
from training.joint177 import read, write
from agents.actor177 import Actor177, state_batch, tensor
from agents.physical177 import Physical177
from research.REBUILD177.diagnose import errors


def snapshot(folder, step):
    source=folder/(f'step_{step:04d}.pt' if step else 'init.pt')
    return read(source),hashlib.sha256(source.read_bytes()).hexdigest()


@torch.no_grad()
def collect(folder, out, step):
    state, sha=snapshot(folder, step)
    dll=build()
    actor=Actor177()
    actor.load_state_dict(state['actor'])
    actor.eval()
    out.mkdir(exist_ok=False)
    start=monotonic()
    write(out/'run.json',dict(source=folder.name,actor=step,sha256=sha,dll=dll.name,
                              commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in [177801,177802,177803]:
            with Stream(dll,seed,8) as env:
                for k in range(8):
                    s=env.observe()
                    draw=int(np.random.SeedSequence([177,seed,k,177]).generate_state(1)[0])
                    rec=actor.path(s,draw,pairs=1)
                    a,b=rec['x'][1:]
                    fork=int(rec['forks'][0])
                    np.testing.assert_array_equal(rec['ids'][1,:fork],rec['ids'][2,:fork])
                    with env.fork() as second:
                        for key,test in second.observe().items():
                            np.testing.assert_array_equal(test,s[key])
                        f=pool.submit(second.step,b)
                        y=(env.step(a),f.result())
                        if y[0]['arrived']!=y[1]['arrived'] or env.fingerprint()[0]!=second.fingerprint()[0]:
                            raise RuntimeError('external streams diverged')
                    data={**s,'x':np.stack((a,b)),'order':rec['order'],'fork':fork,
                          'ids':rec['ids'][1:],'lp':rec['lp'][1:].numpy(),
                          'fingerprint':np.array(env.fingerprint(),dtype=np.uint64)}
                    for key in ['od','boundary_dwell','bins','served','completed_stage','tail','cost','boundary_pending']:
                        data['y_'+key]=np.stack([r[key] for r in y])
                    fn=f'{seed}_{k}.npz'
                    np.savez_compressed(out/fn,**data)
                    write(out/'pairs.jsonl',dict(file=fn,seed=seed,k=k,draw=draw,fork=fork,
                          changed=bool(rec['ids'][1,fork]!=rec['ids'][2,fork]),
                          diff=int((a!=b).sum()),elapsed=monotonic()-start),append=True)
            print(json.dumps(dict(seed=seed,elapsed=monotonic()-start)),flush=True)


@torch.no_grad()
def inspect(folder,out,steps):
    models={}
    for step in steps:
        params,digest=snapshot(folder,step)
        m=Physical177()
        m.load_state_dict(params['model'])
        models[step]=(m.eval(),digest)
    keys=['history','valid','stages','previous','carry','residual','nodes','links','t','alpha','beta','routes']
    rows=[json.loads(t) for t in (out/'pairs.jsonl').read_text('utf8').splitlines()]
    if len(rows)!=24:
        raise RuntimeError('Incomplete development comparisons')
    results={}
    for step,(model,digest) in models.items():
        scores={k:[] for k in ['cpu','wire','total','changed']}
        miss=0.
        ready=0
        for r in rows:
            with np.load(out/r['file']) as f:
                s={k:f[k] for k in keys}
                data=state_batch([s,s])
                truth=f['y_boundary_dwell']
                p=model(data,tensor(f['x']))
                pred=p['dwell'].double().numpy()
                for name,i in [('cpu',slice(0,704)),('wire',slice(704,2992)),('total',slice(None))]:
                    scores[name].append([float((arr[0,i]-arr[1,i]).sum()) for arr in (truth,pred)])
                if r['changed']:
                    scores['changed'].append(scores['total'][-1])
                od=f['y_od']
                multi=(f['x'].sum(-1)>1)[:,:,None]
                volumes=od.sum(-1)
                miss+=(np.abs(od-p['p'].numpy()*volumes[...,None]).sum(-1)*multi).sum()/2
                ready+=float((volumes*multi).sum())
        result={k:errors(*np.array(v).T) for k,v in scores.items() if v}
        result.update(sha256=digest,tv=float(miss/ready))
        results[step]=result
        write(out/f'comparison_{step:04d}.json',dict(result=result,raw=scores))
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--collect',type=int)
    p.add_argument('--score',type=int,nargs='+')
    args=p.parse_args()
    folder,out=ROOT/args.run,ROOT/args.out
    if any(d.resolve().parent!=ROOT.resolve() for d in (folder,out)):
        p.error('unexpected output directory')
    torch.set_num_threads(2)
    if args.collect is not None:
        collect(folder,out,args.collect)
    if args.score:
        inspect(folder,out,args.score)
