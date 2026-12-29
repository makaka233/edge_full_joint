"""Read-only policy replay on the two predeclared interrupt_a prefixes.
Different frozen actors share physical state, prefix, demand and CPU/wire table.
Alternative logits are conditional diagnostics, never sent to the simulator.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from training import agent192 as agent, ensemble192 as h6, admission192 as h7, stagebalance192 as h8
from simulation.world192 import OUT, ROOT, World
from simulation.catalog192 import draw, provision, M
from .paired_runs import folder, require, read


def mass(x, n, stage):
    loc=x[stage*n:(stage+1)*n]
    other=np.concatenate((x[:stage*n],x[(stage+1)*n:]))
    require(np.isfinite(loc).any() and np.isfinite(other).any(), "noncompetitive support")
    a,b=np.logaddexp.reduce(loc),np.logaddexp.reduce(other)
    return dict(logp=a-np.logaddexp(a,b),logodds=a-b,within=loc.max()-a,
                best=int(loc.argmax()),row=a,others=b)


def at(trace,net,stage,k):
    n=trace.x.shape[1]
    x=np.zeros_like(trace.x)
    x.flat[trace.ids[:k]]=1
    require(not x[stage].any(),"already selected")
    m=trace.mask[k]
    b,c=(v.numpy() for v in net(trace.z))
    d=trace.dynamic[k]
    terms=c*d
    l=b+terms.sum(1)
    v=h8.balance(b,c,d,m,x)
    def row(z):
        return mass(np.where(m,z,-np.inf),n,stage)
    selected=stage*n+row(l)["best"]
    winner=int(np.where(m,l,-np.inf).argmax())
    cpu=terms[:,[3,5,7,9]].sum(1)
    wire=terms[:,[4,6,8,10]].sum(1)
    count=terms[:,:3].sum(1)
    np.testing.assert_allclose(l,b+count+cpu+wire,rtol=1e-10,atol=1e-10)
    return dict(k=k,raw=row(l),balanced=row(v),static=row(b),no_cpu=row(l-cpu),
                no_wire=row(l-wire),no_counts=row(l-count),
                winner=winner,selected=int(selected),parts={
                    str(j):dict(static=b[j],count=count[j],cpu=cpu[j],wire=wire[j],logit=l[j],
                                terms=terms[j],features=d[j],coeff=c[j]) for j in {selected,winner}})


def relapse(rows,xpos,seq,count,exposure):
    frame=int(np.argmax(np.asarray(rows["peaks"])>10000))
    x=xpos[frame]
    node_count=x.shape[1]
    last=int(seq[int(count[:frame+1].sum())-2])
    stage,host=divmod(last,node_count)
    return frame,stage,host,int(x[stage].sum()),int(np.argmax(exposure[frame,:node_count]))


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--out',required=True)
    ap.add_argument('--at',type=int,nargs='+',required=True,choices=[48,512,1000,1536])
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest=folder(args.out)
    require(not dest.exists() and len(set(args.at))==len(args.at),"fresh output")
    root=OUT/'interrupt_a'
    summary=read(root/'summary.json')
    inputs={}
    for p,h in summary["hashes"].items():
        require(sha256((root/p).read_bytes()).hexdigest()==h,"changed branch")
    for path in (Path(__file__),root/'summary.json',Path(agent.__file__),Path(h8.__file__)):
        inputs[path.resolve().relative_to(ROOT).as_posix()]=sha256(path.read_bytes()).hexdigest()
    (ref,_,resp,_),signature=h6.frozen('h6_joint',1536)
    require(signature==summary["weight"],"weight")
    actors={"original":ref}
    check={"original":signature}
    for name,module in [('h6_joint',h6),('h7_login',h7),('h8_balance',h8)]:
        for u in args.at:
            state,tag=module.frozen(name,u)
            actors[name+str(u)]=state[0]
            check[name+str(u)]=tag
    results={}
    for i in (39,40):
        a=np.load(root/f'{i}_origin.npz',allow_pickle=False)
        record=read(root/f'{i}_original.json')
        k=record['prefix']
        w=SimpleNamespace(s=provision(draw('dev',i)),t=0,caps=a['caps'],pins=a['pins'],cached=a['cached'],
                          residual=a['live'],previous=a['previous'],last=(a["last_resources"],a["last_pairs"]))
        z=np.load(root/f"{i}_reference_00.npz",allow_pickle=False)
        w.check=lambda x: World.check(w,x)
        n=z['count'][0]
        trace=agent.sample(w,ref,resp,z['rates'][0],None,fixed=z['paths'][:n])
        np.testing.assert_array_equal(trace.ids,z['paths'][:n])
        np.testing.assert_array_equal(trace.logp,z['logp'][:n])
        np.testing.assert_array_equal(trace.x,z['x'][0])
        series={key:[at(trace,net,18,m) for m in sorted({0,k//2,k-16,k-4,k,k+1,k+2})]
                for key,net in actors.items()}
        for label,points in series.items():
            row=next(q for q in points if q["k"]==k)
            if label=="original":
                np.testing.assert_allclose(row["raw"]["logp"],record["signal"]["row_logmass"],atol=1e-9,rtol=0.)
            print(i,label,*(round(row[x]['logp'],4) for x in
                            ("raw","balanced","static","no_cpu","no_wire","no_counts")))
        events=Counter()
        for j in range(summary['trials']):
            meta=read(root/f"{i}_row_{j:02d}.json")
            if not meta['severe']:continue
            with np.load(root/f"{i}_row_{j:02d}.npz",allow_pickle=False) as v:
                events[relapse(meta,v["x"],v["paths"],v["count"],v["exposure"])]+=1
        results[i]=dict(series=series,k=k,relapses=[[*case,count]for case,count in events.items()])
    dest.mkdir()
    with (dest/"report.json").open("x",encoding="utf8") as file:
        json.dump(dict(inputs=inputs,checkpoints=check,rows=results,
                       scope="Same observed H6 states, H6 forecast and table. No other actor generated this prefix."),
                  file,indent=2,allow_nan=False,default=lambda x:x.tolist())


if __name__=="__main__":
    main()
