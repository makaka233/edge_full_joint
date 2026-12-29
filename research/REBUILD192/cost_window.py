"""Summarize committed prefix only, never remove a difficult episode."""
import argparse
from pathlib import Path
import math
import time
import json
import numpy as np
from research.REBUILD192.learning_curves import ROOT,validate,plan,verify_updates,series,aggregate

def prefix(path,count):
    with path.open('rb') as f:
        rows=[f.readline() for _ in range(count)]
    if not all(x.endswith(b'\n') for x in rows):
        raise ValueError("incomplete prefix")
    return rows

def measure(folder,n,block):
    p=plan(json.loads((folder/'run.json').read_text('utf8'))['argv'])
    if p['pairs']!=2:raise ValueError("projection identity requires two pairs")
    u=prefix(folder/'updates.jsonl',n)
    batches=validate(prefix(folder/'episodes.jsonl',4*n),p)
    verify_updates(u,series(batches,1))
    out=[]
    for start,end in [(0,n)]+[(i,min(i+block,n)) for i in range(0,n,block)]:
        updates=[json.loads(line) for line in u[start:end]]
        rows=[r for b in batches[start:end] for r in b]
        s=aggregate(rows)
        s.update(first=start+1,last=end,nonzero=sum(v['delta']>0 for v in updates),
                 median_episode_s=float(np.median([r['delay'] for r in rows])),
                 severe=sum(r['backlog']>10000 for r in rows),
                 step_s=sum(v['seconds'] for v in updates)/(end-start),
                 engine_s=sum(r['engine_s'] for r in rows)/len(rows),
                 actor_s=sum(r['actor_s'] for r in rows)/len(rows),
                 replay=max(w['max_error'] for v in updates for w in v['pair']))
        norm=proj=area=bounded=n1=0.
        severe=0
        for v in updates:
            if len(v['pair'])!=2:raise ValueError('unexpected number of pairs')
            for pair in v['pair']:
                n1+=pair['norm']**2
                if pair['norm']<1.e-4:raise ValueError("verify equal length hypothesis")
                if any(pair['severe']):
                    severe+=1
                    norm+=pair['norm']**2
                    proj+=v['delta']**2/2
        s.update(severe_pairs=severe,raw_g2=norm/n1,
                 projected_delta2=proj/sum(v['delta']**2 for v in updates),
                 severe_area=sum(r['total'] for r in rows if r['backlog']>10000)/s['total'],
                 severe_bounded=sum(r['reward'] for r in rows if r['backlog']>10000)/sum(r['reward'] for r in rows))
        out.append(s)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--through',type=int,required=True)
    p.add_argument('--block',type=int,default=32)
    a=p.parse_args()
    if not a.run.isidentifier() or a.through<1 or a.block<1:raise ValueError('arguments')
    data=measure(ROOT/a.run,a.through,a.block)
    out=ROOT/f"ledger_{a.run}_{a.through}_{a.block}.json"
    with out.open("x",encoding='utf8') as f:
        json.dump(dict(source=a.run,through=a.through,block=a.block,windows=data),f,indent=2,allow_nan=False)
    for r in data:
        print(r['first'],r['last'],r['requests'],r['severe'],r['severe_pairs'],
              *(round(r[k],5) for k in ('delay','median_episode_s','severe_area','severe_bounded','raw_g2','projected_delta2','step_s')))

if __name__=='__main__':main()
