"""Verify fingerprints and summarize raw evidence without models or a DLL."""
from pathlib import Path
import json
import math
import statistics

root=Path('runs/results')/Path(__file__).parent.name
rows=[json.loads(x) for x in (root/'physical.jsonl').read_text().splitlines()]
assert len(rows)==28
assert sum(x['action']=='BOOTSTRAP' for x in rows)==24
for x in rows:
    assert x['completed']+x['timed_out']==x['arrived']
    assert math.isclose(-x['reward_raw'],x['fees']+.01*x['e2e_penalized_ms'],abs_tol=1e-10)


def same_traffic(batch):
    assert len({(x['sha'],x['tail_sha'],x['arrived']) for x in batch})==1


def summarize():
    table=[]
    for key in [911,912]:
        same_traffic([r for r in rows if r.get('key')==key])
    for seed in [13,14]:
        for key in [911,912]:
            batch=[r for r in rows if r.get('key')==key and r['seed']==seed]
            assert [(x['d'],x['s'],x['prior']) for x in batch]==[
                ('early','early',False),('early','early',True),('early','eight',True),
                ('early','late',True),('late','late',True),('actual','late',True)]
            assert len({x['layout_sha'] for x in batch[:4]})==1
            vals=[x['e2e_penalized_ms'] for x in batch]
            table.append(vals)
            print(seed,key,batch[0]['arrived'],[round(v,3) for v in vals],
                  'timeout',[x['timed_out'] for x in batch],
                  'D mean reward gain',round(batch[4]['reward_raw']-batch[3]['reward_raw'],5))
        pair=[x for x in rows if x['gs']==328 and x['seed']==seed]
        same_traffic(pair)
        assert [x['action'] for x in pair]==['KEEP','REDEPLOY']
        k,d=pair
        assert k['active']==d['active'] and k['chosen']==d['chosen']
        print(seed,k['chosen'],k['active'],k['arrived'],k['flips'],
              'ms saved',k['e2e_penalized_ms']-d['e2e_penalized_ms'],
              'fee change',d['fees']-k['fees'],'gain',d['reward_raw']-k['reward_raw'])
    print('Equal cell means',[round(statistics.mean(x),4) for x in zip(*table)])
    print('Total simulated arrivals including repeats',sum(x['arrived'] for x in rows))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    summarize()
