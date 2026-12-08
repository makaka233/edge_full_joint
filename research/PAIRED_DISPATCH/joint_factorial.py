"""Complete the late 2×2×2 checkpoint factorial and average all six replacement orders."""
import argparse
import itertools
from pathlib import Path
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from edge_joint import matched_service as native
from scripts.prepare_joint_inputs import prepare
from . import ds_attribution as ds


def one_case(task):
    old,out,case=task
    torch.set_num_threads(1)
    native.install('multi')
    for seed in ds.SEEDS:
        for d,s in ((32,32),(704,32),(32,704)):
            ds.late_run(old,out,seed,case,d,s,704)


def summarize(old,base,out):
    values=[];result=[];interacts=[]
    for case in ds.STREAMS:
        for seed in ds.SEEDS:
            grid={}
            for bits in itertools.product((0,1),repeat=3):
                d,s,t=(704 if b else 32 for b in bits)
                if bits in ((0,0,0),(1,1,1)):
                    cell=ds.original(old,seed,case,d)
                else:
                    folder=(base if t==32 else out)/'late'/f'{case}_{seed}_D{d}_S{s}_T{t}'
                    cell=ds.get(folder/'summary.json')
                    assert (cell['d_gs'],cell['s_gs'],cell['t_gs'])==(d,s,t)
                    assert ds.checksum(folder/'windows.csv')==cell['window_sha256']
                    for key,g in zip(('d','s','t'),(d,s,t)):
                        assert cell['weights'][key]==ds.checksum(ds.snapshot(old,seed,g))
                    logs=pd.read_csv(folder/'windows.csv')
                    original=pd.read_csv(old/'frozen'/f'native_{seed}_32_{case}'/'windows.csv')
                    tracecols=['period','requests','external_sha256','trace_sha256']
                    assert len(logs)==168 and logs[tracecols].equals(original[tracecols])
                    assert abs(cell['reward']-logs.reward_raw.mean())<1e-8 and abs(cell['mean_ms']-1000*np.average(logs.e2e_penalized,weights=logs.requests))<1e-6
                    assert abs(cell['fee']-(logs.holding_cost+logs.switch_cost).sum())<1e-8
                grid[bits]=cell
                values.append(dict(case=case,seed=seed,D=d,S=s,T=t,**{k:cell[k] for k in (*ds.KEYS,'requests','trace','external','redeploy')}))
            assert len({(v['requests'],v['trace'],v['external']) for v in grid.values()})==1
            for metric in ds.KEYS:
                gain=np.zeros(3)
                for order in itertools.permutations(range(3)):
                    bits=[0,0,0]
                    for j in order:
                        previous=grid[tuple(bits)][metric]
                        bits[j]=1
                        gain[j]+=(grid[tuple(bits)][metric]-previous)/6.
                actual=grid[1,1,1][metric]-grid[0,0,0][metric]
                assert math.isclose(sum(gain),actual,rel_tol=1e-9,abs_tol=1e-8)
                result.append(dict(case=case,seed=seed,metric=metric,D=gain[0],S=gain[1],T=gain[2],total=actual))
                for i,j in itertools.combinations(range(3),2):
                    k=3-i-j
                    for level in (0,1):
                        b=[0]*3;b[k]=level
                        y00=grid[tuple(b)][metric];b[i]=1;y10=grid[tuple(b)][metric]
                        b[j]=1;y11=grid[tuple(b)][metric];b[i]=0;y01=grid[tuple(b)][metric]
                        interacts.append(dict(case=case,seed=seed,metric=metric,pair='DST'[i]+'DST'[j],
                                              other='DST'[k],other_gs=704 if level else 32,interaction=y11-y10-y01+y00))
    pd.DataFrame(values).to_csv(out/'all_cells.csv',index=False)
    pd.DataFrame(result).to_csv(out/'three_factor_shapley.csv',index=False)
    pd.DataFrame(interacts).to_csv(out/'conditional_interactions.csv',index=False)
    ds.put(out/'verification.json',dict(seeds=list(ds.SEEDS),cases=list(ds.STREAMS),cells=len(values),
            replacement_orders=6,windows_per_cell=168,total_window_observations=168*len(values),
            same_request_traces=True,metrics=list(ds.KEYS)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--baseline-attribution',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--phase',required=True,choices=('run','summarize'))
    a=p.parse_args()
    old,base,out=a.archive.resolve(),a.baseline_attribution.resolve(),a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if a.phase=='run':
        prepare()
        with ProcessPoolExecutor(2) as pool:
            list(pool.map(one_case,[(old,out,c) for c in ds.STREAMS]))
    else:
        summarize(old,base,out)
