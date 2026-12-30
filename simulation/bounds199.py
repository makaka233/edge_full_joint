"""Whole-panel lower bounds before natural drainage, never imputed means."""
from pathlib import Path
import json
import numpy as np
from simulation.compare199 import ROOT, MAIN, ARMS, SIMPLE
from simulation.products199 import make
from simulation.world199 import make as base


def assess(s,arm,count,floor):
    stem=f"{s}_{arm}"
    for folder in ('exit','exit_parallel'):
        p=ROOT/folder/stem
        if p.with_suffix('.json').exists():
            v=json.loads(p.with_suffix('.json').read_text())
            assert v['all_requests']==count and v['seconds']==86400 and v['profile']=='delivery'
            assert v['sha'].startswith('35af04da') and v['dll'].startswith('6df18584')
            ms=v['delay_ms']
            return dict(kind='drained',ms_floor=ms,stable=v['stable'],gap=v['gap'],
                        wire=v['ms']['wire']/ms,area_s=v['meta']['area'])
        if p.with_suffix('.progress').exists():
            q=json.loads(p.with_suffix('.progress').read_text())
            assert q['seconds']==86400 and q['profile']=='delivery'
            assert q['sha'].startswith('35af04da') and q['dll'].startswith('6df18584')
            cut=(q['progress']+14399)//14400
            future=max(0.,floor[5]-floor[cut-1])
            locked=q['area_ms']*q['arrivals']/1000
            return dict(kind='running',t=q['progress'],open=int(q['open']),
                        locked_s=locked,future_floor_s=future,ms_floor=(locked+future)*1000/count)
    return dict(kind='pending',ms_floor=floor[5]*1000/count)


def main():
    groups={}
    for s in MAIN:
        u,v=make(s,1),base(s,1)
        for k in ('work','demand','inputs','p'):
            assert np.array_equal(u[k],v[k])
        with np.load(ROOT/'port'/f'{s}_speed.npz') as raw:
            floor=raw['stats'][:6,:,23].sum(1)
            count=int(raw['seen'][5].sum())
        groups[s]=dict(n=count,rows={a:assess(s,a,count,floor) for a in ARMS})
    total=sum(r['n'] for r in groups.values())
    out={}
    for a in ARMS:
        def row(r):
            return r['rows'][a]
        t=sum(r['n']*row(r)['ms_floor'] for r in groups.values())
        out[a]=dict(min_mean_ms=t/total,
                    drained=sum(row(g)['kind']=='drained' for g in groups.values()),
                    n=total)
    complete_simple=all(any(r['rows'][a]['kind']=='drained' and r['rows'][a]['stable']
                            for a in SIMPLE) for r in groups.values())
    if complete_simple:
        upper=sum(g['n']*min(g['rows'][a]['ms_floor'] for a in SIMPLE
            if g['rows'][a]['kind']=='drained' and g['rows'][a]['stable']) for g in groups.values())/total
        for a in ('joint','dynamic'):
            out[a].update(best_stable_simple_upper_ms=upper,improvement_ceiling=1-out[a]['min_mean_ms']/upper)
    dest=ROOT/'exit'/'bounds.json'
    data=dict(panel=out,systems=groups,rule='Cumulative resident time so far plus only unseen full four-hour blocks of observed upload and CPU floor. No extrapolation, no early termination. Until eight are complete these are not measured means.')
    dest.write_text(json.dumps(data,allow_nan=False,indent=1),encoding='utf8')
    for a in out:print(a,out[a])


if __name__=='__main__':
    main()
