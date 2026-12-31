"""Verify the open decision on both horizons. Report physical tradeoffs by system."""
import json
from pathlib import Path
import numpy as np
from training.physical203 import ROOT,make


def panel(name,seeds,arms):
    rows=[]
    for seed in seeds:
        w=make(seed,1,'portfolio')
        source=w['demand'][:16].mean(0).sum(0)
        lo=w['offset'][:-1]
        miss=[np.add.reduceat(w[k],lo)[:,None]>w[c] for k,c in [('r','ram'),('s','ssd')]]
        cpu=w['cpu'][:48].sum(0)*300
        feasible=~(miss[0]|miss[1])
        shared=dict(seed=seed,n=len(cpu),b=len(lo),stages=len(w['r']),
               terminals=int(w['terminals'].sum()),contracts=int(w['subscriptions'].sum()),
               hz=source.sum(),by_family_hz=dict(zip(w['names'],source)),
               ram_gib=w['ram'].sum(),ssd_gib=w['ssd'].sum(),cores=cpu.sum()/14400,
               ram_only=int((miss[0]&~miss[1]).sum()),ssd_only=int((~miss[0]&miss[1]).sum()),
               both=int((miss[0]&miss[1]).sum()),pairs=int(feasible.size),
               share_ineligible=source@(~feasible).mean(1)/source.sum(),
               min_whole_nodes=int(feasible.sum(1).min()))
        for arm in arms:
            q=f'{seed}_{arm}'
            d=ROOT/f'{name}_full'
            z=np.load(d/(q+'.npz'))
            f=ROOT/f'{name}_frame'
            frame=np.load(f/(q+'.npz'))
            run=json.loads((d/(q+'.json')).read_text())
            prior=json.loads((f/(q+'.json')).read_text())
            assert run['catalogue_sha']==prior['catalogue_sha'] and run['dll']==prior['dll']
            assert np.array_equal(z['target'],frame['target']),q
            assert run['seconds']==14400 and prior['seconds']==300
            score=run['open_probe_ms']
            if isinstance(score,dict):
                assert score['selected']==np.argmin(prior['open_probe_ms'])
                winner=score['candidates'][score['selected']]
                for k,e in enumerate(score['candidates']):
                    if 'prefix_s' in e:
                        assert e['area_lower_s']>winner['area_s']
                        assert prior['open_probe_ms'][k]>winner['delay_ms']
                    else:
                        np.testing.assert_allclose(e['delay_ms'],prior['open_probe_ms'][k],rtol=1e-11)
            a=z['stats'][-1].sum(0)
            x=z['target'][-1]
            assert not np.any(x@np.ones(len(cpu))<1)
            assert np.all(w['r']@x<=w['ram']+1e-9) and np.all(w['s']@x<=w['ssd']+1e-9)
            u=z['offered'][-1]/cpu
            rows.append(dict(**shared,arm=arm,N=int(a[0]),latency=1000*a[2]/a[0],
                     wire_pct=100*a[5]/a[2],middle_pct=100*a[20]/a[2],
                     upload=1000*a[3]/a[0],cpu_ms=1000*a[4]/a[0],middle=1000*a[20]/a[0],
                     entry=1000*a[19]/a[0],cpu_used=z['offered'][-1].sum()/cpu.sum(),
                     peak_node=u.max(),copies=int(x.sum()),stages_done=int(a[14]),
                     work_s=a[8],exec_s=run['wall_s']-run['elapsed_D_s'],setup_s=run['elapsed_D_s'],
                     max_15min=run['meta']['boundary'],drain=run['meta']['drain_s'],
                     longest=run['longest_s'],ge1=int(a[16]),ge10=int(a[17]),ge128=int(a[18])))
    output='paired_sources.json' if 'chains' in arms else 'stage_sources.json'
    (ROOT/f'{name}_full'/output).write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(name,'matched',len(rows))
    for arm in arms:
        sel=[r for r in rows if r['arm']==arm]
        print(arm,'delays',[(r['seed'],round(r['latency'],1),round(r['wire_pct'],2)) for r in sel])
        print('max longest, boundary, drain, node pressure',*[round(max(r[k] for r in sel),3)
                for k in ('longest','max_15min','drain','peak_node')])
        print('total >=1, >=10, >=128, event s, decision s, stages',*[round(sum(r[k] for r in sel),3)
                for k in ('ge1','ge10','ge128','exec_s','setup_s','stages_done')])
    print('RAM, SSD, both, pairs',*[sum(r[k] for r in sel) for k in ('ram_only','ssd_only','both','pairs')])


if __name__=='__main__':
    import sys
    if sys.argv[1]=='main':
        panel('portfolio',range(2034401,2034409),['chains','layers'])
    elif sys.argv[1]=='check':
        panel('check',range(2034501,2034509),['chains','easy','layers'])
    else:
        if sys.argv[1]!='stages':raise ValueError('expected main, stages or check')
        panel('check',range(2034501,2034509),['easy','layers'])
