"""Read the entire registered panel. Never remove an arm, system or request."""
import json,sys
import numpy as np
from simulation.build205 import ROOT
from simulation.physical205 import summary,pct
from simulation.control203 import verify

def audit(label,part="all",*,prefix=""):
    folder=ROOT/label
    run=json.loads((folder/'run.json').read_text())
    if not prefix:assert run['failures']==[]
    seeds=run['config']['seeds']
    arms=run['config']['arms']
    assert len(arms)==8 and len(seeds)==12 and arms[-1]=='guided'
    if part!='all':
        seeds=[s for s in seeds if (s<205200)==(part=='development')]
    out=dict(part=part,seeds=seeds,run=run,systems={},methods={},comparisons={})
    direct=arms[1:5]
    if prefix:
        # A separate, explicitly incomplete scorecard. Keep all systems
        # and account even for unfinished methods using zero residual cost.
        complete=[k for k in arms if all((folder/f'{s}_{k}.json').exists() for s in run['config']['seeds'])]
        assert set(arms)-set(complete)<=set(['cut','alternate'])
        out['incomplete']={}
        for k in set(arms)-set(complete):
            finished={s:json.loads((folder/f'{s}_{k}.json').read_text()) for s in seeds
                      if (folder/f'{s}_{k}.json').exists()}
            out['incomplete'][k]=dict(complete=list(finished),outstanding=[s for s in seeds if s not in finished],
                    lower_ms=sum(t['delay_ms']*t['all_requests'] for t in finished.values())/
                    sum(json.loads((folder/f'{s}_guided.json').read_text())['all_requests'] for s in seeds))
        arms=complete
        direct=[k for k in direct if k in arms]
    measures={k:[] for k in arms}
    totals={k:np.zeros(4096) for k in arms}
    for seed in seeds:
        with np.load(folder/f'{seed}_world.npz') as raw:w=dict(raw)
        off=w['offset'][:-1]
        lengths=np.diff(w['offset'])
        ram,ssd=[np.add.reduceat(w[k],off) for k in ('r','s')]
        fit=(ram[:,None]<=w['ram'])&(ssd[:,None]<=w['ssd'])
        singly=np.logical_and.reduceat((w['r'][:,None]<=w['ram'])&
                                     (w['s'][:,None]<=w['ssd']),off,0)
        n=len(w['ram'])
        cpu=w['cpu'][:48]
        best=(w['work'][None,:,:]/cpu[:,None,:]).min(2)
        # For every arbitrary execution, task's realized service time is at
        # least its demand divided by the fastest available rate in the horizon.
        # The arrival reference stored by the engine may itself be too high.
        ratio=(best.min(0)[None,:]/best).reshape(16,3,-1).min(1)
        ratio=np.minimum.reduceat(ratio,off,axis=1)
        sysrow=dict(nodes=n,businesses=len(off),stages=len(w['r']),capacity=float(cpu.mean(0).sum()),
               users=int(w['users'].sum()),plans=float(w['plan']),population_factor=float(w['population_factor']),
               all_fit=int(fit.all(0).sum()),none_fit=int((~fit.any(0)).sum()),pairs=int(fit.size),
               fits=int(fit.sum()),split_only=int((singly&~fit).sum()),
               ssd_exclusions=int((ssd[:,None]>w['ssd']).sum()),
               ram_sets=float(w['ram'].sum()/ram.sum()),ssd_sets=float(w['ssd'].sum()/ssd.sum()),
               RAM_GiB=[float(w['ram'].min()),float(w['ram'].max())],
               SSD_GiB=[float(w['ssd'].min()),float(w['ssd'].max())],
               fastest_hosts=int(len(set(w['work'].argmin(1)))))
        out['systems'][seed]=sysrow
        common=None
        for arm in arms:
            name=folder/f'{seed}_{arm}'
            r=json.loads(name.with_suffix('.json').read_text())
            assert r['sha']==run['sha'] and r['hours']==4
            with np.load(name.with_suffix('.npz')) as raw:a=dict(raw)
            assert len(a['stats'])==17
            fin={k:v[-1] for k,v in a.items()}
            s=summary(fin,14400,w)
            assert s['delay_ms']==r['delay_ms']
            ex=[a['seen'],a['meta'][:,6:8],a['stats'][:,:,[0,3,22,23]]]
            if common is None:common=ex
            for l,h in zip(common,ex):np.testing.assert_array_equal(l,h)
            counts=fin['stats'][:,0]
            Q=counts.sum()
            sysrow.update(requests=int(Q),hz=Q/14400)
            actual=a['stats'][:16,:,23]-a['stats'][:16,:,3]
            floor=(np.diff(actual,axis=0,prepend=0)*ratio).sum()+fin['stats'][:,3].sum()
            sysrow['floor_ms']=1000*floor/Q
            before=a['meta'][7,1]
            switches=0
            cost=[]
            for z in (0,8):
                x=a['target'][z].astype(bool)
                verify(w,x)
                if z:
                    verify(w,x|(a['refs'][z-1]>0))
                    switches=int((a['target'][0]!=x).sum())
                if arm=='protect':assert np.array_equal(np.repeat(x[off],lengths,axis=0),x)
                assert np.all(a['target'][z:z+8]==x)
                union=np.logical_and.reduceat(x,off,0)
                arrivals=a['stats'][z+7,:,0]-(a['stats'][z-1,:,0] if z else 0)
                cost.append([x.sum(),w['r']@x.sum(1)/w['ram'].sum(),
                             w['s']@x.sum(1)/w['ssd'].sum(),
                             arrivals@union.any(1),arrivals@union.sum(1)])
            u=np.sum(cost,axis=0)
            v=fin['stats'].sum(0)
            if arm=='protect':assert v[20]==0
            if arm in ('guided','portfolio','joint'):
                assert all(len(p['probes'])==16 for p in r['plans'])
            item=dict(seed=seed,Q=int(Q),total=v[2],ms=s['delay_ms'],stable=s['stable'],
                gap=s['meta']['max_gap'],numeric=s['meta']['numeric_pass'],
                error=max(s['checks'].values()),peak=s['meta']['peak'],boundary=s['meta']['boundary'],
                drain=s['meta']['drain_s'],longest=s['longest_s'],inflight=before,flip=switches,
                copies=u[0]/2,ram=u[1]/2,ssd=u[2]/2,whole_available=u[3]/Q,whole_counts=u[4]/Q,
                util=fin['offered'].sum()/(cpu.sum()*300),busy_max=(fin['offered']/(cpu.sum(0)*300)).max(),
                network_max=(fin['traffic']/(w['bw'][:48].sum(0)*300)).max(),
                seconds=r['sim_s'],planning=sum(p['seconds'] for p in r['plans']),
                logical=v[10],remote=v[12],remote_count=v[13],stages=v[14],
                **s['ms'])
            measures[arm].append(item)
            totals[arm]+=fin['hist']
    out['raw']=measures
    for arm,rows in measures.items():
        a={k:np.array([r[k] for r in rows]) for k in rows[0]}
        wt=a['Q']/a['Q'].sum()
        m={k:float(wt@a[k]) for k in ('ms','cpu','wire','ingress','middle','solo_wire','solo_cpu',
                                    'upload','whole_available','whole_counts')}
        m.update({k:float(a[k].max()) for k in ('error','gap','boundary','drain','longest','peak')})
        m.update({k:float(a[k].mean()) for k in ('ram','ssd','copies','flip','util','busy_max','network_max')})
        m.update(requests=int(a['Q'].sum()),stages=int(a['stages'].sum()),stable=int(a['stable'].sum()),
                 numerical=int(a['numeric'].sum()),partial=int((a['inflight']>0).sum()),
                 wire_share=m['wire']/m['ms'],logical=a['logical'].sum()/a['Q'].sum(),
                 remote=a['remote'].sum()/a['Q'].sum(),split=a['remote'].sum()/a['logical'].sum(),
                 cross=a['remote_count'].sum()/(a['stages'].sum()-a['Q'].sum()),
                 p99=pct(totals[arm],.99),p999=pct(totals[arm],.999),
                 sim=a['seconds'].sum(),plan=a['planning'].sum())
        out['methods'][arm]=m
        print(arm,*(round(m[k],3) for k in ('ms','wire_share','cpu','middle','stable','remote','logical','util','boundary','longest')))
    best=min(direct,key=lambda k:out['methods'][k]['ms'])
    o=out['methods']
    rng=np.random.default_rng(205987)
    idx=rng.integers(len(seeds),size=(10000,len(seeds)))
    def avg(k):
        arr=np.array([v['total'] for v in measures[k]])
        num=np.array([v['Q'] for v in measures[k]])
        return 1000*arr[idx].sum(1)/num[idx].sum(1)
    def compare(v,y):
        return dict(ms=float(v-y),relative=float(1-y/v))
    for arm in (*arms[:-1],'best_direct'):
        key=best if arm=='best_direct' else arm
        x=np.minimum.reduce([avg(k) for k in direct]) if arm=='best_direct' else avg(arm)
        y=avg('guided')
        p=compare(o[key]['ms'],o['guided']['ms'])
        p.update(ci_ms=np.percentile(x-y,[2.5,97.5]).tolist(),
                 ci_frac=np.percentile(1-y/x,[2.5,97.5]).tolist(),
                 wins=sum(int(x['ms']>y['ms']) for x,y in zip(measures[key],measures['guided'])))
        out['comparisons'][arm]=p
    out['direct']=best
    out['optimistic_ms']=sum(s['floor_ms']*s['requests'] for s in out['systems'].values())/o[best]['requests']
    out['joint_ms_ceiling_for_gain']=min(o[best]['ms']-30,.85*o[best]['ms'],
                                o['portfolio']['ms']-30,.85*o['portfolio']['ms'],.8*o['protect']['ms'])
    print('best',best,out['comparisons']['best_direct'],out['joint_ms_ceiling_for_gain'])
    if prefix:
        out['direct_certified']=all(v['lower_ms']>o[best]['ms'] for v in out['incomplete'].values())
        print(out['incomplete'],out['direct_certified'])
    path=folder/(prefix+('audit.json' if part=='all' else 'audit_'+part+'.json'))
    path.write_text(json.dumps(out,indent=1,allow_nan=False))

if __name__=='__main__':
    for p in ['development','additional','all']:
        print(p)
        audit(sys.argv[1],p)
