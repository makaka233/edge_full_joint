"""Full, paired, naturally drained physical ledger. No incomplete cell omitted."""
import json
import sys
import numpy as np
from training.physical203 import ROOT, STATS, make, summary
from simulation.control203 import verify

def compare(label,first,second,seeds,reference=None):
    d=ROOT/label
    rows=[]
    for seed in seeds:
        identity=None
        for arm in (first,second):
            stem=(ROOT/reference if reference and arm==first else d)/f"{seed}_{arm}"
            a=json.loads(stem.with_suffix('.json').read_text())
            z=np.load(stem.with_suffix('.npz'))
            w=make(seed,(a['seconds']+86399)//86400,a['profile'])
            rec={k:(z[k] if k=='hist' else z[k][-1]) for k in z.files}
            q=summary(rec,a['seconds'],w)
            digest=(a['catalogue_sha'],a['dll'],rec['meta'][6:8].tolist(),
                    rec['stats'][:,[0,3,22]].tolist(),rec['seen'].tolist())
            # The same marked objects are produced in different completion
            # orders. Audit only this floating sum within rounding error.
            if identity is None:
                mid=rec['stats'][:,10].copy()
            else:
                np.testing.assert_allclose(mid,rec['stats'][:,10],rtol=1e-12,atol=1e-10)
            if identity is not None and digest!=identity:raise ValueError(('unpaired',stem))
            identity=digest
            for x in z['target']:verify(w,x)
            limits=300*w['cpu'][:a['seconds']//300].sum(0)
            t=rec['stats'].sum(0)
            r=rec['target']
            lo=w['offset'][:-1]
            whole=np.minimum.reduceat(r,lo,axis=0)
            capacity=np.logical_and.reduce([np.add.reduceat(w[k],lo)[:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
            rows.append(dict(seed=seed,arm=arm,sha=a['sha'],n=len(w['ram']),names=a['names'],N=int(t[0]),
                total=t[2],cpu=t[4],wire=t[5],middle=t[20],solo=t[7],upload=t[3],ingress=t[19],
                bytes_MiB=t[10],remote_MiB=t[12],remote=t[13],edges=t[14]-t[0],stage_count=len(w['p']),
                whole=int(whole.sum()),chains=int(whole.any(1).sum()),types=len(lo),can_fit=capacity.mean(),
                cpu_time=float(rec['offered'].sum()),capacity=float(limits.sum()),
                busiest=float((rec['offered']/limits).max()),boundary=q['meta']['boundary'],
                drain=q['meta']['drain_s'],gap=q['meta']['max_gap'],error=max(q['checks'].values()),
                stable=q['stable'],numeric=q['meta']['numeric_pass'],wall=a['wall_s'],
                tail=q['percentiles_s'],longest=q['longest_s'],cost_ms=q['delay_ms'],
                wire_pct=100*t[5]/t[2]))
    out={}
    for arm in (first,second):
        part=[r for r in rows if r['arm']==arm]
        def total(k):return sum(r[k] for r in part)
        acc={k:1000*total(k)/total('N') for k in ['total','cpu','solo','ingress','wire','middle','upload']}
        acc.update(requests=total('N'),share=100*total('wire')/total('total'),middle_share=100*total('middle')/total('total'),
            logical=total('bytes_MiB')/total('N'),actual=total('remote_MiB')/total('N'),
            remote_share=100*total('remote_MiB')/total('bytes_MiB'),crossings=100*total('remote')/total('edges'),
            busy=100*total('cpu_time')/total('capacity'),max_boundary=max(r['boundary'] for r in part),
            max_drain=max(r['drain'] for r in part),gap=max(r['gap'] for r in part),
            error=max(r['error'] for r in part),complete_chains=total('chains'),chains=total('types'),
            both=int(sum(200<=r['cost_ms']<=400 and 15<=r['wire_pct']<=40 for r in part)),
            stable=sum(r['stable'] for r in part),numeric=sum(r['numeric'] for r in part))
        out[arm]=acc
    ref=np.array([r['total'] for r in rows if r['arm']==first])
    new=np.array([r['total'] for r in rows if r['arm']==second])
    ix=np.random.default_rng(3203).integers(len(ref),size=(20000,len(ref)))
    delta=100*(1-new[ix].sum(1)/ref[ix].sum(1))
    out.update(gain_pct=100*(1-new.sum()/ref.sum()),wins=int((new<ref).sum()),
               interval=np.percentile(delta,[2.5,97.5]).tolist())
    print(json.dumps(out,ensure_ascii=False))
    path=d/(f'audit_{first}.json' if first in ('easy','whole_service') else 'audit.json')
    if a['profile'] in ('matched','products','abstract','separated','sized','diverse'):
        prefix='routed_' if reference==label else ''
        path=d/f'{prefix}audit_{min(seeds)}_{first}.json'
    path.write_text(json.dumps(dict(totals=out,cells=rows),indent=2,allow_nan=False),encoding='utf8')

def panel(label, start):
    """Two comparisons with a single actual scoring trajectory per arm."""
    import hashlib
    from training.physical203 import KEYS
    d=ROOT/label
    arms=('whole_service','layers','easy')
    rows=[]
    units=set()
    for seed in range(start,start+8):
        for arm in arms:
            stem=d/f'{seed}_{arm}'
            a=json.loads(stem.with_suffix('.json').read_text())
            units.add((a['profile'],a['sha'],a['dll']))
            assert a['arm']==arm and a['seconds']==14400 and a['seed']==seed
            w=make(seed,1,a['profile'])
            assert a['catalogue_sha']==hashlib.sha256(b''.join(w[k].tobytes() for k in KEYS)).hexdigest()
            with np.load(stem.with_suffix('.npz')) as z:
                x=z['target'][0]
                verify(w,x)
                st=z['stats'][-1].sum(0)
                lo=w['offset'][:-1]
                if arm=='whole_service':
                    np.testing.assert_array_equal(x,x[lo][w['biz']])
                eff=np.logical_and.reduce([np.add.reduceat(w[k],lo)[:,None]<=w[c]
                                           for k,c in [('r','ram'),('s','ssd')]])
                visits=z['visits'][-1]
                if 'bound' in a:
                    assert a['bound']==(arm=='whole_service')
                    if a['bound']:
                        np.testing.assert_array_equal(visits,visits[lo][w['biz']])
                        assert not st[[12,13,20]].any() and not z['refs'][-1].any()
                assert not visits[~x.astype(bool)].any()
                use=visits[~eff[w['biz']]].sum()
                rows.append(dict(seed=seed,arm=arm,n=int(st[0]),ms=a['delay_ms'],
                        cpu=a['ms']['cpu'],solo=a['ms']['solo_cpu'],wire=a['ms']['wire'],
                        middle=a['ms']['middle'],wire_solo=a['ms']['solo_wire'],
                        actual=st[12],logical=st[10],stages=visits.sum(),restricted=use,
                        over1=int(st[16]),longest=a['longest_s'],max_open=a['meta']['boundary'],
                        stable=a['stable'],init_s=a['elapsed_D_s'],wall_s=a['wall_s']))
    assert len(units)==1
    result=dict(version=sorted(units),systems=rows,panel={})
    for arm in arms:
        part=[a for a in rows if a['arm']==arm]
        def tot(k):return sum(r[k] for r in part)
        def avg(k):return sum(r[k]*r['n'] for r in part)/tot('n')
        result['panel'][arm]=dict(requests=tot('n'),mean=avg('ms'),cpu=avg('cpu'),solo=avg('solo'),
          wire=avg('wire'),wire_pct=100*avg('wire')/avg('ms'),inter=avg('middle'),
          inter_pct=100*avg('middle')/avg('ms'),wire_wait=avg('wire')-avg('wire_solo'),
          actual_mib=tot('actual')/tot('n'),logical_mib=tot('logical')/tot('n'),
          restricted_pct=100*tot('restricted')/tot('stages'),over1=tot('over1'),
          max_open=max(r['max_open'] for r in part),max_time=max(r['longest'] for r in part),
          stable=sum(r['stable'] for r in part),initial_s=tot('init_s'),wall_s=tot('wall_s'))
    for first in ('whole_service','easy'):
        compare(label,first,'layers',list(range(start,start+8)))
        audit=json.loads((d/f'audit_{start}_{first}.json').read_text())['totals']
        result[first]=audit
        assert audit[first]['numeric']==8 and audit['layers']['numeric']==8
    joint=result['panel']['layers']
    result['gate']=dict(stability=all(x['stable']==8 for x in result['panel'].values()),
                         latency=200<=joint['mean']<=400,wire=15<=joint['wire_pct']<=40,
                         gain=result['whole_service']['gain_pct']>=20,
                         simple=result['easy']['gain_pct']>0)
    (d/f'panel_{start}.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')


def complete(label):
    """A release decision requires every scheduled system and strategy."""
    path=ROOT/label
    seeds=[*range(2034401,2034409),*range(2034501,2034509)]
    arms=('whole_service','layers','easy')
    missing=[f'{s}_{a}' for s in seeds for a in arms
             if not (path/f'{s}_{a}.json').exists() or not (path/f'{s}_{a}.npz').exists()]
    if missing:
        raise RuntimeError(f'not accepted, {len(missing)} incomplete cells: {missing}')
    panels=[]
    for first in (2034401,2034501):
        panel(label,first)
        panels.append(json.loads((path/f'panel_{first}.json').read_text()))
    assert panels[0]['version']==panels[1]['version']
    systems=[]
    for seed in seeds:
        obj={a:json.loads((path/f'{seed}_{a}.json').read_text()) for a in arms}
        base,split,simple=map(obj.get,arms)
        assert base['bound'] and not split['bound'] and not simple['bound']
        if base['profile'] in ('sized','diverse'):
            supply=make(seed,1,base['profile'])['supply_audit']
            assert all(o['supply']==supply for o in obj.values())
            assert supply['whole_cover'] and supply['ingress_upper_gbps']<supply['min_link_gbps']
        assert base['ms']['middle']==0.0
        delay=split['delay_ms']
        share=100*split['ms']['wire']/delay
        saving=base['ms']['cpu']-split['ms']['cpu']
        extra=split['ms']['wire']-base['ms']['wire']
        net=base['delay_ms']-delay
        np.testing.assert_allclose(saving-extra,net,rtol=1.e-7,atol=1.e-6)
        systems.append(dict(seed=seed,requests=base['all_requests'],
           stable=all(o['stable'] for o in obj.values()),whole_ms=base['delay_ms'],split_ms=delay,
           easy_ms=simple['delay_ms'],wire_pct=share,inter_ms=split['ms']['middle'],
           cpu_saved_ms=saving,wire_extra_ms=extra,net_ms=net,
           beats_easy_ms=simple['delay_ms']-delay,
           both=200<=delay<=400 and 15<=share<=40))
    n=sum(r['requests'] for r in systems)
    means={k:sum(r[k]*r['requests'] for r in systems)/n for k in
        ('whole_ms','split_ms','easy_ms','inter_ms','cpu_saved_ms','wire_extra_ms','net_ms','beats_easy_ms')}
    means['wire_pct']=sum(r['wire_pct']*r['split_ms']*r['requests'] for r in systems)/n/means['split_ms']
    report=dict(versions=panels[0]['version'],all_requests=n,means=means,
        groups=[g['gate'] for g in panels],both=sum(r['both'] for r in systems),
        stable=sum(r['stable'] for r in systems),systems=systems,
        registered_pass=all(all(g['gate'].values()) for g in panels))
    (path/'complete.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='systems'}))


def routed(label,control):
    """Pair the new arm with all frozen controls. Never select by system."""
    from training.physical203 import KEYS
    import hashlib
    root=ROOT/label
    refs=('whole_service','easy','layers')
    groups=[]
    versions=set()
    for start in (2034401,2034501):
        seeds=list(range(start,start+8))
        for seed in seeds:
            entry=root/f'{seed}_routed'
            a=json.loads(entry.with_suffix('.json').read_text())
            assert a['profile'] in ('sized','diverse') and a['arm']=='routed' and not a['bound']
            assert a['seed']==seed and a['seconds']==14400
            assert len(a['open_probe_ms']['candidates'])==6
            w=make(seed,1,a['profile'])
            assert a['catalogue_sha']==hashlib.sha256(b''.join(w[k].tobytes() for k in KEYS)).hexdigest()
            assert a['supply']==w['supply_audit']
            versions.add((a['sha'],a['dll']))
            with np.load(entry.with_suffix('.npz')) as z:
                assert not z['visits'][0][~z['target'][0].astype(bool)].any()
            for name in refs:
                legacy=json.loads((ROOT/control/f'{seed}_{name}.json').read_text())
                assert legacy['bound']==(name=='whole_service')
                assert legacy['seconds']==a['seconds'] and legacy['supply']==a['supply']
                assert len(legacy['open_probe_ms']['candidates'])==6
        block=dict(first=start)
        for ref in refs:
            compare(label,ref,'routed',seeds,control)
            prefix='routed_' if control==label else ''
            report=json.loads((root/f'{prefix}audit_{start}_{ref}.json').read_text())
            stats=report['totals']
            before,after=stats[ref],stats['routed']
            assert before['numeric']==after['numeric']==8
            saved=before['cpu']-after['cpu']
            extra=after['wire']-before['wire']
            np.testing.assert_allclose(saved-extra,before['total']-after['total'],atol=1e-6)
            block[ref]=dict(percent=stats['gain_pct'],interval=stats['interval'],
                 wins=stats['wins'],ref_ms=before['total'],cpu_saved=saved,
                 wire_extra=extra,net_ms=saved-extra,stable=before['stable'],
                 ref_planner_s=sum(json.loads((ROOT/control/f'{s}_{ref}.json').read_text())['elapsed_D_s'] for s in seeds))
        block['routed']=after
        block['planner_s']=sum(json.loads((root/f'{s}_routed.json').read_text())['elapsed_D_s'] for s in seeds)
        block['base_gate']=bool(after['stable']==8 and all(block[r]['stable']==8 for r in refs)
            and 200<=after['total']<=400 and 15<=after['share']<=40
            and block['whole_service']['percent']>=20 and block['easy']['percent']>0)
        groups.append(block)
    assert len(versions)==1
    final=dict(versions=sorted(versions),reference=control,groups=groups)
    (root/'paired.json').write_text(json.dumps(final,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(final))


def contrast(label,baseline,extra):
    """Measure a change of contrast. Preserve both original arms and methods."""
    base=ROOT/baseline
    alt=ROOT/label
    for d in (base,alt):
        if not (d/'complete.json').exists(): raise ValueError('missing full baseline')
    for d in (ROOT/extra,alt):
        if not (d/'paired.json').exists(): raise ValueError('missing common-replica audit')
    mechanisms=('whole_service','easy','layers','routed')
    rows=[]
    for start in (2034401,2034501):
        for seed in range(start,start+8):
            cells={}
            identity=None
            for profile in ('sized','diverse'):
                w=make(seed,1,profile)
                freq=w['work']
                fit=np.logical_and.reduce([np.add.reduceat(w[k],w['offset'][:-1])[:,None]<=w[c]
                                           for k,c in [('r','ram'),('s','ssd')]])
                cells[profile]={}
                for arm in mechanisms:
                    directory=(ROOT/extra if arm=='routed' else base) if profile=='sized' else alt
                    path=directory/f'{seed}_{arm}'
                    a=json.loads(path.with_suffix('.json').read_text())
                    assert a['profile']==profile and a['bound']==(arm=='whole_service')
                    with np.load(path.with_suffix('.npz')) as z:
                        stats=z['stats'][-1]
                        regions=a['supply']['regions']
                        assert not z['seen'][-1,regions:].any()
                        signature=(z['meta'][-1,6:8].tolist(),z['seen'][-1,:regions].tolist(),stats[:,[0,3,22]].tolist())
                        if identity is None:
                            identity=signature
                            mid=stats[:,10].copy()
                        assert identity==signature
                        np.testing.assert_allclose(mid,stats[:,10],rtol=1e-12,atol=1.e-8)
                        st=stats.sum(0)
                        v=z['visits'][-1]
                        x=z['target'][-1]
                        cells[profile][arm]=dict(n=a['all_requests'],ms=a['delay_ms'],stable=a['stable'],
                            score_s=a['elapsed_D_s'],wall_s=a['wall_s'],cpu=a['ms']['cpu'],wire=a['ms']['wire'],
                            middle=a['ms']['middle'],solo=a['ms']['solo_cpu'],floor_cpu=a['ms']['floor']-a['ms']['upload'],
                            wire_wait=a['ms']['wire']-a['ms']['solo_wire'],stages=int(v.sum()),
                            fastest=int(v[freq==freq.min(1,keepdims=True)].sum()),selective=int(v[~fit[w['biz']]].sum()),
                            ram=float(w['r']@x.sum(1)),available_ram=w['ram'].sum(),
                            disk=float(w['s']@x.sum(1)),available_disk=w['ssd'].sum(),
                            cpu_s=st[8],capacity_s=300*w['cpu'][:48].sum(),
                            over1=int(st[16]),over10=int(st[17]),over128=int(st[18]))
            rows.append(dict(seed=seed,**cells))
    report={}
    for name,group in [('first',rows[:8]),('second',rows[8:]),('total',rows)]:
        counts=np.array([x['sized']['easy']['n'] for x in group])
        def avg(vec):return float(np.average(vec,weights=counts))
        def vec(p,a,k='ms'):return np.array([x[p][a][k] for x in group])
        def total(p,a,k):return float(vec(p,a,k).sum())
        block=dict(requests=int(counts.sum()))
        for p in ('sized','diverse'):
            block[p]={}
            for arm in mechanisms:
                rec={k:avg(vec(p,arm,k)) for k in ('ms','cpu','wire','middle','solo','floor_cpu','wire_wait')}
                for k,m in [('fastest','stages'),('selective','stages'),('cpu_s','capacity_s'),
                            ('ram','available_ram'),('disk','available_disk')]:
                    rec[k+'_pct']=100*total(p,arm,k)/total(p,arm,m)
                for k in ('stable','over1','over10','over128','wall_s','score_s'):
                    rec[k]=total(p,arm,k)
                rec['share']=100*rec['wire']/rec['ms']
                rec['vs_easy']=avg(vec(p,'easy'))-rec['ms']
                rec['vs_whole_pct']=100*(1-rec['ms']/avg(vec(p,'whole_service')))
                block[p][arm]=rec
        ix=np.random.default_rng(3203).integers(len(group),size=(20000,len(group)))
        for method in ('layers','routed'):
            difference=(vec('diverse','easy')-vec('diverse',method))-(vec('sized','easy')-vec('sized',method))
            paired=(difference[ix]*counts[ix]).sum(1)/counts[ix].sum(1)
            block['contrast_'+method]=dict(ms=avg(difference),wins=int((difference>0).sum()),
               interval_ms=np.percentile(paired,[2.5,97.5]).tolist())
        report[name]=block
    (alt/'contrast.json').write_text(json.dumps(dict(summary=report,systems=rows),indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(report['total']))


if __name__=='__main__':
    if sys.argv[1]=='contrast':
        contrast(*sys.argv[2:5])
    elif sys.argv[1]=='routed':
        routed(sys.argv[2],sys.argv[3])
    elif sys.argv[1]=='complete':
        complete(sys.argv[2])
    elif sys.argv[1]=='panel':
        panel(sys.argv[2],int(sys.argv[3]))
    else:
        compare(*sys.argv[1:4],list(map(int,sys.argv[4:])))
