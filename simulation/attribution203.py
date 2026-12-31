"""Matched, whole-panel physical attribution on the frozen REBUILD203 system."""
import sys
import hashlib
import json
import numpy as np
from training.physical203 import ROOT,make,save
from simulation.envelope203 import SEEDS,aggregate,ledger
from simulation.control203 import verify


def structural(w,x0,v0,x,v):
    """Physical/assignment diagnostics, never used as planning features."""
    r=np.stack([w['r'],w['s']])
    cap=np.stack([w['ram'],w['ssd']])
    free=cap-r@x0
    assert np.array_equal(v0.sum(1),v.sum(1))
    keep=x*x0
    changed=(x!=x0).any(1)
    add=x>x0
    can=(r.T[:,:,None]<=free+1.e-10).all(1)
    blocked=add&~can
    old=v0.sum(1,keepdims=True)
    unused=(x0>0)&(v0<=.01*old)
    churn=.5*np.abs(v-v0).sum(1)
    # An explicit sequence of legal one-row changes is a reachability
    # certificate only. It does not claim the path has decreasing cost.
    y=x0.copy()
    for i in np.flatnonzero(keep.any(1)):
        y[i]=keep[i]
        verify(w,y)
    while not np.array_equal(y,x):
        for i in np.flatnonzero((y!=x).any(1)):
            if (r@y+r[:,i,None]*(x[i]-y[i])<=cap+1.e-10).all():
                y[i]=x[i]
                verify(w,y)
                break
        else:break
    return dict(initial=int(x0.sum()),unused=int(unused.sum()),free_sites=int((can&(x0==0)).sum()),
                stages=len(x),added=int(add.sum()),blocked=int(blocked.sum()),
                final=int(x.sum()),served=int(v.sum()),from_add=int(v[add].sum()),
                from_blocked=int(v[blocked].sum()),changed=int(changed.sum()),
                common=int(keep.any(1).sum()),one_row_certificate=bool(np.array_equal(y,x)),
                shifted=int(churn.sum()),untouched=int(churn[~changed].sum()),
                from_removals=int(v0[x<x0].sum()))


def verify_trace(w,x,y,info):
    assert info['initial_sha']==hashlib.sha256(x.tobytes()).hexdigest()
    check=info['verification']
    trajectory=check['changes']
    assert 8*sum('costs' in c for c in trajectory)==check['calls']
    assert info['probes']==1070 and len(info['steps'])==48 and all(s[0]==16 for s in info['steps'])
    selected=8*int(info['selected'])
    assert [o['epoch'] for o in trajectory]==[i for i,s in enumerate(info['steps'][:selected]) if s[1]]
    previous=x.copy()
    data=[]
    for item in trajectory:
        after=previous.copy()
        after.flat[item['layout_delta']]^=1
        verify(w,after)
        rows=np.flatnonzero((previous!=after).any(1))
        assert item['rows']==rows.tolist()
        assert len(item['layout_delta'])==info['steps'][item['epoch']][1]
        row=dict(kind=item['kind'],length=len(rows),direct=item['direct'],epoch=item['epoch'])
        if 'costs' in item:
            a=previous.copy()
            b=after.copy()
            ix=item['first']
            a[ix]=after[ix]
            b[ix]=previous[ix]
            verify(w,a)
            verify(w,b)
            assert not np.array_equal(a,previous) and not np.array_equal(b,previous)
            assert np.array_equal(a+b,previous+after)
            q=np.array(item['costs'])
            assert q.shape==(2,4) and np.isfinite(q).all()
            # Gains are positive when the change is beneficial.
            u,l,r,j=q.T
            interaction=l+r-j-u
            net=u-j
            row.update(pair=True,interaction=float(interaction.mean()),gain=float(net.mean()),
                complement=bool((interaction>0).all()),substitute=bool((interaction<0).all()),
                strict_twice=bool(((l>u)&(r>u)&(j<u)).all()),
                strict_once=bool(((l>u)&(r>u)&(j<u)).any()),
                joint_wins_twice=bool(((j<l)&(j<r)&(j<u)).all()),
                positive_twice=bool((net>0).all()),
                extra=float((np.minimum.reduce([u,l,r])-j).mean()))
        data.append(row)
        previous=after
    np.testing.assert_array_equal(previous,y)
    return data


def system(seed,label):
    w=make(seed,1,'diverse')
    d=ROOT/label
    base=json.loads((ROOT/'p16'/'joint_comparison.json').read_text())['systems'][SEEDS.index(seed)]
    assert base['seed']==seed
    structure={}
    audits={}
    old=base['start']
    paths=dict(search='p16',row='p16row',linked=label,parallel=label,easy='p14',
               layers='p14',pooled='p15',separate='p15',whole_service='p14',routed='p14')
    s,_,lib=ledger(seed,w,old,paths[old])
    initial=s['target']
    check=None
    for arm,source in paths.items():
        rec,entry,dll=ledger(seed,w,arm,source)
        assert dll==lib==base['dll']
        np.testing.assert_array_equal(s['meta'][6:8],rec['meta'][6:8])
        np.testing.assert_array_equal(s['seen'],rec['seen'])
        np.testing.assert_array_equal(s['stats'][:,[0,3,22,23]],rec['stats'][:,[0,3,22,23]])
        np.testing.assert_allclose(s['stats'][:,10],rec['stats'][:,10],rtol=1.e-12)
        if arm in ('row','search','parallel','linked'):
            a=json.loads((ROOT/source/f'{seed}_{arm}.json').read_text())['open_probe_ms']
            assert a['start']==old and a['probes']==1070
            if check is None:check=a
            for key in a['start_values']:
                assert abs(a['start_values'][key]-check['start_values'][key])<1.e-6
            assert abs(a['candidates'][0]-check['candidates'][0])<1.e-6
            structure[arm]=structural(w,initial,s['visits'],rec['target'],rec['visits'])
            if arm in ('linked','parallel'):
                audits[arm]=verify_trace(w,initial,rec['target'],a)
                entry['audit_s']=a['verification']['elapsed']
                entry['extra_probes']=a['verification']['calls']
                base['arms'][arm]=entry
            else:assert abs(base['arms'][arm]['ms']-entry['ms'])<1e-7
        else:assert abs(base['arms'][arm]['ms']-entry['ms'])<1e-7
    base.update(structure=structure,confirmation=audits)
    save(d/f'attribution_{seed}.json',base)
    return base


def changes(part,arm):
    rows=[a['structure'][arm] for a in part]
    s={k:sum(row[k] for row in rows) for k in rows[0]}
    s['unused_pct']=100*s['unused']/s['initial']
    s['free_per_stage']=s['free_sites']/s['stages']
    for k in ['from_add','from_blocked','shifted','untouched','from_removals']:
        s[k+'_pct']=100*s[k]/s['served']
    s['unchanged_share_of_shift_pct']=100*s['untouched']/max(1,s['shifted'])
    return s


def splits(part,arm):
    items=[row for a in part for row in a['confirmation'][arm]]
    pairs=[a for a in items if a.get('pair',False)]
    z=dict(accepted=len(items),multi=sum(a['length']>1 for a in items),
           no_direct_multi=sum(a['length']>1 and a['direct']==0 for a in items),
           fewer_direct=sum(a['length']>a['direct'] for a in items),pairs=len(pairs),
           repeated_systems=sum(any(x.get('strict_twice',False) for x in a['confirmation'][arm]) for a in part))
    for k in ('complement','substitute','strict_twice','strict_once','joint_wins_twice','positive_twice'):
        z[k]=sum(a[k] for a in pairs)
    for k in ('interaction','gain','extra'):
        z[k]=dict(mean=float(np.mean([a[k] for a in pairs])),median=float(np.median([a[k] for a in pairs]))) if pairs else {}
    z['kinds']={k:sum(a['kind']==k for a in items) for k in ['merge','exchange','path','row']}
    return z

def report(rows,label):
    groups={}
    for key,part in [('first',rows[:8]),('second',rows[8:]),('total',rows)]:
        # The original aggregator expects per-arm mathematical bounds.
        # The free bound is identical, no fixed bound is assumed for new arms.
        view=[]
        for row in part:
            view.append(dict(row,arms={k:v for k,v in row['arms'].items() if k not in ('linked','parallel')}))
        g=aggregate(view)
        g.pop('basic')
        n=np.array([row['requests'] for row in part])
        ix=np.random.default_rng(3203).integers(len(part),size=(20000,len(part)))
        for arm in ('linked','parallel'):
            a=[r['arms'][arm] for r in part]
            out={k:float(np.average([v[k] for v in a],weights=n)) for k in
                 'ms cpu wire middle solo_cpu solo_wire wait_cpu wait_net ingress upload copies cpu_pct ram_pct'.split()}
            for k in ['boundary','drain','peak','gap','error']:out[k]=max(v[k] for v in a)
            for k in ['wall','plan','stable','ge1','ge10','extra_probes','audit_s']:out[k]=sum(v[k] for v in a)
            out['share']=100*out['wire']/out['ms']
            out['missed']=[r['seed'] for r,v in zip(part,a) if not (200<=v['ms']<=400 and 15<=100*v['wire']/v['ms']<=40)]
            out['split']=splits(part,arm)
            g['arms'][arm]=out
            for other in part[0]['arms']:
                if other==arm:continue
                ref=np.array([r['arms'][other]['ms'] for r in part])
                delta=ref-np.array([v['ms'] for v in a])
                diff=(delta*n)[ix].sum(1)
                boot=diff/n[ix].sum(1)
                g['differences'][arm+'_vs_'+other]=dict(ms=float(np.average(delta,weights=n)),
                    pct=100*float((delta@n)/(ref@n)),wins=int(sum(delta>1.e-7)),
                    interval=np.percentile(boot,[2.5,97.5]).tolist(),
                    pct_interval=np.percentile(100*diff/(ref*n)[ix].sum(1),[2.5,97.5]).tolist())
        g['structure']={k:changes(part,k) for k in ('row','search','parallel','linked')}
        a=g['arms']['linked']
        e=g['differences']['linked_vs_easy']
        g['basic']=bool(200<=a['ms']<=400 and 15<=a['share']<=40 and
            g['differences']['linked_vs_whole_service']['pct']>=20 and e['ms']>0
            and all(m['stable']==len(part) for m in g['arms'].values()))
        g['large']=bool(g['basic'] and e['ms']>=30 and e['pct']>=15)
        g['stronger']=all(g['differences']['linked_vs_'+k]['ms']>0 for k in ('row','search','parallel'))
        groups[key]=g
    save(ROOT/label/'attribution.json',dict(summary=groups,systems=rows))


if __name__=='__main__':
    label=sys.argv[1]
    rows=[system(seed,label) for seed in SEEDS]
    report(rows,label)
