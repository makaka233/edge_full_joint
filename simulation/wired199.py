"""Wired opportunity, without charging co-resident bytes or discarding failures.
Use --label port for the base system and --label delivery for the amendment.
"""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

from simulation.compare199 import ROOT, MAIN, ARMS, SIMPLE
from simulation.world199 import make as base
from simulation.products199 import make as delivery


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def one(folder, seed, arm, w, label):
    path=folder/f'{seed}_{arm}'
    j=read(path.with_suffix('.json'))
    n=len(w['ram'])
    with np.load(path.with_suffix('.npz')) as d:
        z=d['stats'][-1]
        a=z.sum(0)
        visits=d['visits'][-1]
        x=d['x']
        hash_trace=d['meta'][:,6:8]
        seen=d['seen']
        occupancy=d['offered'][-1].sum()
        rx=d['sent'][-1,n:n*2].sum()-d['sent'][-1,-1]
        tx=d['sent'][-1,:n].sum()
    assert np.isclose(tx,a[9],rtol=1e-7) and np.isclose(rx,a[9],rtol=1e-7)
    if label != 'port':
        peer=ROOT/'port'/path.with_suffix('.npz').name
        with np.load(peer) as ref:
            np.testing.assert_array_equal(hash_trace,ref['meta'][:len(x),6:8])
            np.testing.assert_array_equal(seen,ref['seen'][:len(x)])
            np.testing.assert_array_equal(z[:,[0,3,22,23]],ref['stats'][len(x)-1][:,[0,3,22,23]])
    diffs=[];separate=[];served=[]
    for b,(lo,hi) in enumerate(zip(w['offset'],w['offset'][1:])):
        rows=visits[lo:hi]
        # Necessary cross-host counts, conditional on these stage-visit marginals.
        diffs.append(float(np.abs(np.diff(rows,axis=0)).sum()/2))
        separate.append(int(z[b,0]-rows.min(axis=0).sum()))
        served.append(float((np.diff(seen[:,:,b],axis=0,prepend=0)*x[:,lo:hi,:].min(1)).sum()))
    assert (z[:,13]>=diffs).all()
    return dict(arm=arm,n=int(a[0]),cost=float(a[2]),stage_wire=float(a[20]),result=float(a[21]),
        upload=float(a[3]),ingress=float(a[19]),wire=float(a[5]),compute=float(a[4]),
        before_ready=float(a[6]),solo_wire=float(a[11]),work=float(occupancy),
        traffic=float(a[9]),internal=float(a[10]),sent=float(a[12]),
        visited_edges=int(a[14]-a[0]),remote=int(a[13]),forced=sum(diffs),
        broken=sum(separate),whole_site=sum(served),
        by_b=z[:,[0,2,5,19,20,21,10,12,13]].tolist(),stable=j['stable'],
        numeric_pass=bool(j['meta']['numeric_pass'] and j['gap']<=1.e-7))


def pool(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n=total('n')
    ms=lambda k:1000*total(k)/n
    by=np.sum([r['by_b'] for r in rows],axis=0)
    return dict(n=n,ms=ms('cost'),wired=ms('wire'),share=total('wire')/total('cost'),
        stage=ms('stage_wire'),result=ms('result'),ingress=ms('ingress'),
        shared_minus_start=ms('wire')-ms('solo_wire'),compute=ms('compute'),
        installed_wait=ms('before_ready'),air=ms('upload'),unstable=sum(not r['stable'] for r in rows),
        mean_pass=bool(200<=ms('cost')<=400),wire_pass=bool(.15<=total('wire')/total('cost')<=.40),
        numerical_pass=all(r['numeric_pass'] for r in rows),
        all_checks=bool(200<=ms('cost')<=400 and .15<=total('wire')/total('cost')<=.40
                        and all(r['stable'] and r['numeric_pass'] for r in rows)),
        actual_mib=total('traffic')/n, intermediate_mib=total('internal')/n,
        remote_mib=total('sent')/n,remote_fraction=total('sent')/total('internal'),
        remote_edges=total('remote')/total('visited_edges'),
        marginal_bound=total('forced')/max(total('remote'),1),
        requests_split_at_least=total('broken')/n,
        home_chain=total('whole_site')/n, by_b={chr(65+i): dict(n=int(b[0]),
             e2e_ms=b[1]*1000/b[0],wire_contribution_ms=b[2]*1000/n,
             middle_contribution_ms=b[4]*1000/n,return_contribution_ms=b[5]*1000/n,
             cross_fraction=b[7]/b[6]) for i,b in enumerate(by)})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--label',choices=['port','delivery','delivery_long','exit','exit_long','route','route_long'],required=True)
    label=ap.parse_args().label
    folder=ROOT/label
    comparison=read(folder/'comparison.json')
    assert comparison['complete'] and tuple(comparison['seeds'])==MAIN
    ((sha,dll,seconds,cold),)=comparison['versions']
    assert not cold and seconds==(86400 if label in ('delivery','exit','route') else 14*86400)
    binary={'exit':'exit199.dll','route':'route199.dll'}.get(label.split('_')[0],'physical199.dll')
    assert sha256((ROOT/binary).read_bytes()).hexdigest()==dll
    groups={}
    best={}
    stable_best={}
    for seed in MAIN:
        w=(base if label=='port' else delivery)(seed,1)
        items={arm:one(folder,seed,arm,w,label) for arm in ARMS}
        best[seed]=min(SIMPLE,key=lambda k:items[k]['cost'])
        stable_best[seed]=min((k for k in SIMPLE if items[k]['stable']),
                              key=lambda k:items[k]['cost'],default=None)
        groups[seed]=items
    table={arm:pool([g[arm] for g in groups.values()]) for arm in ARMS}
    table['oracle']=pool([g[best[s]] for s,g in groups.items()])
    if all(stable_best.values()):
        table['stable_oracle']=pool([g[stable_best[s]] for s,g in groups.items()])
    gains={}
    for arm in ('joint','dynamic'):
        gains[arm]={k:table['oracle'][k]-table[arm][k] for k in
                    ('ms','wired','stage','result','ingress','compute','installed_wait')}
    for k,v in table.items():
        print(k,' '.join(f'{v[a]:.5g}' for a in ('ms','share','wired','stage','result','compute','remote_fraction','unstable')))
    out=dict(version=sha,dll=dll,seconds=seconds,label=label,table=table,oracle=best,
        stable_oracle=stable_best,engineering_pass=comparison['engineering_pass'],
        ms_saved_vs_best_simple=gains,groups=groups,notes=[
          'The best simple comparator is retrospective. All requests and systems included.',
          'Conditional visit bounds fix actual placement marginals. They do not bound a different scheduler.',
          'Wired includes input to first stage, inter-stage and return to ingress. No wireless or deployment waiting.',
          'Both retrospective benchmarks are listed if each system has a stable simple strategy.',
          'The physical and numerical checks exclude the separate relative-gain test.'])
    (folder/'wire.json').write_text(json.dumps(out,indent=1,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
