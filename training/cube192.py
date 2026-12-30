"""Three-way crossed physical intervention for REBUILD192. Evaluation only."""
import argparse
from itertools import product
from pathlib import Path
import json
import time

import numpy as np
import torch

from research.REBUILD192.cube_choices import enumerate_choices
from research.REBUILD192.prefix_cross import physical, require
from simulation.catalog192 import key, provision, draw, M
from simulation.world192 import World, STEP, OUT, Prefix
from training.admission192 import sensor, Opening, frozen
from training.agent192 import sample, estimate
from training.ensemble192 import integrate, policy
from training.management192 import config
from training.persistlogin192 import SYSTEMS, SOURCE, load_models, digest
from training.run192 import start, write

PANEL = OUT/'persistlogin_a'
PINS = {
    PANEL/'run.json': '70de537a05378bf64ef2a3e1bf6b3a005fecba1d274f28d5ceae27259ff606bb',
    PANEL/'summary.json': '2cda45c8d5751f0143c5bc46ffe4b4aeb384b0e3f464e03e515309474eb35184',
    OUT/SOURCE/'w00000.pt': '2e2c476b769a069a48cbd9db01290d2aeb3275745c6417727cd609343957cc50',
    OUT/'h7_linear'/'run.json': 'd7e7e3e2563923c668fb712534b6bc0d0a0faefc32520d7be1dccc6eefef18be'}
H = np.array([1.,-1.,-1.,1.])
LABELS = ('00','01','10','11')
COMPONENTS = ('cpu','wire','radio','startup')


def paths(seq, n, move):
    a,b,c,d,k,v=move
    seq=np.asarray(seq)
    require(seq[-1]==M*n and len({a,b,c,d})==4 and 0<=min(a,b,c,d)
            and max(a,b,c,d)<k<len(seq)-1 and 0<=v<n, 'indices or STOP')
    rows,nodes=divmod(seq[:-1],n)
    require(len(set(rows[[a,b,c,d,k]]))==5 and nodes[a]==nodes[c]==nodes[k]
            and len({nodes[a],nodes[b],nodes[d],v})==4, 'not the registered swap')
    arms=np.tile(seq,(8,1))
    for j,(i,h,l) in enumerate(product((0,1), repeat=3)):
        for flag,r,t in ((i,a,b),(h,c,d)):
            if flag:
                arms[j,[r,t]]=n*rows[[r,t]]+nodes[[t,r]]
        if l:
            arms[j,k]=n*rows[k]+v
        require(len(np.unique(arms[j]))==len(seq), 'duplicate')
    return arms


def eligible(w,arm,k):
    """Full feasible matrices witness all their own prefixes. Check masks independently."""
    n=w.s.n
    row=arm[0,k]//n
    ref=None
    for seq in arm[::2]:
        prev=-1
        with Prefix(w.s,w.pins) as f:
            for j in range(k+1):
                mask=f.choices(prev)
                prev=seq[j]
                require(mask[prev], 'missing path')
            y=mask[row*n:(row+1)*n]
            require(mask[arm[1,k]],'missing conditional alternative')
            if ref is None:
                ref=y
            elif not np.array_equal(ref,y):
                return False
    return True


def select(w,tr,t,log):
    n=w.s.n
    pairs=np.column_stack(divmod(tr.ids[:-1],n))
    options=enumerate_choices(pairs,w.pins,w.s.ram,w.s.disk)
    mark=dict(t=t,possible=len(options),skipped=0)
    log.append(mark)
    order=np.random.default_rng(key('audit',w.s.index,('cube192',t))).permutation(len(options))
    for j in order:
        move=options[j]
        arms=paths(tr.ids,n,move)
        if eligible(w,arms,move[4]):
            return move,arms
        mark['skipped']+=1


def counterfactual(g,odds):
    g=np.asarray(g,dtype=float)
    l=np.asarray(odds,dtype=float)
    require(l.shape==g.shape==(4,) and np.isfinite([l,g]).all(),'bad four-way data')
    def prob(x):
        return np.exp(-np.logaddexp(0.,-x))
    p=prob(l)
    p0=prob(l-H*(H@l)/4)
    return dict(L=l,P=p,P0=p0,mixed_L=H@l,mixed_P=H@p,
                saving=np.mean(g*(p-p0)),matched=(H@g)*(H@p)/16,
                vs_equal=np.mean(g*(p-.5)),accuracy=int(np.sum(g*l>0)))


def readout(actor,z,dynamic,cells):
    b,c=(x.detach().numpy() for x in actor(torch.from_numpy(z)))
    scores=b[cells]+(dynamic*c[cells]).sum(-1)
    return scores[:,1]-scores[:,0]


def score(w,tr,actors,resp,rate,move,arms):
    k=move[4]
    cells=arms[:2,k].copy()
    n=w.s.n
    traces=[]
    for j,seq in enumerate(arms):
        r=tr if not j else sample(w,actors['late'],resp,rate,None,fixed=seq)
        np.testing.assert_array_equal(r.ids,seq)
        np.testing.assert_array_equal(r.z.numpy(),tr.z.numpy())
        require(r.mask[k,cells].all() and r.mask[-1,-1], 'illegal')
        lp,full=r.replay(actors['late'])
        np.testing.assert_allclose(lp.numpy(),r.logp,atol=1.e-7,rtol=0)
        np.testing.assert_array_equal(r.x.sum(1),tr.x.sum(1))
        baseline=tr.x if j%2==0 else traces[1]['x'] if j>1 else r.x
        np.testing.assert_array_equal(w.s.ram[:M]@r.x,w.s.ram[:M]@baseline)
        x=np.zeros_like(tr.x)
        x.flat[seq[:-1]]=1
        np.testing.assert_array_equal(x,r.x)
        traces.append(dict(x=x,mask=r.mask[k],dynamic=r.dynamic[k,cells],
                           load=r.load,pair_lp=full[k,cells].numpy(),logp=r.logp))
        if j%2:
            for label in ('dynamic','pair_lp','mask'):
                np.testing.assert_array_equal(traces[j][label],traces[j-1][label])
            np.testing.assert_array_equal(traces[j]['logp'][:k],traces[j-1]['logp'][:k])
    data={label:np.stack([r[label] for r in traces]) for label in traces[0]}
    data.update(cells=cells,z=tr.z.numpy(),paths=arms,pins=w.pins.copy(),rate=rate)
    p=data['pair_lp'][::2]
    logs={tag:readout(a,data['z'],data['dynamic'][::2],cells) for tag,a in actors.items()}
    np.testing.assert_allclose(logs['late'],p[:,1]-p[:,0],rtol=0,atol=1.e-7)
    return data,logs


def probe(w,tr,t,actors,resp,rate,chosen,expected,out):
    move,arms=chosen
    k=move[4]
    data,odds=score(w,tr,actors,resp,rate,move,arms)
    results=[]
    raw=[]
    for x in data['x']:
        r,tape=physical(w,x,expected)
        results.append(r)
        raw.append(tape)
    for name,values in zip(('frames','resources','hist','pulls'),zip(*raw,strict=True),strict=True):
        data[name]=np.stack(values)
    n=int(expected.sum())
    require(n>0 and len({r['whole_prefix']['hash'] for r in results})==1,'different arrivals')
    costs=np.array([[r[c] for c in COMPONENTS] for r in results])
    g=(costs[::2]-costs[1::2])/n
    areas=np.array([r['area'] for r in results])
    gain=(areas[::2]-areas[1::2])/n
    np.testing.assert_allclose(g.sum(1),gain,atol=1.e-8,rtol=1.e-8)
    index=w.s.index
    path=out/f'{index}.npz'
    np.savez_compressed(path,**data)
    r=tr.ids[k]//w.s.n
    return dict(step=t,move=move,cells=data['cells'],covered=bool((tr.ids[:k]//w.s.n==r).any()),
        requests=n,probe_sha=digest(path),results=results,gain=gain,mixed=H@gain,
        sources=g,mixed_sources=H@g,flip=bool(gain.min()<0<gain.max()),
        stable=all(a['backlog']<=10000 and a['drain_s']<=900 for a in results),
        prefix_lp=data['logp'][::2,:k].sum(1),pair_mass=np.exp(data['pair_lp'][::2]).sum(1),
        estimates={k:counterfactual(gain,l) for k,l in odds.items()})

@torch.no_grad()
def one(ix,ref,actors,model,out):
    row=json.loads((PANEL/f'{ix}.json').read_bytes())[2]
    seed=key('audit',ix,'eval')
    require((row['actor'],row['sensors'],row['arm'],row['seed'],row['split'],row['steps'],
             row['index'],row['requests'],row['delay'])==
             (1536,1536,0,seed,'audit',12,ref['index'],ref['requests'],ref['delays_s'][2]),'wrong panel')
    filename=PANEL/f'{ix}_1536_1536.npz'
    require(digest(filename)==row['tape_sha256'],'modified tape')
    with np.load(filename,allow_pickle=False) as arc:
        z=dict(arc)
    actor,fore,resp,counts,beta=model
    s=provision(draw('audit',ix))
    np.testing.assert_array_equal(sensor(s),z['opening'])
    forecast=Opening(fore,z['opening'],beta)
    offset=0
    record=dict(index=ix,checked=[],probe=None,native_sha=row['tape_sha256'])
    with World(s,12*STEP,tape=s.exogenous(12*STEP),management=config(s,100.)) as w:
        for t in range(12):
            rate=estimate(forecast,w.history[:w.t]).double().numpy()
            np.testing.assert_array_equal(rate,z['rates'][t])
            rng=np.random.default_rng(key('audit',ix,('actor',seed,0,t)))
            if t==0:
                market,ids=integrate('audit',ix,counts,rate.sum(0))
                np.testing.assert_array_equal(market,z['market'])
                np.testing.assert_array_equal(ids,z['indices'])
                tr,_=policy(w,actor,resp,rate,rng,market)
            else:
                tr=sample(w,actor,resp,rate,rng)
            piece=slice(offset,offset+z['count'][t])
            offset=piece.stop
            require(tr.ids[-1]==w.pins.size,'STOP')
            np.testing.assert_array_equal(tr.ids,z['paths'][piece])
            np.testing.assert_array_equal(tr.logp,z['logp'][piece])
            np.testing.assert_array_equal(tr.x,z['x'][t])
            if t and record['probe'] is None:
                candidate=select(w,tr,t,record['checked'])
                if candidate is not None:
                    expected=z['history'][w.t:w.t+STEP]
                    record['probe']=probe(w,tr,t,actors,resp,rate,candidate,expected,out)
            w.advance(tr.x)
            np.testing.assert_array_equal(w.previous,tr.x)
        for data,name in ((w.history,'history'),(w.exposure,'exposure'),(w.out,'frames'),(w.hist,'hist')):
            np.testing.assert_array_equal(data,z[name])
        require(offset==len(z['paths']) and w.summary()['hash']==row['hash'],'parent changed')
    write(out/f'{ix}.json',record)
    print(ix,'ok' if record['probe'] else 'ineligible',flush=True)
    return record


def summarize(rows):
    require(tuple(r['index'] for r in rows)==SYSTEMS,'incomplete systems')
    good=[r['probe'] for r in rows if r['probe'] is not None]
    report=dict(missing=[r['index'] for r in rows if r['probe'] is None],eligible=len(good))
    if not good:
        return dict(**report,supported=False)
    tags=tuple(good[0]['estimates'])
    require('late' in tags and all(tuple(r['estimates'])==tags for r in good),'estimator keys')
    report.update(median_mass=np.median([r['pair_mass'] for r in good]),
                  failed_arms=sum(q['backlog']>10000 or q['drain_s']>900 for r in good for q in r['results']))
    for label,subset in [('all',good),('stable',[r for r in good if r['stable']]),
                         ('existing',[r for r in good if r['covered']]),('first',[r for r in good if not r['covered']])]:
        n=len(subset)
        if n<2:
            report[label]=dict(n=n)
            continue
        weight=np.array([r['requests'] for r in subset])
        require(weight.min()>0,'empty probe')
        rng=np.random.default_rng(19299811)
        idx=rng.integers(n,size=(10000,n))
        def stats(v):
            weighted=weight*v
            delta=(weighted.sum()-weighted)/(weight.sum()-weight)
            estimates=weighted[idx].sum(1)/weight[idx].sum(1)
            return dict(mean=weighted.sum()/weight.sum(),ci99=np.quantile(estimates,[.005,.995]),
                        deleted=[delta.min(),delta.max()],positive=int((v>0).sum()))
        def metric(tag,key):
            return np.array([r['estimates'][tag][key] for r in subset])
        target=metric('late','saving')
        effects={tag:stats(target-metric(tag,'saving')) for tag in tags if tag!='late'}
        effects['late']=stats(target)
        report[label]=dict(n=n,requests=weight.sum(),flips=sum(r['flip'] for r in subset),
            abs_mixed=stats(np.abs([r['mixed'] for r in subset])),
            nonadditive=int(sum(abs(r['mixed'])>1.e-6 for r in subset)),
            conditional={tag:{key:stats(metric(tag,key)) for key in ('saving','vs_equal','matched')}
                         for tag in tags},late_minus=effects)
    report['supported']=bool(set(tags)=={'init','before','late','linear'} and len(good)>=32
        and report['stable']['n']>=2
        and all(v['ci99'][0]>0 and v['deleted'][0]>0 for v in report['all']['late_minus'].values())
        and all(v['mean']>0 for v in report['stable']['late_minus'].values()))
    return report


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--complete',help='Append scheduled simple readout in a separate result')
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for f,h in PINS.items():
        require(digest(f)==h,'changed inputs')
    meta,models=load_models()
    out=start(args)
    now=json.loads((out/'run.json').read_bytes())
    require(now['dll']==meta['dll'] and all(now['hashes'].get(k)==v for k,v in meta['hashes'].items())
            and now['hashes']['cube192.py']==digest(Path(__file__)),'source')
    checks={name:digest(Path('research/REBUILD192')/name)
            for name in ('cube_choices.py','prefix_cross.py','CUBE.md')}
    write(out/'design.json',dict(pins={str(k):v for k,v in PINS.items()},checks=checks,
          labels=LABELS,components=COMPONENTS,cells=['native','alternative'],systems=SYSTEMS,seed=19299811))
    before=time.perf_counter()
    if not args.complete:
        init,_=frozen(SOURCE,0)
        actors=dict(init=init[0],before=models[1280][0],late=models[1536][0])
        refs=json.loads((PANEL/'summary.json').read_bytes())['paired']
        rows=[one(i,r,actors,models[1536],out) for i,r in zip(SYSTEMS,refs,strict=True)]
    else:
        from training.loginlinear192 import frozen as simple
        require(args.complete.isidentifier(),'source path')
        folder=OUT/args.complete
        old=json.loads((folder/'run.json').read_bytes())
        require(old['argv'][1:3]==['study192','cube'] and '--complete' not in old['argv']
                and old['hashes']['cube192.py']==now['hashes']['cube192.py']
                and digest(folder/'design.json')==digest(out/'design.json'),'wrong panel')
        layer,stamp=simple('h7_linear',1536)
        rows=[json.loads((folder/f'{i}.json').read_bytes()) for i in SYSTEMS]
        original=json.loads((folder/'summary.json').read_bytes())
        require(original['rows_sha']==[digest(folder/f'{i}.json') for i in SYSTEMS], 'changed rows')
        write(out/'source.json',dict(name=args.complete,summary=digest(folder/'summary.json'),linear=stamp))
        for row in rows:
            ix=row['index']
            r=row['probe']
            if r is not None:
                path=folder/f'{ix}.npz'
                require(digest(path)==r['probe_sha'],'changed physical arms')
                with np.load(path,allow_pickle=False) as z:
                    odds=readout(layer[0],z['z'],z['dynamic'][::2],z['cells'])
                r['estimates']['linear']=counterfactual(r['gain'],odds)
            write(out/f'{ix}.json',row)
    report=summarize(rows)
    write(out/'summary.json',dict(seconds=time.perf_counter()-before,
          rows_sha=[digest(out/f'{i}.json') for i in SYSTEMS],**report))
    print('done',report['eligible'],report['supported'])
