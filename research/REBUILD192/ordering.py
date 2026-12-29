"""Cost ordering sanity check using completed matched development streams only.

Python -B -m research.REBUILD192.ordering --out ordering_a
The randomized selector is a one-variable mathematical counterexample only.
It cannot be used as a deployment policy, data source for learning or model.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'runs/results/REBUILD192'
SOURCES={'h3':'h3_duration','h5':'h5_exposure','linear':'h3_linear'}
SCENES=(('h3',384,'h5',384,False),('h3',512,'linear',512,True),('h3',1000,'h3',1536,True))


def bounded(x):
    return x/(1+x)


def compare(x,y,n):
    """p=sigmoid(theta) picks x. Positive gradients mean x is costlier."""
    x,y,n=(np.asarray(z,float) for z in (x,y,n))
    if x.shape!=y.shape or x.shape!=n.shape or x.ndim!=1 or len(x)<2 or min(x.min(),y.min(),n.min())<=0:
        raise ValueError('positive paired costs with common external counts required')
    i,j=np.triu_indices(len(n),1)
    raw=np.array([a.sum()/n.sum() for a in (x,y)])
    mean=raw.mean()
    # p^2 f(xx)+p(1-p)(f(xy)+f(yx))+(1-p)^2 f(yy).
    # At p=1/2 derivatives of both mixed terms are zero.
    two=np.array([bounded((a[i]+a[j])/(n[i]+n[j])).mean() for a in (x,y)])
    one=np.array([bounded(a/n).mean() for a in (x,y)])
    # Two independent fair arms differ with probability 1/2. Score difference
    # times area difference divided by two is identical in both orders.
    gap=(x-y)/2
    return dict(systems=len(n),n=int(n.sum()),lower_x=int((x<y).sum()),
                means_s=raw.tolist(),bounded_aggregate=bounded(raw).tolist(),
                bounded_one=one.tolist(),bounded_two=two.tolist(),
                derivative_at_zero=dict(raw=(raw[0]-raw[1])/4,
                    bounded_aggregate=(raw[0]-raw[1])/(4*(1+mean)**2),
                    norm_per_system=.5*np.mean(gap/(np.abs(gap)+1.e-12)),
                    bounded_one=(one[0]-one[1])/4,bounded_two=(two[0]-two[1])/4))


def check(config):
    x,u,y,v,long=config
    rows=[]
    for first,size in ([(36,8)] if long else [(0,12),(24,12)]):
        for index in range(first,first+size):
            items=[]
            for tag,k in ((x,u),(y,v)):
                folder=ROOT/f'{tag}_dev_{first}_{k}'
                group=f'{SOURCES[tag]}-{k}-base'
                record=(folder/f'{index}.json').read_bytes()
                r=json.loads(record)[group][0]
                path=folder/f'{index}_{group}_0.npz'
                data=path.read_bytes()
                with np.load(path,allow_pickle=False) as z:
                    h,frames,areas=z['history'],z['frames'],z['exposure']
                if (r['steps']!=(336 if long else 12) or r['index']!=index or
                        r['split']!='dev' or frames[-1,23]!=0 or
                        h.sum()!=r['requests'] or frames[:,1].sum()!=h.sum()):
                    raise ArithmeticError('not a completed paired episode')
                np.testing.assert_allclose(areas.sum(),r['total'],rtol=2e-8)
                items.append(dict(path=str(path.relative_to(ROOT)),npz=sha256(data).hexdigest(),
                            record=sha256(record).hexdigest(),area=r['total'],sev=r['backlog']>10000,
                            stream=r['hash'],history=sha256(h.tobytes()).hexdigest(),n=r['requests']))
            for key in ('n','history','stream'):
                if items[0][key]!=items[1][key]:
                    raise ArithmeticError('different arrivals')
            rows.append(items)
    stats=compare(*[[q[i]['area'] for q in rows] for i in (0,1)],[q[0]['n'] for q in rows])
    return dict(config=config,results=stats,over=[sum(t[i]['sev'] for t in rows) for i in (0,1)],rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--out',required=True)
    name=cli.parse_args().out
    if not name.isidentifier():raise ValueError('output name')
    results=[check(c) for c in SCENES]
    path=ROOT/name
    path.mkdir()
    with (path/'report.json').open('x') as f:
        json.dump(dict(code=sha256(Path(__file__).read_bytes()).hexdigest(),panels=results),f,
                  allow_nan=False,indent=2)
    for r in results:
        print(r['config'],r['results']['derivative_at_zero'])
