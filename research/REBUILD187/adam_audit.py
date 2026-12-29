"""Offline audit of archived Adam moments and physical costs. Never steps an optimizer."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]/'runs/results/REBUILD187'


def read_snapshot(folder,k):
    a=torch.load(folder/f'step_{k:04d}.pt',map_location='cpu',weights_only=True)
    assert a['step']==k
    model=a['net']
    par=[['linear']]
    if a['variant']=='graph':
        par.extend([['site'],[s for s in model if s not in ('linear','site')]])
    o=a['optimizer']
    assert len(o['param_groups'])==len(par)
    def cat(xs):
        return np.concatenate([x.numpy().ravel() for x in xs]).astype('float64')
    data=[]
    for names,group in zip(par,o['param_groups']):
        assert tuple(group['betas'])==(.9,.99) and group['weight_decay']==0
        p=cat([model[s] for s in names])
        indexes=group['params']
        assert len(names)==len(indexes)
        if k:
            assert all(o['state'][i]['step'].item()==k for i in indexes)
            m,v=[cat([o['state'][i][z] for i in indexes]) for z in ('exp_avg','exp_avg_sq')]
        else:
            m,v=np.zeros_like(p),np.zeros_like(p)
        assert p.shape==m.shape==v.shape
        data.append((p,m,v,group['eps']))
    return data


def cos(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den else 0.


def assess(row,before,after):
    k=row['step']
    scale=row['update_scale']
    raw,updated,hist,clipped,delta=[],[],[],[],[]
    for (p,m,v,e),(p1,m1,v1,e1),norm,lr in zip(before,after,row['raw_norm'],row['learning_rates']):
        # Recover the effective input to Adam from its first moment. Undo the
        # known per-group norm cap for raw *direction* checks. No training.
        g=(m1-.9*m)/.1
        assert abs(np.linalg.norm(g)-norm*min(1.,2./(norm+1.e-6)))<3.e-5
        assert np.linalg.norm(v1-(.99*v+.01*g*g))<1.e-6
        actual=p1-p
        def step(mm,vv):
            return -lr*scale*mm/(1-.9**k)/(np.sqrt(vv/(1-.99**k))+e)
        raw.append(g*max(1.,(norm+1.e-6)/2.))
        clipped.append(g)
        updated.append(step(m1,v1))
        hist.append(step(.9*m,.99*v))
        delta.append(actual)
    raw,updated,hist,clipped,delta=map(np.concatenate,(raw,updated,hist,clipped,delta))
    n=np.linalg.norm
    # Allow float32 rounding, cancellation in parameter differences and line search.
    assert n(updated-delta)<3.e-5*(1+n(delta)),(k,n(updated-delta),n(delta))
    assert abs(row['reward']+row['total_delay_s']/row['arrivals'])<1.e-8
    assert abs(row['reward']+np.mean(row['individual']))<1.e-8
    return dict(k=k,mean=-row['reward'],delay=row['total_delay_s'],n=row['arrivals'],
                max_path=max(row['individual']),min_path=min(row['individual']),
                severe=row['pending_10k'],peak=row['pending_peak'],adv=row['adv_rms'],scale=scale,
                grad=float(n(raw)),clipped=float(n(clipped)),norms=row['raw_norm'],
                change=float(n(delta)),kl=row['final_kl'],max_kl=row['max_kl'],
                cost_descent_cos=cos(-raw,delta),clip_descent_cos=cos(-clipped,delta),
                relative_no_new_error=float(n(updated-hist)/max(n(updated),1.e-20)),
                history_cos=cos(hist,delta))


def summarize(rows,mask):
    part=[v for v in rows if mask(v)]
    if not part:return None
    def f(q):return [float(v[q]) for v in part]
    def frac(q,power=1):return sum(x**power for x in f(q))/sum(v[q]**power for v in rows)
    return dict(batches=len(part),mean=sum(f('delay'))/sum(f('n')),delay_share=frac('delay'),
                raw_energy_share=frac('grad',2),clipped_energy_share=frac('clipped',2),
                adv_energy_share=frac('adv',2),kl_share=frac('kl'),step_energy_share=frac('change',2),
                cap_rate=np.mean(np.array([v['norms'] for v in part])>2.,axis=0).tolist(),
                halved=sum(x<1 for x in f('scale')),non_descent=sum(x<=0 for x in f('cost_descent_cos')),
                medians={q:float(np.median(f(q))) for q in ['adv','grad','clipped','change','kl',
                        'cost_descent_cos','clip_descent_cos','relative_no_new_error','history_cos']})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,required=True)
    p.add_argument('--sources',nargs='+',choices=['G1','G2','T1','T2'],default=['G1','T1','G2','T2'])
    a=p.parse_args()
    torch.set_num_threads(1)
    results={}
    for name in a.sources:
        folder=ROOT/name
        lines=(folder/'updates.jsonl').read_text(encoding='utf8').splitlines()[:a.limit]
        assert len(lines)==a.limit
        state=read_snapshot(folder,0)
        rows=[]
        for k,line in enumerate(lines,1):
            d=json.loads(line)
            assert d['step']==k
            new=read_snapshot(folder,k)
            rows.append(assess(d,state,new))
            state=new
        worst=max(rows,key=lambda t:t['mean'])
        top={v['k'] for v in sorted(rows,key=lambda t:-t['mean'])[:math.ceil(.05*a.limit)]}
        masks={'all':lambda v:True,'severe':lambda v:v['severe']>0,'others':lambda v:v['severe']==0,
               'worst5pct':lambda v:v['k'] in top,'last32':lambda v:v['k']>a.limit-32}
        print(name,'worst',*[round(worst[k],5) for k in ['k','mean','min_path','max_path','grad','clipped','kl','cost_descent_cos']])
        out={q:summarize(rows,mask) for q,mask in masks.items()}
        for tag in ('all','severe','worst5pct','last32'):
            s=out[tag]
            if s:print(tag,s['batches'],s['non_descent'],*[round(s[k],4) for k in ('delay_share','raw_energy_share','clipped_energy_share','kl_share')],round(s['medians']['relative_no_new_error'],4))
        results[name]=dict(records=rows,summary=out)
    path=ROOT/('adam_audit_%04d_'%a.limit+'_'.join(a.sources)+'.json')
    with path.open('x',encoding='utf8') as f:
        json.dump(results,f,allow_nan=False,indent=1)


if __name__=='__main__':
    main()
