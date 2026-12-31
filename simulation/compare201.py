"""Nested system-level comparison after natural drainage. No simulation."""
import json
import numpy as np
from simulation.audit201 import ROOT, audit, require, _native
from simulation.catalog201 import make
from training.physical199 import STATS

LABELS=('eight','diversity')
ARMS=('packed','shared')
SEEDS=tuple(range(2014101,2014109))
# One row for each shared physical system, not one pseudo-observation per request.
def _case(seed,label):
    result=[]
    for arm in ARMS:
        with np.load(ROOT/label/f'{seed}_{arm}.npz',allow_pickle=False) as f:
            result.append(f['stats'][-1].copy())
            seen=f['seen'][-1].sum(1)
    a,b=result
    n=a[:,0]
    require(np.array_equal(n,b[:,0]) and (n>0).all(),'need paired positive request counts')
    total=n.sum()
    savings={k:(a[:,i]-b[:,i])*1e3/n for i,k in enumerate(STATS)
             if k in ('time','cpu','wire','solo_cpu','solo_wire','middle','ingress','result','wait')}
    return n/total,savings,int(total),seen


def _check_worlds(s):
    a,b=[make(s,1,label) for label in LABELS]
    for k in ('ram','ssd','routes','prop','bw','cpu','sources','xy'):
        require(np.array_equal(a[k],b[k]),'supply changed '+k)
    for k in ('names','r','s','work','inputs','p','offset','data','bias'):
        require(np.array_equal(a[k],b[k][:len(a[k])]),'shared business changed '+k)
    require(np.allclose(a['demand'].sum(2),b['demand'].sum(2),atol=1.e-12,rtol=0),'intensity change')
    need={}
    for label,w in zip(LABELS,(a,b)):
        volume=w['demand'][:16].sum((0,1))*900.
        stages=np.repeat(volume,np.diff(w['offset']))
        demand=w['demand'][:16].sum(axis=1)
        per_type=demand*np.add.reduceat(w['ref_work'],w['offset'][:-1])
        fractions=per_type/per_type.sum(axis=1,keepdims=True)
        route=np.repeat(False,len(stages))
        route[w['offset'][1:]-1]=True
        need[label]=dict(active=''.join(w['names']),stages=len(stages),possible_bits=len(stages)*len(w['ram']),
            ref_core_s=stages@w['ref_work'],logical_middle_mib=stages[~route]@w['data'][~route],
            initial_directory_ram_gib=w['r'].sum(),initial_directory_ssd_gib=w['s'].sum(),
            expected_requests=volume.sum(),
            mean_reference_concentration=np.square(fractions).sum(1).mean(),
            mean_largest_business_reference_cores=per_type.max(1).mean())
    return need


def compare():
    reports={}
    for label in LABELS:
        r=audit(label,list(SEEDS),list(ARMS))
        require(r['evidence_valid'],str(r['issues']))
        reports[label]=r
        (ROOT/f'{label}_audit.json').write_text(json.dumps(r,indent=1,allow_nan=False,default=_native),encoding='utf8')
    va,vb=(reports[label]['versions'][0] for label in LABELS)
    require(all(va[k]==vb[k] for k in ('sha','dll','seconds','cold')) and
            (va['profile'],vb['profile'])==LABELS and va['seconds']==14400,
            'mismatched versions')
    summaries={}
    aggregate={}
    sizes=[]
    for s in SEEDS:
        info=_check_worlds(s)
        p,g,n,old=_case(s,'eight')
        q,h,m,new=_case(s,'diversity')
        require(n==m and np.array_equal(old,new),'changed offered source totals')
        effects={}
        for name in g:
            # Difference in gains, with pre-extension weights as the base.
            # This is an accounting identity, not a causal decomposition.
            before=p@g[name]
            after=q@h[name]
            parts=dict(shared_classes=q[:8]@(h[name][:8]-g[name]),
                       changed_shares=(q[:8]-p)@g[name],added_classes=q[8:]@h[name][8:])
            require(np.isclose(sum(parts.values()),after-before,rtol=1.e-10,atol=1.e-8),'decomposition')
            effects[name]=dict(eight=before,expanded=after,change=after-before,**parts)
        sizes.append(n)
        summaries[str(s)]=dict(supply=info,requests=n,added_fraction=q[8:].sum(),effect_ms=effects)
    w=np.array(sizes)
    draws=np.random.default_rng(201201).multinomial(len(sizes),np.full(len(sizes),1./len(sizes)),20000)
    for key in effects:
        names=tuple(effects[key])
        y=np.array([[row['effect_ms'][key][k] for k in names] for row in summaries.values()])
        v=w@y/w.sum()
        u=draws@(w[:,None]*y)/(draws@w)[:,None]
        aggregate[key]=dict(zip(names,v))
        aggregate[key]['ci95_change']=np.quantile(u[:,names.index('change')],[.025,.975])
    gain=aggregate['time']
    for index,k in enumerate(LABELS):
        r=reports[k]
        a,b=[r['groups'][name] for name in ARMS]
        require(np.isclose(gain[('eight','expanded')[index]],a['delay_ms']-b['delay_ms']),'pool')
        print(k,a['requests'],'delay and wire',[(round(x['delay_ms'],3),round(x['wire_share'],4)) for x in (a,b)])
        p=r['pairs'][0]
        print('stable',a['unstable_seeds'],b['unstable_seeds'],'wins',p['faster'],'fraction',
              p['pooled']['delay_saved_fraction'],p['ci95']['delay_saved_fraction'])
        print('clear',a['max_boundary'],b['max_boundary'],a['longest_s'],b['longest_s'])
    d=dict(systems=summaries,common_requests=int(w.sum()),aggregate_effect_ms=aggregate,
           load={label:{key:float(np.average([v['supply'][label][key] for v in summaries.values()],
                                              weights=w))
                      for key in ('mean_reference_concentration','mean_largest_business_reference_cores')}
                 for label in LABELS},
           added_fraction=np.average([v['added_fraction'] for v in summaries.values()],weights=w),
           systems_with_larger_advantage=sum(int(x['effect_ms']['time']['change']>0) for x in summaries.values()),
           notes=['Each case keeps the same supply, per-origin arrivals and baseline product definitions.',
                  'Positive change means increased advantage of staged deployment, in milliseconds.',
                  'q_shared times change in per-business gain + weight change times old gain + new-business gain.',
                  'Descriptive accounting only. Different service mixes change aggregate work.'])
    (ROOT/'comparison.json').write_text(json.dumps(d,indent=1,allow_nan=False,default=_native),encoding='utf8')
    print(d['systems_with_larger_advantage'],gain)


if __name__=='__main__':
    compare()
