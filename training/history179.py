"""Post-registration checks: recent demand only, and count-matched STOP contexts."""
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
import torch
from agents.reach178 import Reach
from training.assess179 import policy
from training.flow179 import ROOT, World
from training.interventions179 import (SCENES, WARM, _record, _seed, _quantity, _run_arms,
                                       _path_kl)
from training.run179 import digest, read, write, prev_phys


def alternative(s, x, prefix, seed):
    """One legal relocation. Keep each multiplicity, prefix length and free-stage count."""
    reach=Reach(s['stages'],s['nodes'])
    count=lambda t:int(reach.allowed(t).any(1).sum())
    m=count(x)
    rng=np.random.default_rng(seed)
    if not m or not x.any(1).all():
        raise ValueError('not a free stop')
    # Same-stage relocation cannot remove coverage at the end of the new prefix.
    left=s['nodes'][:,1:3]-x.T@s['stages'][:,6:8]
    sites=[]
    for slot,a in enumerate(prefix):
        i=int(a)//32
        ok=(left>=s['stages'][i,6:8]).all(1)&(x[i]==0)
        sites.extend((slot,32*i+int(j)) for j in np.flatnonzero(ok))
    for t in rng.permutation(len(sites)):
        slot,new=sites[t]
        y=x.copy()
        y.flat[prefix[slot]]=0
        y.flat[new]=1
        if count(y)==m:
            np.testing.assert_array_equal(x.sum(1),y.sum(1))
            order=prefix.copy()
            order[slot]=new
            return m,order,y
    return m,None,None


def execute(args,dll,folder,sha):
    model=policy(args.source,96)
    origin=ROOT/'interventions_P1'

    @torch.no_grad()
    def case(seed):
        result=folder/f'case_{seed}.json'
        if result.is_file():
            return read(result)
        ref=read(origin/result.name)
        f=origin/ref['archive']
        if ref['sha256']!=digest(f):
            raise ValueError('changed source intervention')
        archive={}
        with np.load(f) as a, World(dll,seed,WARM+2) as live:
            for i in range(WARM):
                y=live.step(a[f'warm{i}_x'])
                if int(live.fingerprint()[0])!=ref['warm'][i]['input_hash']:
                    raise RuntimeError('warm fingerprint')
            s,prev=live.observe(),prev_phys(y)
            if live.metrics()!=ref['initial']:
                raise RuntimeError('different state')
            for k,v in s.items():
                np.testing.assert_array_equal(v,a['s_'+k])
            for k,v in prev.items():
                np.testing.assert_array_equal(v,a['prev_'+k])
            anchor=model.draw(s,_seed(seed,1),prev)
            np.testing.assert_array_equal(anchor['x'],a['base_x'])
            # History index 0 is the most recent completed 900 s.
            recent=dict(s,history=s['history'].copy(),valid=s['valid'].copy())
            recent['history'][1:]=0
            recent['valid'][1:]=0
            new=model.draw(recent,_seed(seed,1),prev)
            _record(archive,'recent',new)
            kl=_path_kl(model.replay(s,prev,anchor),model.replay(recent,prev,anchor),model)
            mats={'recent':new['x']}
            info=ref['info']['A']
            n=info['k']
            tag='base' if not info['attempt'] else 'retry'+str(info['attempt'])
            prefix=a[tag+'_actions'][:n]
            m,replacement,y=alternative(s,a['A_stop_x'],prefix,_seed(seed,41))
            other=None
            if y is not None:
                # Use identical latent, continuation and follow-up innovations.
                other=_quantity(model,s,prev,seed,dict(x=y,actions=np.r_[replacement,704],z=a[tag+'_z']),n,
                                mats,archive)
                np.testing.assert_array_equal(mats['A_stop'],y)
                archive['alternative_prefix']=replacement
                # Only stop vs the full continuation are needed.
                mats.pop('A_add')
            rows,periods=_run_arms(live,model,seed,mats,archive,1)
            base=ref['rows']['base']
            for row in rows.values():
                if row['fingerprints']!=base['fingerprints'] or row['new']!=base['new']:
                    raise RuntimeError('external inputs changed')
            delta=ref['effects']['A_continue_minus_stop_ms']
            contrast=None
            if other is not None:
                second=rows['A_continue']['charge_ms']-rows['A_stop']['charge_ms']
                contrast=dict(original_p=info['p_stop'],new_p=other['p_stop'],
                    original_delta_ms=delta,new_delta_ms=second,reversal=bool(delta*second<0),
                    aligned=bool((second-delta)*(other['p_stop']-info['p_stop'])>0))
            record=dict(seed=seed,commit=sha,periods=WARM+periods,eligible_stages=m,
                changed=int((anchor['x']!=new['x']).sum()),path_kl=kl,rows=rows,
                gain_ms=rows['recent']['charge_ms']-base['charge_ms'],stop=contrast)
        path=folder/f'case_{seed}.npz'
        tmp=path.with_suffix('.new')
        with tmp.open('wb') as out:
            np.savez_compressed(out,**archive)
        os.replace(tmp,path)
        write(result,record)
        print(seed,record['gain_ms'],record['stop'],flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(case,SCENES))
    effects=np.array([r['gain_ms'] for r in results])
    pairs=[r['stop']for r in results if r['stop']is not None]
    write(folder/'summary.json',dict(periods=sum(r['periods']for r in results),
        recent_minus_full_ms=float(effects.mean()),median_ms=float(np.median(effects)),
        full_better=int((effects>0).sum()),recent_better=int((effects<0).sum()),
        changed_mean=float(np.mean([r['changed'] for r in results])),
        recent_severe=sum(r['rows']['recent']['severe']for r in results),
        matched=len(pairs),reversed=sum(r['reversal']for r in pairs),
        aligned=sum(r['aligned']for r in pairs),results=results))
