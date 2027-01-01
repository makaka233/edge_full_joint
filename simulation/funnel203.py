"""P23 diagnosis on a complete trace of P22 linked192. No training."""
import json
import hashlib
import time
import numpy as np
from simulation.control203 import verify
from simulation.search203 import search
from training.physical203 import ROOT, Engine, observation, summary, save


class Trace:
    def __init__(self):
        self.catalogue=[]
        self.index={}
        self.rows=[]

    def put(self,x):
        key=x.tobytes()
        if key not in self.index:
            self.index[key]=len(self.catalogue)
            self.catalogue.append(x.copy())
        return self.index[key]

    def __call__(self,x,incumbent,trials,kinds,values,win):
        options=[self.put(x)]+[self.put(y) for _,y in trials]
        assert len(set(options))==17
        pilot=[incumbent]+[s for s,_ in trials]
        top=[0]+(np.argsort(pilot[1:],kind='stable')[:3]+1).tolist()
        final=(np.array(pilot)[top]+values)*.5
        assert int(np.argmin(final))==win
        self.rows.append((options,pilot,['base',*kinds],top,values,top[win]))

    def arrays(self):
        names=('ids','pilot','kind','top','validation','winner')
        data={k:np.asarray(col) for k,col in zip(names,zip(*self.rows))}
        ids=data['ids']
        win=ids[np.arange(len(ids)),data['winner']]
        np.testing.assert_array_equal(win[:-1],ids[1:,0])
        checkpoint=np.r_[ids[0,0],win[7::8]]
        level=np.zeros(len(self.catalogue),np.int8)
        level[np.take_along_axis(ids,data['top'],axis=1)]=1
        level[win]=2
        level[checkpoint]=3
        epoch=np.full(len(level),len(ids))
        np.minimum.at(epoch,ids,np.arange(len(ids))[:,None])
        data.update(level=level,epoch=epoch,checkpoint=checkpoint,layout=np.stack(self.catalogue))
        return data


def forecasts(w):
    obs=observation(w)
    out=[]
    for nominal in (True,False):
        f=dict(obs,demand=obs['demand'][None].copy())
        for k in ('cpu','bw'):
            v=.8*w['nominal_'+k] if nominal else obs[k]
            f[k]=np.repeat(v[None,:],3,axis=0)
        out.append(f)
    return out


def pair(forecast,x,seed,band,duration):
    costs=[]
    for j,w in enumerate(forecast):
        h=Engine(w,seed*10009+band+j)
        try:
            q=summary(h.run(x,duration,True),duration,w)
            if not q['meta']['numeric_pass']:raise ArithmeticError('invalid probe')
            costs.append(q['delay_ms'])
        finally:h.close()
    return costs


def stage_selection(data,xid):
    # First-appearance time strata, deduplicated by whole matrix. Exclude
    # the submitted layout from competition but include it in all rescoring.
    selected={xid}
    for level in range(4):
        for j in range(8):
            ix=np.flatnonzero((data['level']==level)&(data['epoch']//24==j))
            ix=ix[ix!=xid]
            order=np.argsort(data['rescore'][ix].mean(1),kind='stable')
            selected.update(ix[order[:2]].tolist())
    return np.array(sorted(selected))


def diagnose(w,seed,folder,sha):
    from training.physical203 import simulate
    start=time.perf_counter()
    path=folder/f'trace_{seed}'
    def progress(q):
        save(path.with_suffix('.progress'),dict(seed=seed,wall_s=time.perf_counter()-start,**q))
    try:
        trace=Trace()
        winner,info=search(w,seed,progress,grouped=True,rounds=192,audit_prefix=True,trace=trace)
        data=trace.arrays()
        layout=data['layout']
        for x in layout:verify(w,x)
        xid=int(data['checkpoint'][info['selected']])
        np.testing.assert_array_equal(winner,layout[xid])
        assert len(data['ids'])==192 and info['probes']==4130
        # Inspect archive identifiers only after the planner returns.
        old=json.loads((ROOT/'p22'/f'{seed}_linked192.json').read_text())
        ref=old['open_probe_ms']
        assert old['dll']==hashlib.sha256((ROOT/'physical203bound.dll').read_bytes()).hexdigest()
        for k in ('initial_sha','selected','hashes','tags'):assert ref[k]==info[k]
        for k in ('steps','candidates'):np.testing.assert_allclose(info[k],ref[k],rtol=1.e-10,atol=1.e-9)
        assert [hashlib.sha256(layout[j].tobytes()).hexdigest() for j in data['checkpoint']]==info['hashes']
        np.savez_compressed(path.with_suffix('.generated.npz'),**data)
        fs=forecasts(w)
        scores=[]
        for j,x in enumerate(layout):
            scores.append(pair(fs,x,seed,3100000011,3.))
            if j%128==0:progress(dict(scored=j+1,total=len(layout)))
        data['rescore']=np.array(scores)
        ix=stage_selection(data,xid)
        score=np.array([pair(fs,layout[j],seed,3200000011,18.) for j in ix])
        data.update(contenders=ix,confirm=score)
        selection={}
        for arm,mask in [('early23',data['level'][ix]==0),
                         ('late23',(data['level'][ix]>0)&(ix!=xid))]:
            ids=np.flatnonzero(mask)
            j=ids[score[ids].mean(1).argmin()]
            selection[arm]=int(ix[j])
        ids=np.array([xid,*selection.values()])
        # Both decisions locked before reading either audit stream or formal result.
        hold=np.array([pair(fs,layout[j],seed,3300000011,30.) for j in ids])
        np.savez_compressed(path.with_suffix('.npz'),**{k:v for k,v in data.items()
            if k not in ('layout','epoch','level','checkpoint','ids','pilot','top','winner','kind','validation')},
            locked=ids,holdout=hold)
        log=dict(seed=seed,sha=sha,unique=len(layout),status=np.bincount(data['level'],minlength=4).tolist(),
            original=xid,selection=selection,replay=info['probes'],screen_calls=2*len(layout),
            confirm_calls=2*len(ix),holdout_calls=6,wall_s=time.perf_counter()-start)
        save(path.with_suffix('.json'),log)
        progress(dict(locked=True,unique=len(layout)))
        for arm in selection:
            simulate((seed,arm,4,folder,sha,'association',False))
    except BaseException as exc:
        save(path.with_suffix('.failure'),dict(error=repr(exc),seed=seed))
        raise


def replay(task):
    from training.physical203 import make
    seed,arm,hours,folder,sha,profile,certify=task
    if arm!='trace23' or hours!=4 or profile!='association' or certify:
        raise ValueError('diagnostic configuration')
    diagnose(make(seed,1,profile),seed,folder,sha)


def locked(w,seed,folder,arm):
    path=folder/f'trace_{seed}'
    rec=json.loads(path.with_suffix('.json').read_text())
    k=rec['selection'][arm]
    with np.load(path.with_suffix('.generated.npz')) as f:
        x=f['layout'][k].copy()
    verify(w,x)
    return x,dict(selected=k,probes=rec['replay']+rec['screen_calls']+rec['confirm_calls'])
