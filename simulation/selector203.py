"""Non-learning selectors on the fixed P18/P20 proposal stream."""
import hashlib
import numpy as np
from simulation.control203 import verify
from simulation.joint203 import RoutedLoad
from simulation.simple203 import simple

DIRECT={'direct_port': (1.,1.,1.,0.,0.,0.), 'direct_load':(4.,1.,1.,0.,0.,0.)}
ARMS=(*DIRECT,'own_cost','joint_cost','confirm7')


def ranking(model,pool):
    """Compute all paths once. Only the order of aggregation changes."""
    flow=RoutedLoad(model)
    independent=np.zeros(len(pool))
    joint=np.zeros(len(pool))
    for start in range(0,len(pool),16):
        ix=slice(start,start+16)
        batch=np.stack(pool[ix])
        total=0.
        for b,part in enumerate(flow.parts):
            u=flow.contribution(b,batch[:,part[0],:])
            independent[ix]+=flow.rank(u)
            total=total+u
        joint[ix]=flow.rank(total)
    if not (np.isfinite(joint).all() and np.isfinite(independent).all()):
        raise ArithmeticError('invalid score')
    if np.any(joint+1.e-8<independent):
        raise ArithmeticError('negative cross-business excess')
    return independent,joint


def select(w,seed,arm):
    from training.physical203 import observation,Engine,summary
    if arm not in ARMS:raise ValueError(arm)
    if arm in DIRECT:
        return simple(w,seed,True,None,direct=DIRECT[arm])
    pool,identity=simple(w,seed,True,None,proposal_only=True)
    obs=observation(w)
    expected=dict(obs,cpu=.8*w['nominal_cpu'],bw=.8*w['nominal_bw'])
    a,b=ranking(expected,pool)
    c,d=ranking(obs,pool)
    score=(a+c)/2 if arm=='own_cost' else (b+d)/2
    top=np.argsort(score,kind='stable')[:7]
    info=dict(selected=int(top[0]),probes=0,seconds=0,choices=top.tolist(),
              proposal_sha=hashlib.sha256(np.stack(pool).tobytes()).hexdigest(),
              score=score.tolist())
    if arm=='confirm7':
        costs=[]
        for j in top:
            vals=[]
            for v in (obs,expected):
                model=dict(obs,demand=obs['demand'][None].copy())
                for k in ('cpu','bw'):model[k]=np.repeat(v[k][None],3,axis=0)
                h=Engine(model,seed*10009+1900000011)
                try:
                    q=summary(h.run(pool[j],12.,True),12.,model)
                    if not q['meta']['numeric_pass']:raise ArithmeticError('P21 probe')
                    vals.append(q['delay_ms'])
                finally:h.close()
            costs.append(float(np.mean(vals)))
        info.update(selected=int(top[int(np.argmin(costs))]),confirmation=costs,probes=14,seconds=168)
    x=pool[info['selected']]
    verify(w,x)
    return x,info
