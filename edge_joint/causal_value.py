"""EXP125R2 causal history and explicit remaining-decision-period context.

No simulator or future labels are accessed. A context is a frozen snapshot of
the statistics available *before* its decision. Updating later statistics never
changes an old state's baseline. The mean convention matches EXP125R1's NumPy
mean over all past released rho in the same training/evaluation session.
"""
from copy import deepcopy
import math
import numpy as np


CONTEXT_KEY = 'value_context'


def discounted_periods(remaining, gamma=.99):
    if int(remaining) != remaining or remaining < 0:
        raise ValueError('Remaining decision periods must be a nonnegative integer')
    if not 0 < gamma <= 1:
        raise ValueError('Invalid discount')
    return float(remaining) if gamma == 1 else float((1-gamma**int(remaining))/(1-gamma))


def remaining_periods(state, world_length=168):
    if state is None:return 0
    raw=float(state['global_features'][20])*world_length
    remaining=round(raw)
    if abs(raw-remaining)>1e-4 or not 0<=remaining<=world_length:
        raise ValueError('State has invalid remaining decision periods')
    return int(remaining)


def context_values(state, *, gamma=.99, world_length=168):
    """Return (complete baseline, relative remaining-discount factor, H)."""
    if state is None:return 0.,0.,0
    if CONTEXT_KEY not in state:
        raise ValueError('Freeze causal history context before value prediction')
    c=state[CONTEXT_KEY]
    if c['gamma']!=gamma or c['world_length']!=world_length:
        raise ValueError('Causal value context configuration mismatch')
    h=remaining_periods(state,world_length)
    if c['remaining']!=h:
        raise ValueError('Remaining-period input and frozen context disagree')
    count=c['history_count'];mean=c['history_mean'];total=c['history_sum']
    if int(count)!=count or count<0 or not all(math.isfinite(float(v)) for v in (mean,total)):
        raise ValueError('Invalid causal history moments')
    if (count==0 and (mean!=0 or total!=0)) or (count and not math.isclose(mean,total/count,rel_tol=1e-12,abs_tol=1e-12)):
        raise ValueError('Inconsistent causal history moments')
    discount=discounted_periods(h,gamma)
    return float(mean)*discount,discount/discounted_periods(world_length,gamma),h


class CausalRewardHistory:
    schema='EXP125R2-causal-released-rho-v1'

    def __init__(self, gamma=.99, world_length=168):
        discounted_periods(world_length,gamma)
        self.gamma=float(gamma);self.world_length=int(world_length)
        self.values=[];self.identities=[];self.seen=set()

    @property
    def count(self):return len(self.values)

    def contextualize(self,state):
        if state is None:return None
        if CONTEXT_KEY in state:
            # Existing context is deliberately immutable across target revisions.
            context_values(state,gamma=self.gamma,world_length=self.world_length)
            return state
        h=remaining_periods(state,self.world_length)
        total=float(np.sum(self.values,dtype=np.float64)) if self.values else 0.
        mean=float(np.mean(self.values,dtype=np.float64)) if self.values else 0.
        out=dict(state)
        out[CONTEXT_KEY]=dict(schema=self.schema,history_count=self.count,history_sum=total,
            history_mean=mean,remaining=h,gamma=self.gamma,world_length=self.world_length,
            interpretation='Only rho released before this decision; no future completed-return label')
        return out

    def observe_reward(self,rho,world,period):
        rho=float(rho)
        if not math.isfinite(rho) or int(period)!=period or not 1<=period<=self.world_length:
            raise ValueError('Invalid observed macro reward or period')
        key=(world,int(period))
        if key in self.seen:raise ValueError('Reward already released into causal history')
        if self.identities:
            last_world,last_period=self.identities[-1]
            valid=(world==last_world and period==last_period+1) or (
                world!=last_world and last_period==self.world_length and period==1)
            if not valid:raise ValueError('Rewards must follow actual contiguous simulation segments')
        elif period!=1:
            raise ValueError('A new causal history session must start at decision period 1')
        self.identities.append(key);self.seen.add(key);self.values.append(rho)

    def state(self):
        return deepcopy(dict(schema=self.schema,gamma=self.gamma,world_length=self.world_length,
            values=self.values,identities=self.identities))

    def restore(self,state):
        if state['schema']!=self.schema or state['gamma']!=self.gamma or state['world_length']!=self.world_length:
            raise ValueError('Causal history checkpoint identity mismatch')
        fresh=type(self)(self.gamma,self.world_length)
        if len(state['values'])!=len(state['identities']):raise ValueError('History checkpoint count mismatch')
        for key,rho in zip(state['identities'],state['values']):fresh.observe_reward(rho,*key)
        self.values=fresh.values;self.identities=fresh.identities;self.seen=fresh.seen
