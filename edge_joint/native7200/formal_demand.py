"""Formal EXP086/112 demand generation; physical and training objective unchanged.

The LongDemandWorld and DynamicWorld transformations here match the original
source contracts at P9 commit 733dbbc77d8e392e33808456efd1ed0297ab64df.
Output includes actual UserPlan stable user identities. No lookahead is provided
to S/D/T beyond the original 20-component UserPlan.summary.
"""
from __future__ import annotations
from bisect import bisect_right
from pathlib import Path
from dataclasses import dataclass
import hashlib,json,math
import numpy as np
from .formal_userplan import UserPlan, REGIONS, make_plan

from .paths import CONFIG
LONG=json.loads((CONFIG/'exp086_long_demand.json').read_text())
PREF=np.asarray([[4,1,1,1,4,1,1,1,4,1],[1,4,1,1,1,4,1,1,1,4],
                 [1,1,4,1,1,1,4,1,1,1],[1,1,1,4,1,1,1,4,1,1]],dtype=float)
PREF/=PREF.sum(1,keepdims=True)
PHASE=np.asarray([0.,.8,1.5,2.3])
PARAMS=dict(global_clip=.55,region_clip=.65,service_clip=.8,
            regime_initial=[.25,.5,.25],regime_levels=[.7,1,1.35],
            hot_region_gain=1.65,hot_service_gain=2.4)
H=7200.;DAY=86400.

def stable_seed(*tokens):
    return int.from_bytes(hashlib.sha256('\0'.join(map(str,tokens)).encode()).digest()[:4],'big')

@dataclass(frozen=True)
class Arrival:
    time:float
    user:int
    access:int
    service:int

def _choice_cdf(probabilities):
    """Cache Generator.choice(p=...) cumulative weights for repeated scalar draws."""
    p=np.asarray(probabilities,dtype=np.float64)
    if (not np.isfinite(p).all() or np.any(p<0) or
            np.any(np.abs(p.sum(axis=-1)-1)>np.sqrt(np.finfo(np.float64).eps))):
        raise ValueError('Invalid mark probabilities')
    cdf=p.cumsum(axis=-1)
    cdf/=cdf[..., -1:]
    return cdf.tolist()


class FormalDemand:
    def __init__(self,plan:UserPlan,seed:int,*,period=1,rate_scale=1.):
        self.plan=plan;self.seed=int(seed);self.rate_scale=float(rate_scale)
        if not 0<self.rate_scale<=1:raise ValueError("Diagnostic rate_scale must be (0,1]")
        self.center_rng=np.random.default_rng(stable_seed(seed,'centers'))
        self.noise_rng=np.random.default_rng(stable_seed(seed,'residuals'))
        initial=np.random.default_rng(stable_seed(seed,'initial'))
        self.daily_amplitude=float(initial.uniform(*LONG['daily_amplitude']))
        self.macro_time=float(initial.uniform(0,DAY))
        self.prehistory_slots=int(initial.integers(LONG['prehistory_slots'][0],LONG['prehistory_slots'][1]+1))
        self.regime_id=int(self.center_rng.choice(3,p=PARAMS['regime_initial']))
        self.hot_region=int(self.center_rng.integers(4))
        self.hot_service=int(self.center_rng.integers(10))
        self.residuals={
          'global':self.noise_rng.normal(0,LONG['residual_stationary_sd']['global'],size=None),
          'region':self.noise_rng.normal(0,LONG['residual_stationary_sd']['region'],size=4),
          'service':self.noise_rng.normal(0,LONG['residual_stationary_sd']['service'],size=10)}
        self.remaining=self._duration()
        self.period=1;self._reveal()
        for _ in range(self.prehistory_slots):self._advance_macro()
        # UserPlan is attached after the original LongDemandWorld prehistory;
        # the user plan itself starts at period 1, independently of macro_index.
        self.period=1;self._reveal()
        if period>1:
            for _ in range(period-1):self.advance()

    def _duration(self):
        hours=self.center_rng.lognormal(np.log(LONG['residence_median_hours']),LONG['residence_log_sd'])
        return max(1,int(np.floor(hours*3600/LONG['macro_seconds']+.5)))

    def _reveal(self):
        rg=np.asarray(self.residuals['region'],float)
        self.log_global=float(np.log(PARAMS['regime_levels'][self.regime_id])+self.residuals['global'])
        self.scale=float(np.exp(np.clip(self.log_global,-PARAMS['global_clip'],PARAMS['global_clip'])))
        self.region_scale=np.exp(np.clip(rg,-PARAMS['region_clip'],PARAMS['region_clip']))
        mult=np.ones(4);mult[self.hot_region]=PARAMS['hot_region_gain']
        self.region_scale*=mult/(1+(PARAMS['hot_region_gain']-1)/4)
        hot=np.exp(np.clip(self.residuals['service'],-PARAMS['service_clip'],PARAMS['service_clip']))
        hot[self.hot_service]*=PARAMS['hot_service_gain']
        groups=np.ones((5,10))
        for g in range(5):groups[g,2*g:2*g+2]=4.
        gmark=PREF[REGIONS][:,None,:]*groups[None,:,:]*hot[None,None,:]
        self.group_mark=gmark/gmark.sum(2,keepdims=True)
        self.user_counts=self.plan.counts[self.period-1].copy()
        self.ids=self.plan.active[self.period-1]
        self.users_by_access=[self.ids[self.plan.access[self.ids]==n] for n in range(32)]
        self.mark=np.stack([
            np.bincount(self.plan.group[ids],minlength=5)@self.group_mark[n]/len(ids)
            if len(ids) else np.full(10,.1) for n,ids in enumerate(self.users_by_access)])
        self.daily_factor=1+self.daily_amplitude*np.sin(2*np.pi*self.macro_time/DAY)
        self.scale*=self.daily_factor
        self.user_rate=(self.plan.config['reference_rate_per_second']/self.plan.config['reference_users'])*self.rate_scale
        self.log_global=float(np.log(self.scale))

    def _advance_macro(self):
        self.macro_time+=H
        self.remaining-=1
        if self.remaining==0:
            component=str(self.center_rng.choice(LONG['change_components'],p=LONG['change_probabilities']))
            if component in ('region','joint'):
                self.hot_region=int(self.center_rng.choice([i for i in range(4) if i!=self.hot_region]))
            if component in ('service','joint'):
                self.hot_service=int(self.center_rng.choice([i for i in range(10) if i!=self.hot_service]))
            if component in ('load','joint'):
                self.regime_id=int(self.center_rng.choice([i for i in range(3) if i!=self.regime_id]))
            self.remaining=self._duration()
        for key,value in self.residuals.items():
            rho=LONG['residual_ar'][key];sd=LONG['residual_stationary_sd'][key]
            self.residuals[key]=rho*value+self.noise_rng.normal(0,sd*np.sqrt(1-rho*rho),size=np.shape(value) or None)

    def advance(self):
        if self.period>=self.plan.horizon:raise ValueError('Formal user plan exhausted')
        self.period+=1;self._advance_macro();self._reveal()

    def rates(self,t):
        # P9 source LongDemandWorld._reveal_long applies the 24h variation
        # once to the macro scale. In regime mode DynamicWorld.reveal sets
        # amplitude=0 and shift=0, so rates are constant within each GS.
        return self.user_counts*self.user_rate*self.scale*self.region_scale[REGIONS]

    def expected_counts(self,start,end):
        return self.rates(start)*(end-start)

    def node_demand(self,start,end):
        return self.expected_counts(start,end)[:,None]*self.mark/(end-start)

    def arrivals_batched_exact_law(self,start,end,rng):
        """Exact *distribution* of the registered constant-rate marked Poisson process.

        Conditional on this GS's observed demand state (the original `regime` model
        has zero within-GS amplitude), superposition/thinning implies:
          N ~ Poisson(sum(lambda_n)*duration);
          arrival times | N are iid Uniform(start,end) sorted;
          AP | N is categorical(lambda_n/sum(lambda_n));
          user | AP is uniform among its active users;
          service | AP,user is group_mark[AP, user_group].

        This is NOT the same PRNG path as the original sequential thinning loop.
        It is forbidden when the rate varies within the period. In paired arms
        the generated flow must be saved/reused, not independently regenerated.
        """
        if not (np.isfinite(start) and np.isfinite(end) and end>start):
            raise ValueError('Invalid external interval')
        if not (np.isclose(self.scale, self.scale) and np.isfinite(self.scale)):
            raise ValueError('Invalid demand scaling')
        # FormalDemand.rates() is algebraically independent of t in the
        # registered regime model. Assert the condition before using this law.
        initial=np.asarray(self.rates(start),dtype=np.float64)
        final=np.asarray(self.rates(end),dtype=np.float64)
        if not np.array_equal(initial,final) or np.any(initial<0) or not np.all(np.isfinite(initial)):
            raise ValueError('Batched Poisson requires constant finite AP rates')
        total=float(initial.sum())
        if total<=0:return []
        n=int(rng.poisson(total*(end-start)))
        if n==0:return []
        ts=np.sort(rng.uniform(start,end,size=n))
        access=rng.choice(32,size=n,p=initial/total).astype(np.int32)
        users=np.empty(n,dtype=np.int64)
        services=np.empty(n,dtype=np.int32)
        for a in range(32):
            indices=np.flatnonzero(access==a)
            if not len(indices):continue
            pool=np.asarray(self.users_by_access[a],dtype=np.int64)
            if not len(pool):raise RuntimeError('Positive access rate but no active user')
            selected=pool[rng.integers(len(pool),size=len(indices))]
            users[indices]=np.asarray(self.plan.uid,dtype=np.int64)[selected]
            group=self.plan.group[selected]
            for g in range(5):
                local=indices[group==g]
                if len(local):services[local]=rng.choice(10,size=len(local),p=self.group_mark[a,g])
        return [Arrival(float(t),int(u),int(a),int(s)) for t,u,a,s in
                zip(ts,users,access,services,strict=True)]

    def arrivals(self,start,end,rng):
        """Original source-thinning RNG path, with invariant GS quantities cached.

        In registered regime mode, rates(t) is constant during an entire GS;
        keep the order of all draws, including acceptance. Weighted choice
        uses right search, uniform user selection uses integers. This preserves the
        source's *realized marked request stream*, unlike poisson-batched.
        """
        rates=self.rates(start)
        upper=float(rates.sum())
        if not np.array_equal(rates,self.rates(end)):
            raise ValueError('Source-rate caching requires constant GS rates')
        if upper<=0:return []
        access_cdf=_choice_cdf(rates/upper)
        users_by_access=self.users_by_access
        group=self.plan.group
        uid=self.plan.uid
        service_cdf=_choice_cdf(self.group_mark)
        t=start;result=[]
        while True:
            t+=rng.exponential(1/upper)
            if t>=end:break
            # Preserve the source sampler's acceptance RNG call exactly.
            if rng.random()*upper>=upper:continue
            n=bisect_right(access_cdf,rng.random())
            pool=users_by_access[n]
            u=int(pool[rng.integers(len(pool))])
            j=bisect_right(service_cdf[n][group[u]],rng.random())
            result.append(Arrival(float(t),uid[u],n,j))
        return result

    def audit(self):
        return dict(**self.plan.audit(self.period),nominal_rate=float(self.user_counts.sum()*self.user_rate),
            actual_expected_requests=float(self.expected_counts((self.period-1)*H,self.period*H).sum()),
            macro_time=float(self.macro_time),hot_region=self.hot_region,hot_service=self.hot_service)
