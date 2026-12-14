"""Continuous evolving demand and the archived P9 generation law.

Legacy FormalDemand only: LongDemandWorld and DynamicWorld match the original
source contracts at P9 commit 733dbbc77d8e392e33808456efd1ed0297ab64df.
Output includes actual UserPlan stable user identities. No lookahead is provided
to S/D/T beyond the original 20-component UserPlan.summary.
"""
from __future__ import annotations
from bisect import bisect_right
from dataclasses import dataclass
import hashlib,math
import numpy as np
from copy import deepcopy
from pathlib import Path
import json

from .native.inputs import ENVIRONMENT, LONG, LIFECYCLE

PREF = np.asarray(ENVIRONMENT['regional_service_preference_weights'], dtype=float)
PREF /= PREF.sum(1, keepdims=True)
PHASE = np.asarray(ENVIRONMENT['phase_radians'])
PARAMS = ENVIRONMENT['regime_and_clipping']
H = float(LONG['macro_seconds'])
DAY = float(ENVIRONMENT['day_seconds'])

REGIONS=np.repeat(np.arange(4,dtype=int),8)

class UserPlan:
    def __init__(self,records,config,seed,mode,regions):
        self.records=records;self.config=deepcopy(config);self.seed=int(seed);self.mode=mode
        self.regions=np.asarray(regions,int);self.horizon=config['plan_periods']
        self.uid=[int(r['uid']) for r in records]
        assert all(isinstance(r['uid'],int) and 0<=r['uid']<2**63 for r in records)
        self.identity=hashlib.sha256(json.dumps(dict(records=records,config=config,seed=seed,mode=mode,
            regions=list(map(int,regions))),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert len(set(self.uid))==len(self.uid)
        self.access=np.asarray([r['access'] for r in records],int)
        self.group=np.asarray([r['group'] for r in records],int)
        self.active=[[] for _ in range(self.horizon)];self.counts=[]
        for i,r in enumerate(records):
            assert r['region']==self.regions[r['access']] and 0<=r['group']<5
            last=0
            for s,e in r['intervals']:
                assert isinstance(s,int) and isinstance(e,int) and s>=last and e>s
                last=e
                for t in range(max(1,s),min(e,self.horizon+1)):self.active[t-1].append(i)
        for t in range(1,self.horizon+1):
            ids=np.array(self.active[t-1],int);self.active[t-1]=ids
            self.counts.append(np.bincount(self.access[ids],minlength=32))
            assert config['minimum']<=len(ids)<=config['maximum']
        self.counts=np.array(self.counts)
        assert len(self.active[0])==config['initial']
        self.joins=[];self.leaves=[]
        prev=set()
        for ids in self.active:
            now=set(ids.tolist());self.joins.append(len(now-prev));self.leaves.append(len(prev-now))
            assert len(now)==len(prev)+self.joins[-1]-self.leaves[-1];prev=now

    @classmethod
    def generate(cls,config,seed,mode,regions):
        rng=np.random.default_rng(seed);cfg=config;records=[];active={};inactive={}
        weights=rng.lognormal(0,cfg['population_sigma'],32)
        mix=rng.dirichlet(np.full(5,cfg['group_alpha']),size=32)
        target=cfg['initial'];remaining=0;hot=0
        for t in range(1,cfg['plan_periods']+1):
            for u in list(active):
                if active[u]==t:inactive[u]=t;del active[u]
            if remaining==0:
                target=int(rng.integers(cfg['minimum'],cfg['maximum']+1));hot=int(rng.integers(4))
                remaining=int(rng.integers(cfg['target_dwell_min'],cfg['target_dwell_max']+1))
            remaining-=1
            if mode=='stable':desired=cfg['initial']
            elif mode in ('grow','decline'):
                endpoint=cfg['maximum'] if mode=='grow' else cfg['minimum']
                desired=round(cfg['initial']+(endpoint-cfg['initial'])*min(1,(t-1)/(cfg['trend_reach_period']-1)))
            else:
                previous=len(last_active) if t>1 else cfg['initial']
                desired=int(np.clip(target,previous-cfg['target_max_step'],previous+cfg['target_max_step']))
            if t==1:desired=cfg['initial']
            n=max(0,desired-len(active));eligible=[u for u,e in inactive.items() if t-e>=cfg['inactive_gap_min']]
            reuse=min(len(eligible),int(n*cfg['return_fraction']))
            ids=rng.choice(eligible,size=reuse,replace=False).tolist() if reuse else []
            entry=weights*np.where(np.asarray(regions)==hot,cfg['entry_region_gain'],1.)
            for _ in range(n-reuse):
                access=int(rng.choice(32,p=entry/entry.sum()));u=len(records)
                assert 0<=int(seed)<2**32 and u<2**31
                records.append(dict(uid=(int(seed)<<31)+u,region=int(regions[access]),access=access,
                    group=int(rng.choice(5,p=mix[access])),intervals=[]));ids.append(u)
            for u in ids:
                end=t+int(rng.integers(cfg['duration_min'],cfg['duration_max']+1))
                records[u]['intervals'].append([t,end]);active[u]=end;inactive.pop(u,None)
            assert cfg['minimum']<=len(active)<=cfg['maximum'];last_active=list(active)
        return cls(records,cfg,seed,mode,regions)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(records=self.records,config=self.config,seed=self.seed,mode=self.mode,
            regions=self.regions.tolist()),separators=(',',':')),encoding='utf8');temp.replace(path)

    @classmethod
    def load(cls,path):return cls(**json.loads(Path(path).read_text(encoding='utf8')))

    def summary(self,period):
        out=[]
        for d in self.config['forecast_offsets']:
            assert 1<=period+d<=self.horizon
            counts=self.counts[period+d-1]
            regional=np.bincount(self.regions,weights=counts,minlength=4)
            out.extend([counts.sum(),*regional])
        return np.asarray(out,dtype=np.float32)/self.config['summary_scale']

    def audit(self,period):
        ids=self.active[period-1]
        return dict(period=period,active_users=len(ids),joins=self.joins[period-1],
                    leaves=self.leaves[period-1],access_users=self.counts[period-1].tolist(),
                    summary=self.summary(period).tolist(),identity=self.identity)

def make_plan(seed,mode='variable', *, training_steps=None):
    """Build a continuous plan with original source RNG and frozen configuration.

    For the original <=168 GS horizon the source EXP112 configuration remains
    unchanged (182 periods). For a 336 GS *continuous* sequence, only the plan
    *length* is extended, with the same UserPlan.generate stochastic law and
    independent RNG. The first 182 GS of membership/UID histories must be an
    exact prefix of the original 182-GS plan. Extra future periods are used for
    the existing 20-component forecasts, not for privileged demand lookahead.

    An extended-plan identity differs from the original 182-GS SHA by design.
    """
    config = deepcopy(LIFECYCLE)
    if training_steps is not None:
        n=int(training_steps)
        if n<1 or n>336:
            raise ValueError('Acceptance runner supports 1..336 continuous GS only')
        forecast_buffer=config['plan_periods']-168  # original 182-168 = 14
        if forecast_buffer<max(config['forecast_offsets']):
            raise ValueError('Original source plan has insufficient forecast padding')
        config['plan_periods']=max(config['plan_periods'],n+forecast_buffer)
    return UserPlan.generate(config,int(seed),str(mode),REGIONS)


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

# A request belongs to one service. Its stage chain is resolved by the engine.
EVENTS = np.dtype([('t', 'd'), ('user', 'i8'), ('src', 'i4'), ('svc', 'i4')])


class EvolvingDemand:
    """Source clocks run on physical time, independently of deployment and policy."""
    mode = 'evolving'

    def __init__(self, seed, *, rate_scale=1., steps=168, profile='normal'):
        if profile not in ('normal', 'stress'):
            raise ValueError('Unknown evolving demand profile')
        self.profile = profile
        if not 0 < rate_scale <= 1:
            raise ValueError('Bad demand scale')
        self.seed, self.rate_scale = int(seed), float(rate_scale)
        self.horizon = max(182, steps + 14)
        c = self.cfg = ENVIRONMENT['evolving']
        self.identity = hashlib.sha256(json.dumps(
            [self.seed, self.rate_scale, c, profile], sort_keys=True).encode()).hexdigest()
        self.people, self.business, self.traffic = (
            np.random.default_rng(stable_seed(seed, 'evolving', k))
            for k in ('sources', 'intensity', 'arrivals'))
        r = self.people
        self.base = np.repeat(np.arange(10), c['population_by_primary_service'])
        self.n = n = len(self.base)
        self.personal = self.base == c['personal_services'][0]
        self.mobile = self.personal | (self.base == 5)
        self.periodic = np.isin(self.base, c['periodic_services'])
        self.options = np.asarray(c['personal_services'])
        self.intervals = np.asarray(c['mean_interval_s'])
        self.duty = np.asarray(c['active_fraction'])[self.base]
        self.uid = np.arange(n, dtype=np.int64)
        self.registered = r.random(n) < c['registered_fraction']
        self.on = r.random(n) < self.duty
        self.home = r.integers(32, size=n)
        self.away = r.integers(32, size=n)
        self.location = self.home.copy()
        self.pref = r.dirichlet(c['preference_alpha'], size=n)
        self.phase = r.random(n)
        self._move(self.mobile)
        self.daily = self.business.uniform(0, 2*np.pi, 4)
        self.fields = []
        for name, shape in [('regional', (4, 1)), ('service', (1, 10)), ('local', (4, 10))]:
            scale = c[name + '_hours'] * 3600
            self.fields.append((scale, name, self.business.exponential(scale, shape),
                                self._draw_field(name, shape)))
        self.next_burst = self.business.exponential(c['burst_interval_hours']*3600)
        self.bursts = []
        self.period = 1
        self.clock = self.generated = 0.
        self.buffer = np.empty(0, EVENTS)
        self.history = []
        self.counts = np.zeros((32, 10), dtype=np.int64)
        self.active_count = int((self.on & self.registered).sum())

    @property
    def plan(self):
        return self

    @property
    def macro_time(self):
        return (self.period-1)*H

    def node_demand(self, start, end):
        """Last completed cohort only, including when a batch is already queued."""
        if start != self.macro_time or end != start + H:
            raise ValueError('Observation outside current decision')
        return self.history[-1]/H if self.history else np.zeros((32, 10))

    def summary(self, period):
        if period != self.period:
            raise ValueError('No future observations')
        if not self.history:
            return np.zeros(20, dtype=np.float32)
        regional = np.asarray(self.history).reshape(-1, 4, 80).sum(2)/H
        out = []
        for depth in (1, 3, 12, 84):
            rates = regional[-depth:].mean(0)
            out.extend([rates.sum(), *rates])
        return np.asarray(out, dtype=np.float32)/40

    def advance(self):
        if self.clock != self.period*H:
            raise ValueError('Incomplete arrival cohort')
        self.history = self.history[-83:] + [self.counts]
        self.counts = np.zeros_like(self.counts)
        self.period += 1

    def _move(self, which):
        r = self.people
        dest = np.where(r.random(which.sum()) < self.cfg['return_home_probability'],
                        self.home[which], self.away[which])
        self.location[which] = dest

    def _refresh(self, dt):
        c, r = self.cfg, self.people
        def renew(hours):
            return r.random(self.n) < -np.expm1(-dt/(3600*hours))

        # Two-state continuous-time chains sampled at the source refresh epochs.
        p = c['registered_fraction']
        previous = self.registered.copy()
        reset = renew(c['registered_days']*24*(1-p))
        self.registered[reset] = r.random(reset.sum()) < p
        new = self.registered & ~previous
        if new.any():
            self.uid[new] += self.n
            self.home[new] = r.integers(32, size=new.sum())
            self.away[new] = r.integers(32, size=new.sum())
            self.location[new] = self.home[new]
            self.phase[new] = r.random(new.sum())
        changed = (renew(c['personal_preference_days']*24) | new) & self.personal
        if changed.any():
            self.pref[changed] = r.dirichlet(c['preference_alpha'], size=changed.sum())
        change = renew(c['active_hours']*(1-self.duty)) | new
        self.on[change] = r.random(change.sum()) < self.duty[change]
        self._move(self.mobile & renew(c['location_hours']))

    def _draw_field(self, name, shape):
        if self.profile == 'normal':
            return self.business.uniform(*self.cfg[name + '_multiplier'], size=shape)
        sd = self.cfg[name + '_log_sd']
        return self.business.lognormal(-sd**2/2, sd, shape)

    def _intensity(self, t):
        c, r = self.cfg, self.business
        factor = np.ones((4, 10))
        until = np.inf
        for scale, name, due, values in self.fields:
            change = due <= t
            if change.any():
                values[change] = self._draw_field(name, change.sum())
                due[change] = t + r.exponential(scale, change.sum())
            factor *= values
            until = min(until, due.min())
        if self.next_burst <= t:
            self.bursts.append((t + r.uniform(*c['burst_minutes'])*60,
                                r.integers(4), r.integers(10), r.uniform(*c['burst_multiplier'])))
            self.next_burst = t + r.exponential(c['burst_interval_hours']*3600)
        self.bursts = [b for b in self.bursts if b[0] > t]
        for end, region, service, multiplier in self.bursts:
            factor[region, service] *= multiplier
            until = min(until, end)
        return factor, min(until, self.next_burst)

    def _block(self):
        t = self.generated
        if not t:
            self.refresh = self.people.uniform(*self.cfg['refresh_seconds'])
            self.last_refresh = 0.
        if self.refresh <= t:
            self._refresh(t - self.last_refresh)
            self.last_refresh = t
            self.refresh = t + self.people.uniform(*self.cfg['refresh_seconds'])
        factor, due = self._intensity(t)
        self.generated = min(self.refresh, due)
        dt = self.generated - t
        factor *= (1 + self.cfg['daily_amplitude'] *
                   np.sin(2*np.pi*t/DAY + self.daily))[:, None]
        exposure = factor * (dt*self.rate_scale*self.cfg['arrival_intensity_multiplier']) / self.intervals
        active = self.registered & self.on
        self.active_count = int(active.sum())
        # Expand only personal sources into their eligible service channels.
        person = np.flatnonzero(active & self.personal)
        device = np.flatnonzero(active & ~self.personal)
        who = np.concatenate((device, np.repeat(person, len(self.options))))
        service = np.concatenate((self.base[device], np.tile(self.options, len(person))))
        expected = exposure[self.location[who]//8, service]
        expected[len(device):] *= self.pref[person].ravel()
        # Read-only causal observation support. Preserve the phase before this
        # block's speculative generation; never expose buffered future arrivals.
        self.observed_block = (t, self.generated, self.phase.copy(),
                               who.copy(), service.copy(), expected.copy()/dt)
        periodic = self.periodic[who]
        ids = who[periodic]
        volume = self.phase[ids] + expected[periodic]
        counts = np.empty(len(who), dtype=np.int64)
        counts[periodic] = np.floor(volume)
        counts[~periodic] = self.traffic.poisson(expected[~periodic])
        channels = np.repeat(np.arange(len(who)), counts)
        sources = who[channels]
        rows = np.empty(len(channels), EVENTS)
        rows['user'] = self.uid[sources]
        rows['src'] = self.location[sources]
        rows['svc'] = service[channels]
        regular = periodic[channels]
        rows['t'][~regular] = t + dt*self.traffic.random((~regular).sum())
        # Integrate the sampling clock across rate changes and inactive periods.
        ranks = np.arange(len(rows))[regular] - (np.cumsum(counts)-counts)[channels[regular]]
        fraction = (1 + ranks - self.phase[sources[regular]]) / expected[channels[regular]]
        rows['t'][regular] = t + dt*fraction
        self.phase[ids] = volume - counts[periodic]
        return rows[rows['t'].argsort(kind='stable')]

    def read(self, start, end):
        """Half-open arrival stream. Unconsumed events survive any read partition."""
        if start != self.clock or not start < end <= self.period*H:
            raise ValueError('Noncontinuous read or unsplit GS boundary')
        chunks = [self.buffer]
        while self.generated < end:
            chunks.append(self._block())
        last = chunks[-1]
        cut = last['t'].searchsorted(end)
        self.buffer = last[cut:].copy()
        chunks[-1] = last[:cut]
        rows = np.concatenate(chunks)
        self.clock = end
        self.counts += np.bincount(10*rows['src']+rows['svc'], minlength=320).reshape(32, 10)
        return rows

    def arrivals(self, start, end, rng):
        # Arrival RNG is owned by the demand checkpoint, independent of the policy.
        a = self.read(start, end)
        return (Arrival(*row) for row in zip(*(a[k].tolist() for k in EVENTS.names)))


def create_demand(seed, mode, rate_scale, steps=168, *, profile='normal'):
    if mode == 'evolving':
        return EvolvingDemand(seed, rate_scale=rate_scale, steps=steps, profile=profile)
    if profile != 'normal':
        raise ValueError('Stress demand requires evolving mode')
    return FormalDemand(make_plan(seed, mode, training_steps=steps), seed, rate_scale=rate_scale)
