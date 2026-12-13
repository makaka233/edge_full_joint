"""Legacy EXP086/112 demand generation and the opt-in two-source city.

The LongDemandWorld and DynamicWorld transformations here match the original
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

from .native.inputs import ENVIRONMENT, LONG, LIFECYCLE, CITY_DEMAND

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


CITY_INPUT = np.dtype([('t', '<f8'), ('id', '<i4'), ('user', '<i8'),
                       ('access', '<i4'), ('service', '<i4')], align=True)
FIXED_USER = 1 << 62


class CityPlan:
    """One stable population. Home, work and leisure anchors persist across days."""

    mode = 'city'

    def __init__(self, seed, training_steps, *, regional_control=False):
        self.seed = seed
        self.config = cfg = deepcopy(CITY_DEMAND)
        if regional_control:
            if 'multiday' not in cfg:
                raise ValueError('Paired control requires regional_multiday')
            cfg['version'] = cfg.pop('multiday')['base_version']
        self.horizon = max(182, training_steps + 14)
        self.identity = hashlib.sha256(json.dumps(
            [seed, self.horizon, cfg], sort_keys=True, separators=(',', ':')
        ).encode()).hexdigest()
        m, f = cfg['mobile'], cfg['fixed']
        n, nf = m['count'], f['count']
        self.active = [np.arange(n, dtype=np.int32)] * self.horizon
        self.user_prefix = seed << 24
        rng = np.random.default_rng(stable_seed(seed, 'city-population'))

        def anchors(key):
            return 8 * rng.choice(4, n, p=m[key]) + rng.integers(8, size=n)

        self.anchors = np.stack([anchors('home_regions'), anchors('work_regions'),
                                 rng.integers(16, 24, size=n), anchors('leisure_regions')])
        self.preference = np.ones((n, len(m['services'])))
        self.preference[self.active[0], rng.integers(len(m['services']), size=n)] = m['preferred_multiplier']
        self.activity = rng.lognormal(0, m['user_log_sd'], size=n)
        self.fixed_category = np.arange(nf) % len(f['services'])
        self.fixed_access = np.empty(nf, dtype=np.int32)
        for i, regions in enumerate(f['service_regions']):
            devices = self.fixed_category == i
            count = int(devices.sum())
            self.fixed_access[devices] = 8 * rng.choice(4, count, p=regions) + rng.integers(8, size=count)
        self._cached_day = None

    def location(self, day, hour, users):
        """Activity and AP at the actual request clock, including the two commutes."""
        weekend = int(day % 7 >= 5)
        if self._cached_day != day:
            rng = np.random.default_rng(stable_seed(self.seed, 'city-trips', day))
            m = self.config['mobile']
            n = m['count']
            depart = rng.uniform(*m['depart_hours'][weekend], size=n)
            leave = rng.uniform(*m['return_hours'][weekend], size=n)
            travel = rng.uniform(*m['transit_hours'], size=n)
            away = rng.random(n) < m['out_probability'][weekend]
            self._trip = (depart, leave, travel, away)
            self._cached_day = day
        depart, leave, travel, away = (a[users] for a in self._trip)
        outside = away & (hour >= depart) & (hour < leave + travel)
        transit = (hour < depart + travel) | (hour >= leave)
        state = np.where(outside, np.where(transit, 2, 3 if weekend else 1), 0)
        return state, self.anchors[state, users]

    def counts_at(self, period):
        if not 1 <= period <= self.horizon:
            raise ValueError('City plan exhausted')
        day, seconds = divmod((period - 1) * H, DAY)
        _, access = self.location(int(day), seconds / 3600, self.active[0])
        return np.bincount(access, minlength=32)

    def summary(self, period):
        """Twenty D/T features. Missing lagged observations repeat the first snapshot."""
        values = []
        for lag in self.config['history_lags_gs']:
            counts = self.counts_at(max(1, period - lag))
            values.extend([counts.sum(), *counts.reshape(4, 8).sum(1)])
        return np.asarray(values, dtype=np.float32) / LIFECYCLE['summary_scale']

    def audit(self, period):
        counts = self.counts_at(period)
        return dict(period=period, active_users=int(counts.sum()),
                    fixed_devices=len(self.fixed_access), access_users=counts.tolist(),
                    summary=self.summary(period).tolist(), identity=self.identity)


class CityDemand:
    """Piecewise linear intensity per source and service, independently marked by AP.

    Each knot interval uses a keyed Poisson process for the two triangular basis
    functions. Queries in any order, including a partial tail, give identical
    arrival times and marks. The physical runner receives only the requested slice.
    """

    def __init__(self, seed, *, training_steps=168, rate_scale=1., regional_control=False):
        if not 0 <= seed < 2**32 or not 0 < rate_scale <= 1 or not 1 <= training_steps <= 336:
            raise ValueError('Invalid city demand seed, scale or horizon')
        self.seed, self.rate_scale = int(seed), float(rate_scale)
        self.period = 1
        self.plan = CityPlan(self.seed, int(training_steps), regional_control=regional_control)
        cfg = self.plan.config
        self.dt = cfg['knot_seconds']
        if DAY % self.dt or not 0 < self.dt < H:
            raise ValueError('City intensity knots must subdivide the day')
        self.knots_per_day = int(DAY / self.dt)
        self.phase = np.random.default_rng(stable_seed(seed, 'city-phase')).uniform(0, 2*np.pi)
        hours, profile = cfg['clock_hours'], np.asarray(cfg['rps_profile'])
        mean = np.dot(np.diff(hours), profile[:-1] + profile[1:]) / 48
        self.factor = cfg['nominal_rps'] * self.rate_scale / mean
        m, f = cfg['mobile'], cfg['fixed']
        self.mobile_services = np.asarray(m['services'])
        self.fixed_services = np.asarray(f['services'])[self.plan.fixed_category]
        self.mix = np.array([m[k + '_mix'] for k in ('home', 'work', 'transit', 'leisure')])
        self.fixed_counts = np.bincount(self.plan.fixed_category)
        self._last_knot = None
        self._projects = []
        if 'multiday' in cfg:
            for region in range(4):
                rng = np.random.default_rng(stable_seed(self.seed, 'city-projects', region))
                # Warm up independent renewal processes before day zero. Do not reset on Mondays.
                self._projects.append(dict(rng=rng, next_hour=-28*24 + rng.uniform(0, 24), runs=[]))

    def _project_weights(self, hour):
        """Only the generator uses task lifetimes. The policy receives current rates."""
        cfg = self.plan.config['multiday']
        weights = np.ones((4, 10))
        for region, stream in enumerate(self._projects):
            rng, runs = stream['rng'], stream['runs']
            choices = cfg['projects_by_region'][region]
            while stream['next_hour'] <= hour:
                start = stream['next_hour']
                duration = rng.integers(*cfg['duration_days'], endpoint=True)
                end = start + 24 * int(duration)
                pair = choices[rng.integers(len(choices))]
                peak = rng.uniform(*cfg['relative_activity'])
                runs.append((start, end, pair, peak))
                stream['next_hour'] = end + 24 * rng.uniform(*cfg['gap_days'])
            # The caller can request a partial tail and then return to a much earlier day.
            index = bisect_right(runs, hour, key=lambda row: row[0]) - 1
            if index >= 0:
                start, end, pair, peak = runs[index]
                fraction = max(0., min(1., (hour-start)/cfg['ramp_hours'], (end-hour)/cfg['ramp_hours']))
                weights[region, pair] += (peak - 1) * fraction
        return weights

    @property
    def macro_time(self):
        return (self.period - 1) * H

    def advance(self):
        if self.period >= self.plan.horizon:
            raise ValueError('City plan exhausted')
        self.period += 1

    def event(self, day):
        """Internal to the generator. A day has at most one finite, service-specific burst."""
        cfg = self.plan.config
        rng = np.random.default_rng(stable_seed(self.seed, 'city-event', day))
        if rng.random() >= cfg['event_probability_per_day']:
            return None
        return (int(rng.integers(10)), rng.uniform(*cfg['event_center_hours']),
                rng.uniform(*cfg['event_half_width_hours']), rng.uniform(*cfg['event_extra_fraction']))

    def _knot(self, k):
        if k == self._last_knot:
            return self._cached_rates
        plan, cfg = self.plan, self.plan.config
        day, index = divmod(k, self.knots_per_day)
        hour = index * self.dt / 3600
        profile = np.interp(hour, cfg['clock_hours'], cfg['rps_profile'])
        fixed = np.interp(hour, cfg['clock_hours'], cfg['fixed_fraction'])
        weeks = cfg['weekday_factor']
        # Weekday levels are centered at noon, with a continuous midnight transition.
        weekly = np.interp(hour, [0, 1, 23, 24],
                           [(weeks[(day-1) % 7] + weeks[day % 7]) / 2,
                            weeks[day % 7], weeks[day % 7],
                            (weeks[day % 7] + weeks[(day+1) % 7]) / 2])
        cycle = 1 + cfg['long_amplitude'] * np.sin(
            self.phase + 2*np.pi*k / (cfg['long_cycle_days'] * self.knots_per_day))
        rng = np.random.default_rng(stable_seed(self.seed, 'city-noise', k))
        sigma = cfg['knot_noise_sd']
        total = self.factor * profile * weekly * cycle * rng.lognormal(-sigma**2 / 2, sigma)

        m, f = cfg['mobile'], cfg['fixed']
        state, access = plan.location(day, hour, plan.active[0])
        pref = plan.preference * self.mix[state]
        activity = plan.activity * np.asarray(m['activity_weights'])[state]
        mobile = pref / pref.sum(1, keepdims=True) * activity[:, None]
        mobile *= total * (1 - fixed) / activity.sum()
        shift = np.interp(hour, f['shift_hours'], [0, 1, 1, 0])
        if day % 7 >= 5:
            shift *= f['weekend_shift_fraction']
        mix = shift * np.asarray(f['work_mix']) + (1 - shift) * np.asarray(f['other_mix'])
        devices = total * fixed * (mix / self.fixed_counts)[plan.fixed_category]
        event = self.event(day)
        if event is not None:
            service, center, width, extra = event
            gain = 1 + extra * max(0., 1 - abs(hour - center) / width)
            mobile[:, self.mobile_services == service] *= gain
            devices[self.fixed_services == service] *= gain
        if self._projects:
            # Reallocate the original offered load, including its short burst. Keep the
            # exact baseline CDF endpoint for common Poisson counts, times and request IDs.
            self._paired_total = np.cumsum(np.concatenate((mobile.ravel(), devices)))[-1]
            weights = self._project_weights(k * self.dt / 3600)
            mobile *= weights[access[:, None] // 8, self.mobile_services]
            devices *= weights[plan.fixed_access // 8, self.fixed_services]
            scale = self._paired_total / (mobile.sum() + devices.sum())
            mobile *= scale
            devices *= scale
        self._last_knot = k
        self._cached_rates = np.concatenate((mobile.ravel(), devices))
        return self._cached_rates

    def rates(self, t):
        """Instantaneous AP × service intensity, in requests/s. AP changes at real handoffs."""
        if not np.isfinite(t) or t < 0:
            raise ValueError('Invalid city clock')
        k, seconds = divmod(t, self.dt)
        values = self._knot(int(k))
        if seconds:
            values = values + (self._knot(int(k) + 1) - values) * (seconds / self.dt)
        day, seconds = divmod(t, DAY)
        _, ap = self.plan.location(int(day), seconds / 3600, self.plan.active[0])
        n = self.plan.preference.size
        result = np.zeros((32, 10))
        for svc, column in zip(self.mobile_services, values[:n].reshape(len(ap), -1).T):
            result[:, svc] = np.bincount(ap, column, minlength=32)
        np.add.at(result, (self.plan.fixed_access, self.fixed_services), values[n:])
        return result

    def node_demand(self, start, end):
        """Policy view. Never integrate the unobserved remainder of the GS."""
        if start != self.macro_time or end <= start:
            raise ValueError('Observation must start at the current city clock')
        return self.rates(start)

    def _block(self, k):
        """Return a sorted independent block from a linear marked Poisson process."""
        rng = np.random.default_rng(stable_seed(self.seed, 'city-arrivals', k))
        times, marks = [], []
        for right in (0, 1):
            cdf = np.cumsum(self._knot(k + right))
            if self._projects:
                cdf[-1] = self._paired_total
            count = rng.poisson(cdf[-1] * self.dt / 2)
            x = np.sqrt(rng.random(count))
            times.append((k + (x if right else 1 - x)) * self.dt)
            marks.append(np.searchsorted(cdf, rng.random(count) * cdf[-1], side='right'))
        times, marks = np.concatenate(times), np.concatenate(marks)
        order = np.argsort(times, kind='stable')
        times, marks = times[order], marks[order]
        times = np.minimum(times, np.nextafter(float((k+1)*self.dt), -np.inf))
        mobile = marks < self.plan.preference.size
        persons, categories = divmod(marks[mobile], len(self.mobile_services))
        devices = marks[~mobile] - self.plan.preference.size
        day = k // self.knots_per_day
        _, ap = self.plan.location(day, (times[mobile] - day * DAY) / 3600, persons)
        rows = np.zeros(len(times), dtype=CITY_INPUT)
        rows['t'] = times
        rows['user'][mobile] = self.plan.user_prefix + persons
        rows['user'][~mobile] = FIXED_USER + self.plan.user_prefix + devices
        rows['access'][mobile] = ap
        rows['access'][~mobile] = self.plan.fixed_access[devices]
        rows['service'][mobile] = self.mobile_services[categories]
        rows['service'][~mobile] = self.fixed_services[devices]
        return rows

    def table(self, start, end, first_id=0):
        """The 32-byte native request ABI. Zeroed alignment bytes are part of the fingerprint."""
        if not 0 <= start < end or not np.isfinite(end) or first_id < 0:
            raise ValueError('Invalid city arrival range')
        blocks = []
        for k in range(math.floor(start / self.dt), math.ceil(end / self.dt)):
            rows = self._block(k)
            a, b = rows['t'].searchsorted([start, end])
            blocks.append(rows[a:b])
        count = sum(map(len, blocks))
        if first_id + count > 2**31:
            raise ValueError('Native request id overflow')
        result = np.zeros(count, dtype=CITY_INPUT)
        np.concatenate(blocks, out=result)
        result['id'] = np.arange(first_id, first_id + count, dtype=np.int32)
        return result

    def arrivals(self, start, end, rng=None):
        # The seed and absolute knot select the process. Arm-local RNG is deliberately unused.
        rows = self.table(start, end)
        return [Arrival(t, user, ap, svc) for t, _, user, ap, svc in rows.tolist()]

    arrivals_batched_exact_law = arrivals
