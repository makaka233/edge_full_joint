"""EXP112 UserPlan: source-compatible deterministic generator and identity.

Source contract: edge_d/user_lifecycle.py @ 733dbbc77d8e392e33808456efd1ed0297ab64df.
This module intentionally contains only the UserPlan logic. It does not claim
that the legacy LocalDemandWorld's rate/mark innovations have been transplanted.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import numpy as np

from .paths import CONFIG as CONFIG_DIRECTORY
CONFIG=CONFIG_DIRECTORY/'exp112_lifecycle.json'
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
    config=json.loads(CONFIG.read_text())
    if training_steps is not None:
        n=int(training_steps)
        if n<1 or n>336:
            raise ValueError('Acceptance runner supports 1..336 continuous GS only')
        forecast_buffer=config['plan_periods']-168  # original 182-168 = 14
        if forecast_buffer<max(config['forecast_offsets']):
            raise ValueError('Original source plan has insufficient forecast padding')
        config['plan_periods']=max(config['plan_periods'],n+forecast_buffer)
    return UserPlan.generate(config,int(seed),str(mode),REGIONS)
