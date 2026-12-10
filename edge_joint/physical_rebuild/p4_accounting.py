"""P4 bounded-memory arrival-owned reward: exact mean, certified P99 interval.

The deterministic P99 certificate is a numerical bin-width bound, NOT a
certificate that a 24-second sample predicts unseen 7200-second queue states.
"""
from __future__ import annotations
from collections import defaultdict
from math import floor, ceil, isfinite
import numpy as np

from .macro_accounting import MacroRewardAccountant, PeriodStats, TOL


class CertifiedHistogram:
    """Constant 8192-bin memory, bounded-interval P99 for nonnegative delays."""
    def __init__(self, max_delay, bins=8192):
        if not isfinite(float(max_delay)) or max_delay <= 0 or not (128 <= int(bins) <= 65536):
            raise ValueError('Invalid certified delay histogram bounds')
        self.maximum=float(max_delay)
        self.bins=int(bins)
        self.width=self.maximum/self.bins
        self.counts=np.zeros(self.bins, dtype=np.int64)
        self.total=0

    def append(self, x):
        v=float(x)
        if not isfinite(v) or v < 0 or v > self.maximum+1e-8:
            raise ValueError('Delay exceeds certified histogram bound')
        idx=min(self.bins-1,int(max(v,0.)/self.width))
        self.counts[idx]+=1
        self.total+=1

    def __len__(self):return self.total

    def p99_bounds(self):
        if self.total==0:return None
        h=(self.total-1)*.99
        low=int(floor(h));high=int(ceil(h))
        cdf=np.cumsum(self.counts)
        i=int(np.searchsorted(cdf,low,side='right'))
        j=int(np.searchsorted(cdf,high,side='right'))
        frac=h-low
        lower=((1-frac)*i+frac*j)*self.width
        upper=min(self.maximum,lower+self.width)
        return dict(lower=float(lower),upper=float(upper),estimate=float((lower+upper)/2),
                    deterministic_abs_error_max=float((upper-lower)/2),count=int(self.total))

    def compact(self):
        return dict(maximum=self.maximum,bins=self.bins,total=int(self.total),
                    counts=[[int(i),int(v)] for i,v in enumerate(self.counts) if v])

    @classmethod
    def restore(cls,state):
        o=cls(state['maximum'],state['bins'])
        o.total=int(state['total'])
        for i,v in state['counts']:
            if not(0<=i<o.bins and v>0) or o.counts[i]:raise ValueError('Bad histogram bin')
            o.counts[i]=v
        if int(o.counts.sum())!=o.total:raise ValueError('Histogram count mismatch')
        return o


class StreamingMacroRewardAccountant(MacroRewardAccountant):
    """Drop exact delay arrays while keeping original P1 Reward mathematically."""
    SCHEMA='macro-reward-streamed-P4-v1'

    def __init__(self, *, delay_weight, failure_penalty_seconds,
                 max_request_timeout_seconds, macro_seconds=7200., bins=8192):
        super().__init__(delay_weight=delay_weight,
                         failure_penalty_seconds=failure_penalty_seconds,
                         macro_seconds=macro_seconds)
        self.max_delay=float(max_request_timeout_seconds+failure_penalty_seconds)
        self.bins=int(bins)
        if self.max_delay <= 0:raise ValueError('Nonpositive maximum penalized delay')
        self.quantile_records={}
        self.final_results={}

    def _period(self, period):
        s=super()._period(period)
        if isinstance(s.penalized_delays_seconds,list):
            if len(s.penalized_delays_seconds):
                raise ValueError('Cannot silently convert populated delay list')
            s.penalized_delays_seconds=CertifiedHistogram(self.max_delay,self.bins)
        return s

    def release_ready(self,physical_time):
        out=[]
        pending_periods=set(self.pending.values())
        for p in sorted(self.periods):
            s=self.periods[p]
            if s.released or not s.closed or p in pending_periods:continue
            if s.requests!=s.completed+s.timed_out or len(s.penalized_delays_seconds)!=s.requests:
                raise AssertionError('Macro scoring cohort incomplete')
            hist=s.penalized_delays_seconds
            q=hist.p99_bounds()
            mean=s.delay_sum_seconds/s.requests if s.requests else None
            mean_success=s.completed_delay_sum_seconds/s.completed if s.completed else None
            reward=-(self.delay_weight*(mean or 0.)+s.holding_cost+s.switch_cost)
            record=dict(period=p,decision=s.decision,decision_identity=s.decision_identity,
                        released_at_physical_seconds=float(physical_time),
                        delayed_release=physical_time>(p+1)*self.macro_seconds+TOL,
                        requests=s.requests,completed=s.completed,timed_out=s.timed_out,
                        timeout_fraction=s.timed_out/s.requests if s.requests else None,
                        completed_e2e_seconds=mean_success, penalized_e2e_seconds=mean,
                        p99_penalized_seconds=None if q is None else q['estimate'],
                        p99_lower_seconds=None if q is None else q['lower'],
                        p99_upper_seconds=None if q is None else q['upper'],
                        p99_deterministic_abs_error_max_seconds=None if q is None else q['deterministic_abs_error_max'],
                        penalized_total_seconds=s.delay_sum_seconds,
                        holding_cost=s.holding_cost,switch_cost=s.switch_cost,
                        reward_raw=reward,score_type='FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD')
            s.released=True
            self.released.append(p)
            self.quantile_records[p]=q
            self.final_results[p]=record
            # Remove the 8192-bin array on release; only scalar metadata remain.
            s.penalized_delays_seconds=None
            out.append(record)
        return out

    def as_state(self):
        periods={}
        for p,s in self.periods.items():
            r=vars(s).copy()
            h=r.pop('penalized_delays_seconds')
            r['histogram']=None if h is None else h.compact()
            periods[str(p)]=r
        return dict(schema=self.SCHEMA,delay_weight=self.delay_weight,
                    failure_penalty_seconds=self.failure_penalty_seconds,
                    max_delay=self.max_delay,bins=self.bins,
                    macro_seconds=self.macro_seconds,
                    request_cursor=self.request_cursor,
                    pending={str(k):int(v) for k,v in self.pending.items()},
                    periods=periods,released=list(self.released),
                    quantile_records={str(p):x for p,x in self.quantile_records.items()},
                    final_results={str(p):x for p,x in self.final_results.items()})

    @classmethod
    def from_state(cls,data):
        if data.get('schema')!=cls.SCHEMA:raise ValueError('Unsupported P4 reward schema')
        obj=cls(delay_weight=data['delay_weight'],failure_penalty_seconds=data['failure_penalty_seconds'],
                max_request_timeout_seconds=data['max_delay']-data['failure_penalty_seconds'],
                macro_seconds=data['macro_seconds'],bins=data['bins'])
        obj.request_cursor=int(data['request_cursor'])
        obj.pending={int(k):int(v) for k,v in data['pending'].items()}
        for p,z in data['periods'].items():
            v=dict(z)
            hist=v.pop('histogram')
            s=PeriodStats(**v)
            s.penalized_delays_seconds=(None if hist is None else CertifiedHistogram.restore(hist))
            obj.periods[int(p)]=s
        obj.released=list(map(int,data['released']))
        obj.quantile_records={int(k):v for k,v in data['quantile_records'].items()}
        obj.final_results={int(k):v for k,v in data['final_results'].items()}
        if len(set(obj.released))!=len(obj.released):raise ValueError('Duplicate releases')
        return obj
