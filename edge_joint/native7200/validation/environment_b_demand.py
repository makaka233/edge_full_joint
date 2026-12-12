"""Exogenous continuous-clock preview. Never imported by the production runner."""
import csv
from hashlib import sha256
import json

import numpy as np

from ..formal_userplan import UserPlan, REGIONS
from ..paths import CONFIG

H = 7200
DAY = 86400


class Demand:
    """Cohort anchors from EXP112, with staggered membership and individual trips."""

    def __init__(self, spec, key):
        self.key = key
        self.cfg = cfg = spec["activity"]
        self.steps = spec["days"]*12
        lifecycle = json.loads((CONFIG/"exp112_lifecycle.json").read_text())
        lifecycle.update(plan_periods=self.steps+1, forecast_offsets=[])
        self.plan = UserPlan.generate(lifecycle,key,"variable",REGIONS)
        self.rate = lifecycle["reference_rate_per_second"]/lifecycle["reference_users"]
        self.uid = np.array(self.plan.uid,dtype=np.int64)
        rng = np.random.default_rng([key,1])
        self.offset = rng.uniform(-cfg["spread_hour"],cfg["spread_hour"],len(self.uid))
        self.dest = []
        # Changing the horizon changes UID array lengths. Separate streams
        # prevent future registrations from moving earlier users to other APs.
        for day_type,kind in enumerate(("weekday","weekend")):
            trip_rng = np.random.default_rng([key,1,day_type,1])
            ap_rng = np.random.default_rng([key,1,day_type,2])
            region = trip_rng.choice(4,len(self.uid),p=cfg[kind+"_destination"])
            self.dest.append(8*region+ap_rng.integers(8,size=len(self.uid)))
        self.preference = np.ones((5,10))
        self.preference[np.arange(10)//2,np.arange(10)] = cfg["preference_gain"]
        self.away = np.array(cfg["away_mark"])
        self.knot = cfg["drift_days"]*DAY
        rng = np.random.default_rng([key,2])
        self.drift = rng.normal(0,cfg["drift_log_sd"],(spec["days"]//cfg["drift_days"]+2,10))
        rng = np.random.default_rng([key,3])
        self.events = []
        start = 0.
        while True:
            start += rng.exponential(cfg["event_mean_gap_days"]*DAY)
            if start>=self.steps*H:
                break
            length = rng.uniform(*cfg["event_duration_hours"])*3600
            self.events.append((start,length,int(rng.integers(4)),int(rng.integers(10))))
        self.cached_day = -1

    def interval(self, step):
        if not 0 <= step < self.steps:
            raise ValueError("Time outside registered preview")
        start = step*H
        before,after = self.plan.active[step:step+2]
        ids = np.union1d(before,after)
        joining = np.flatnonzero(~np.isin(ids,before))
        leaving = np.flatnonzero(~np.isin(ids,after))
        rng = np.random.default_rng([self.key,4,step])
        # Paired replacements share a random time; surplus joins or exits
        # change population monotonically between the two registered counts.
        times = start+rng.uniform(.001,H-.001,max(len(joining),len(leaving)))
        enter = np.full(len(ids),float(start))
        exit_at = np.full(len(ids),float(start+H))
        enter[joining] = times[:len(joining)]
        exit_at[leaving] = times[:len(leaving)]
        day = step//12
        weekend = day%7 >= 5
        if self.cached_day != day:
            rng = np.random.default_rng([self.key,5,day])
            label = "weekend" if weekend else "weekday"
            self.trips = rng.random(len(self.uid))<self.cfg[label+"_trip_probability"]
            self.jitter = np.random.default_rng([self.key,5,day,1]).uniform(-.5,.5,len(self.uid))
            self.cached_day = day
        offset = self.offset[ids]+self.jitter[ids]
        depart = day*DAY+(self.cfg["commute_start_hour"]+offset)*3600
        back = day*DAY+(self.cfg["commute_end_hour"]+offset)*3600
        return ids,enter,exit_at,depart,back,self.trips[ids],self.dest[weekend][ids]

    def intensity(self, cohort, t, index=None):
        """Return AP, requests/s per individual, conditional service probabilities."""
        if index is not None:
            cohort = tuple(v[index] for v in cohort)
        ids,enter,exit_at,depart,back,travels,destination = cohort
        away = travels & (t>=depart) & (t<back)
        ap = np.where(away,destination,self.plan.access[ids])
        c = self.cfg
        # Weekend transition has a continuous two-hour ramp at each end.
        week = (t/DAY)%7
        factor = np.clip(np.minimum(week-5,7-week)*12,0,1)
        daily = 1+c["rate_amplitude"]*np.cos(2*np.pi*(t/DAY-.60))
        rate = self.rate*daily*(1+(c["weekend_rate_factor"]-1)*factor)
        rate = rate*(1+c["away_rate_gain"]*away)*((enter<=t)&(t<exit_at))
        k = np.floor(t/self.knot).astype(int)
        f = np.asarray(t/self.knot-k)[...,None]
        mark = self.preference[self.plan.group[ids]]
        mark *= np.exp((1-f)*self.drift[k]+f*self.drift[k+1])
        mark[away] *= self.away
        for start,length,region,service in self.events:
            w = np.sin(np.pi*np.clip((t-start)/length,0,1))**2
            gain = w*(ap//8==region)
            rate *= 1+c["event_rate_gain"]*gain
            mark[:,service] *= 1+(c["event_mark_gain"]-1)*gain
        mark /= mark.sum(1,keepdims=True)
        return ap,rate,mark

    def snapshot(self, cohort, t):
        ap,rate,mark = self.intensity(cohort,t)
        x = np.zeros((32,10))
        np.add.at(x,ap,mark*rate[:,None])
        active = rate>0
        if not np.isclose(x.sum(),rate.sum(),atol=1e-11,rtol=0):
            raise ValueError("Request intensity imbalance")
        return x,int(active.sum()),int((active & (ap!=self.plan.access[cohort[0]])).sum())

    def requests(self, step):
        """Exact marked Poisson thinning for one full demand interval, no physics."""
        c = self.cfg
        cohort = self.interval(step)
        overlap = sum(a<(step+1)*H and a+dt>step*H for a,dt,_,_ in self.events)
        bound = (self.rate*(1+c["rate_amplitude"])*(1+c["away_rate_gain"])*
                 max(1,c["weekend_rate_factor"])*(1+c["event_rate_gain"])**overlap)
        rng = np.random.default_rng([self.key,6,step])
        n = rng.poisson(len(cohort[0])*bound*H)
        t = np.sort(rng.uniform(step*H,(step+1)*H,n))
        i = rng.integers(len(cohort[0]),size=n)
        ap,rate,mark = self.intensity(cohort,t,i)
        if not np.all((0<=rate)&(rate<=bound*(1+1e-12))):
            raise ValueError("Invalid thinning bound")
        keep = rng.uniform(0,bound,n)<rate
        cdf = mark[keep].cumsum(1)
        cdf[:,-1] = 1
        service = (rng.random((len(cdf),1))>=cdf).sum(1)
        out = np.empty(len(cdf),[("seconds","<f8"),("uid","<i8"),("ap","u1"),("service","u1")])
        out["seconds"],out["uid"] = t[keep],self.uid[cohort[0][i[keep]]]
        out["ap"],out["service"] = ap[keep],service
        return out


def trace(spec,key,folder):
    dem = Demand(spec,key)
    h = sha256()
    sizes = []
    for step in range(2):
        rows = dem.requests(step)
        if rows.tobytes() != dem.requests(step).tobytes():
            raise ValueError("Request replay differed")
        h.update(rows.tobytes())
        sizes.append(len(rows))
    field = ["seconds","active","away","rps"]+[f"region{i}" for i in range(4)]
    field += [f"service{i}" for i in range(10)]
    series = []
    gaps = []
    last = None
    with (folder/f"trace_{key}.csv").open("x",encoding="utf-8",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(field)
        for step in range(dem.steps):
            cohort = dem.interval(step)
            for t in range(step*H,(step+1)*H,1800):
                x,active,away = dem.snapshot(cohort,t)
                if t%H==0:
                    if active != len(dem.plan.active[step]):
                        raise ValueError("Mismatch at population anchor")
                    if last is not None:
                        gaps.append(float(np.max(np.abs(x-last))))
                series.append(x)
                writer.writerow([t,active,away,x.sum(),*x.reshape(4,8,10).sum((1,2)),*x.sum(0)])
            last = dem.snapshot(cohort,np.nextafter((step+1)*float(H),-np.inf))[0]
    if max(gaps)>1e-9:
        raise ValueError("Artificial boundary jump in AP/service rates")
    rates = np.asarray(series)
    total = rates.sum((1,2))
    week_mix = rates.reshape(-1,7*48,32,10).sum((1,2))
    week_mix /= week_mix.sum(1,keepdims=True)
    return dict(key=key,plan_hash=dem.plan.identity,request_counts=sizes,prefix_sha256=h.hexdigest(),
                request_layout="sorted little-endian f64 seconds, i64 uid, u8 ap, u8 service",
                intervals=dem.steps,gs_boundaries=len(gaps),max_ap_service_jump_rps=max(gaps),
                mean_rps=total.mean(),min_rps=total.min(),max_rps=total.max(),
                weekday_mean_rps=total.reshape(-1,7,48)[:,:5].mean(),
                weekend_mean_rps=total.reshape(-1,7,48)[:,5:].mean(),
                events=dem.events,weekly_service_share=week_mix.tolist(),
                max_weekly_service_tv=float(abs(np.diff(week_mix,axis=0)).sum(1).max()/2)), rates
