"""Independent urban activity calendar. No policy, resource or historical plan input."""
import json

import numpy as np

from ..paths import CONFIG


SPEC = CONFIG / "environment_c.json"
HOUR = 3600
DAY = 24*HOUR
ROW = np.dtype([("seconds", "<f8"), ("uid", "<i8"), ("ap", "u1"), ("service", "u1")])


class CityDemand:
    """Time in seconds since Monday midnight. Each physical hour has its own stream."""

    def __init__(self, spec, key):
        self.key = int(key)
        self.days = int(spec["days"])
        self.steps = self.days*12
        cfg = json.loads(SPEC.read_text(encoding="utf8"))
        if cfg["schema"] != "city-activity-sources-v2" or self.days < 1:
            raise ValueError("Unexpected city calendar")
        self.regions = cfg["regions"]
        m, d, self.event_cfg = cfg["residents"], cfg["devices"], cfg["events"]
        self.people = m
        self.n = m["count"]
        rng = self._rng(1)
        self.job = rng.choice(4, self.n, p=m["occupation_share"])
        self.home = rng.choice(4, self.n, p=m["home_share"])*8 + rng.integers(8, size=self.n)
        self.work = np.empty(self.n, dtype=int)
        for i, areas in enumerate(m["work_area_by_occupation"]):
            sel = self.job == i
            self.work[sel] = rng.choice(4, sel.sum(), p=areas)*8 + rng.integers(8, size=sel.sum())
        self.chronotype = rng.uniform(-0.65, 0.65, self.n)
        self.mobility = rng.uniform(0.4, 0.95, self.n)
        self.preferred = rng.integers(len(m["services"]), size=self.n)
        self.activity = rng.uniform(*m["person_activity_range"], size=self.n)
        self.weights = np.array(m["state_weights"], dtype=float)
        self.per_hour = np.asarray(m["requests_per_hour"])
        self.mobile_services = np.array(m["services"])
        self.drift = self._rng(2).uniform(*m["weekly_drift_range"], size=(self.days//7+2, 5))

        # Assign permanent sites independently of the deployment and host capacities.
        sites = self._rng(3)
        fleet = []
        for region, counts in enumerate(d["units_by_region"]):
            for kind, count in enumerate(counts):
                cluster = sites.permutation(8)
                fleet.extend((8*region + cluster[j % 8], kind) for j in range(count))
        self.device_ap, self.device_kind = np.array(fleet).T
        self.device_service = np.array(d["services"])[self.device_kind]
        self.device_hz = 1/np.array(d["mean_seconds_per_batch"])[self.device_kind]
        self.device_amp = np.array(d["daily_amplitude"])[self.device_kind]
        self.peak = np.array(d["peak_hour_by_region"])[self.device_ap//8]
        self.weekend = np.array(d["weekend_multiplier_by_region"])[self.device_ap//8]
        self.events = []
        for day in range(self.days):
            rng = self._rng(4, day)
            for _ in range(rng.poisson(self.event_cfg["mean_count_per_day"])):
                self.events.append(((day+rng.random())*DAY,
                                    rng.uniform(*self.event_cfg["duration_hours"])*HOUR,
                                    int(rng.integers(4)), int(rng.integers(2))))
        self.events.sort()
        self._calendar = None

    def _rng(self, stream, index=0):
        return np.random.default_rng([self.key, 720003, stream, index])

    def _day(self, day):
        if self._calendar is not None and self._calendar[0] == day:
            return self._calendar[1]
        rng = self._rng(5, day)
        m = self.people
        shifts = "work_probability_weekend" if day % 7 >= 5 else "work_probability_weekday"
        workday = rng.random(self.n) < np.array(m[shifts])[self.job]
        shopping = rng.random(self.n) < np.where(workday, m["shop_probability_workday"],
                                               m["shop_probability_day_off"])
        store = rng.choice(4, self.n, p=m["shop_area_share"])*8 + rng.integers(8, size=self.n)
        wake = 6.9 + self.chronotype + rng.uniform(-.3, .3, self.n) + .8*(~workday)
        sleep = 22.75 + self.chronotype + rng.uniform(-.25, .25, self.n)
        depart = wake + rng.uniform(.85, 1.45, self.n)
        arrival = depart + self.mobility
        leave = arrival + rng.uniform(7, 8.25, self.n)
        home = leave + self.mobility
        shop = np.where(workday, home + rng.uniform(.25, .8, self.n), rng.uniform(10, 16, self.n))
        end = np.minimum(shop + rng.uniform(1., 2.3, self.n), sleep)
        schedule = workday, shopping, store, wake, sleep, depart, arrival, leave, home, shop, end
        self._calendar = day, schedule
        return schedule

    def _activity(self, day, h, user):
        duty, outing, store, wake, sleep, depart, arrive, leave, home, shop, end = self._day(day)
        transit = duty[user] & (h >= depart[user]) & (h < home[user])
        working = transit & (h >= arrive[user]) & (h < leave[user])
        visiting = outing[user] & (h >= shop[user]) & (h < end[user])
        resting = (h < wake[user]) | (h >= sleep[user])
        state = np.select([resting, visiting, working, transit], [0, 4, 3, 2], default=1)
        near_job = duty[user] & (h >= .5*(depart[user]+arrive[user])) & (h < .5*(leave[user]+home[user]))
        ap = np.where(visiting, store[user], np.where(near_job, self.work[user], self.home[user]))
        return state, ap

    def _effects(self, t, ap, events, kind=None):
        """Concurrent local activities combine by maximum incremental effect."""
        c = self.event_cfg
        boost = np.zeros(len(t))
        marks = None
        for start, duration, region, tag in events:
            active = (ap//8 == region) & (start < t) & (t < start+duration)
            gain = np.sin(np.pi*(t[active]-start)/duration)**2
            if kind is None:
                inc = c["mobile_lift"][tag]
                if marks is None:
                    marks = np.zeros((len(t), len(self.mobile_services)))
                effect = gain[:, None]*np.array(c["mobile_service_lift"][tag])
                marks[active] = np.maximum(marks[active], effect)
            else:
                inc = np.array(c["device_lift"][tag])[kind[active]]
            boost[active] = np.maximum(boost[active], gain*inc)
        return 1+boost, marks

    @staticmethod
    def _accept(rng, ratio):
        if not np.all((0 <= ratio) & (ratio <= 1+1e-12)):
            raise ValueError("City arrival bound violated")
        return rng.random(len(ratio)) < ratio

    def _mobile(self, hour, events):
        rng = self._rng(6, hour)
        upper = self.per_hour.max()*self.activity.max()*(1+max(self.event_cfg["mobile_lift"]))
        n = rng.poisson(self.n*upper)
        h = rng.random(n)
        t = (hour+h)*HOUR
        user = rng.integers(self.n, size=n)
        state, ap = self._activity(hour//24, hour%24+h, user)
        boost, marks = self._effects(t, ap, events)
        keep = self._accept(rng, self.per_hour[state]*self.activity[user]*boost/upper)
        t, user = t[keep], user[keep]
        score = self.weights[state[keep]]
        score[np.arange(len(user)), self.preferred[user]] *= self.people["preferred_service_multiplier"]
        week = hour//168
        f = (t/(7*DAY)-week)[:, None]
        score *= self.drift[week] + f*(self.drift[week+1]-self.drift[week])
        if marks is not None:
            score *= 1+marks[keep]
        cdf = score.cumsum(1)
        draw = rng.random((len(user), 1))*cdf[:, -1:]
        service = self.mobile_services[(draw >= cdf[:, :-1]).sum(1)]
        rows = np.empty(len(user), dtype=ROW)
        rows["seconds"], rows["uid"], rows["ap"], rows["service"] = t, user, ap[keep], service
        return rows

    def _devices(self, hour, events):
        rng = self._rng(7, hour)
        upper = ((1+self.device_amp.max())*max(1, self.weekend.max())*
                 (1+np.max(self.event_cfg["device_lift"])))
        n = rng.poisson(self.device_hz.sum()*HOUR*upper)
        i = rng.choice(len(self.device_hz), n, p=self.device_hz/self.device_hz.sum())
        h = hour+rng.random(n)
        t = h*HOUR
        weekend = np.clip(np.minimum(h%168-120, 168-h%168)/3, 0, 1)
        factor = 1 + self.device_amp[i]*np.cos(2*np.pi*(h-self.peak[i])/24)
        factor *= 1 + (self.weekend[i]-1)*weekend
        boost, _ = self._effects(t, self.device_ap[i], events, self.device_kind[i])
        keep = self._accept(rng, factor*boost/upper)
        i = i[keep]
        rows = np.empty(len(i), dtype=ROW)
        rows["seconds"], rows["uid"] = t[keep], -1-i
        rows["ap"], rows["service"] = self.device_ap[i], self.device_service[i]
        return rows

    def requests(self, step):
        if not 0 <= step < self.steps:
            raise ValueError("Outside city calendar")
        blocks = []
        for h in (2*step, 2*step+1):
            live = [e for e in self.events if e[0] < (h+1)*HOUR and e[0]+e[1] > h*HOUR]
            blocks.extend((self._mobile(h, live), self._devices(h, live)))
        rows = np.concatenate(blocks)
        return rows[np.argsort(rows["seconds"], kind="stable")]
