"""Environment D. Preserve city activity, change only the fixed device clocks."""
import json

import numpy as np

from ..paths import CONFIG
from .city_demand import CityDemand, HOUR, ROW


SPEC = CONFIG / "city_d_demand.json"


class PrototypeDemand(CityDemand):
    """Periodic reports in integrated activity time with bounded clock jitter."""

    def __init__(self, spec, key):
        super().__init__(spec, key)
        cfg = json.loads(SPEC.read_text(encoding="utf8"))
        self.dt = cfg["rate_sample_seconds"]
        self.jitter = cfg["jitter_cycles"]
        if (cfg["schema"] != "city-device-phase-v1" or not isinstance(self.dt, int)
                or self.dt <= 0 or HOUR % self.dt or not 0 <= self.jitter < .5):
            raise ValueError("Invalid device clock parameters")
        self.stream = cfg["clock_stream"]
        self.phase = self._clock_rng(0).random(len(self.device_ap))
        # A common intensity curve within a district and device type. Phases
        # and jitter remain independent, including at colocated devices.
        _, self.first, group = np.unique(
            np.column_stack((self.device_ap//8, self.device_kind)), axis=0,
            return_index=True, return_inverse=True)
        self.group = group.ravel()
        self.grid = np.arange(0, HOUR+1, self.dt, dtype=float)
        self._starts = [np.zeros(len(self.first))]

    def _clock_rng(self, stream):
        return np.random.Generator(np.random.PCG64([self.key, self.stream, stream]))

    def _integrate(self, hour, events):
        """Completed cycles since the hour began. Only left-edge rates accrue."""
        i = self.first
        t = self.grid[:-1] + hour*HOUR
        h = t[:, None]/HOUR
        weekend = np.clip(np.minimum(h%168-120, 168-h%168)/3, 0, 1)
        rate = 1 + self.device_amp[i]*np.cos(2*np.pi*(h-self.peak[i])/24)
        rate *= 1 + (self.weekend[i]-1)*weekend
        if events:
            k = np.tile(i, len(t))
            boost, _ = self._effects(np.repeat(t, len(i)), self.device_ap[k],
                                     events, self.device_kind[k])
            rate *= boost.reshape(rate.shape)
        increments = self.dt*self.device_hz[i]*rate
        if not np.all(increments > 0):
            raise ValueError("Device clocks must be strictly increasing")
        return np.vstack((np.zeros(len(i)), increments.cumsum(axis=0)))

    def _clock(self, hour, events):
        # Lazy history: random access requires only past calendar integrals,
        # not historical arrivals, queue or placement replay.
        while len(self._starts) <= hour:
            h = len(self._starts)-1
            prior = [e for e in self.events if e[0] < (h+1)*HOUR and e[0]+e[1] > h*HOUR]
            self._starts.append(self._starts[-1]+self._integrate(h, prior)[-1])
        return self._starts[hour]+self._integrate(hour, events)

    def _ticks(self, device, first, last):
        """Same draw for each absolute ordinal, including jitter crossing an hour."""
        if first < -1:
            raise ValueError("Invalid clock ordinal")
        rng = self._clock_rng(1+device)
        # f64 random draws use exactly one PCG64 word each. Reserve word zero
        # for ordinal -1, whose positive jitter can put it after midnight.
        rng.bit_generator.advance(first+1)
        jitter = (2*rng.random(last-first)-1)*self.jitter
        return np.arange(first, last)+self.phase[device]+jitter

    def _devices(self, hour, events):
        clock = self._clock(hour, events)
        blocks = []
        for device, group in enumerate(self.group):
            curve = clock[:, group]
            low, high = curve[0], curve[-1]
            ticks = self._ticks(device, int(low)-1, int(high)+2)
            ticks = ticks[(low <= ticks) & (ticks < high)]
            rows = np.empty(len(ticks), dtype=ROW)
            rows["seconds"] = hour*HOUR+np.interp(ticks, curve, self.grid)
            rows["uid"] = -1-device
            rows["ap"] = self.device_ap[device]
            rows["service"] = self.device_service[device]
            blocks.append(rows)
        return np.concatenate(blocks)
