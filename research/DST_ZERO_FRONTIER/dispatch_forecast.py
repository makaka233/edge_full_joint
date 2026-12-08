"""A causal scheduling benchmark with marginal CPU congestion and unloaded downstream cost."""
from contextlib import contextmanager
from math import sqrt
from unittest.mock import patch
import numpy as np

def allocation(work, mode, capacity, reference):
    if mode == "finish_pf":
        weights = [1 / (1 + w / reference) for w in work]
    elif mode == "kkt":
        weights = [sqrt(w) for w in work]
    elif mode == "ps":
        weights = [1.] * len(work)
    else:
        raise ValueError(f"Unsupported CPU discipline: {mode}")
    scale = capacity / sum(weights)
    return [w * scale for w in weights]


def advance(work, rates, elapsed, capacity, mode, reference):
    """Forecast only the visible resident jobs until the candidate reaches the CPU."""
    while work:
        next_event = min(w/r for w, r in zip(work, rates))
        if next_event > elapsed:
            return [w - elapsed*r for w, r in zip(work,rates)], rates
        elapsed -= next_event
        work = [w - next_event*r for w, r in zip(work,rates) if w - next_event*r > 1e-10]
        rates = allocation(work, mode, capacity, reference) if work else []
    return [], []


def finishes(work, rates, capacity, mode, reference):
    """Time until completion for each job with no further arrivals."""
    keep = list(range(len(work)))
    ends = [0.] * len(work)
    now = 0.
    while work:
        delta = min(w/r for w,r in zip(work,rates))
        now += delta
        rem = [w-delta*r for w,r in zip(work,rates)]
        for i, w in zip(keep,rem):
            if w <= 1e-10:
                ends[i] = now
        keep = [i for i,w in zip(keep,rem) if w > 1e-10]
        work = [w for w in rem if w > 1e-10]
        if work:
            rates = allocation(work, mode, capacity, reference)
    return ends


def cpu_finish_and_externality(resource, now, transfer, task, mode, reference, *, externality=True):
    """Estimate the candidate's CPU residence and total delay it adds to resident jobs."""
    capacity = resource.capacity
    if not resource.jobs:
        return task / capacity, 0.
    visible = [(max(0., j.remaining - (now-resource.last)*j.rate), j.rate) for j in resource.jobs.values()]
    jobs = [(w,r) for w,r in visible if w > 1e-10]
    if not jobs:
        return task / capacity, 0.
    work, rates = map(list, zip(*jobs))
    work, rates = advance(work, rates, transfer, capacity, mode, reference)
    if not work:
        return task / capacity, 0.
    with_task = [*work, task]
    end = finishes(with_task, allocation(with_task, mode, capacity, reference), capacity, mode, reference)
    if not externality:
        return end[-1], 0.
    before = finishes(work, rates, capacity, mode, reference)
    return end[-1], sum(new-old for new,old in zip(end[:-1], before))


def cpu_forecast(resource, now, transfer, task, mode, reference, social):
    own, extra = cpu_finish_and_externality(resource, now, transfer, task, mode, reference, externality=social)
    return own + extra


@contextmanager
def forecast_scheduler(learner, social, offered_price=0.):
    from scripts import exp088_run as physics

    current = []
    tails = {}
    capacities = None
    utilization = None
    last_work = None
    update_time = None
    class Observed(physics.ForkableMeasuredSimulator):
        def ready(self, request, previous=None):
            current.append((self, request))
            try:
                return super().ready(request,previous)
            finally:
                current.pop()
    def make(rng, epsilon=0):
        if epsilon != 0:
            raise ValueError("The benchmark uses deterministic dispatch")
        def select(obs, mask):
            nonlocal capacities, utilization, last_work, update_time
            sim, req = current[-1]
            service = req.arrival.service
            chain = sim.c.services[service]
            stage = chain[req.index]
            if not np.array_equal(mask, sim.deployment[stage]):
                raise AssertionError("Scheduler mask differs from installed placement")
            choices = np.flatnonzero(mask)
            if len(choices) == 1 and not offered_price:
                learner.s.actions += 1
                return int(choices[0])
            if capacities is None:
                capacities = np.array([v.capacity for v in sim.cpu])
            if offered_price and (update_time is None or sim.now - update_time >= .4):
                counters = np.array([v.submitted for v in sim.cpu])
                if update_time is None:
                    utilization = np.zeros_like(capacities)
                else:
                    dt = sim.now - update_time
                    decay = np.exp(-dt/6.)
                    offered = (counters-last_work) / (dt*capacities)
                    utilization = decay * utilization + (1-decay) * offered
                update_time, last_work = sim.now, counters
                tails.clear()
            extra = 0. if not offered_price else offered_price * np.minimum(utilization, .75)
            multiplier = np.broadcast_to(1. + extra, capacities.shape)
            key = (service,sim.deployment.tobytes())
            if key not in tails:
                suffix = np.zeros((len(chain), len(mask)))
                for idx in range(len(chain)-2, -1, -1):
                    k = chain[idx+1]
                    w, size = sim.w.stages[k,:2]
                    open_hosts = np.flatnonzero(sim.deployment[k])
                    suffix[idx] = (size*sim.w.path_seconds_per_mbit[:,open_hosts] +
                                   w*multiplier[open_hosts]/capacities[open_hosts] + suffix[idx+1,open_hosts]).min(axis=1)
                tails[key]=suffix
            task, size = sim.w.stages[stage,:2]
            # Estimator uses only current link work, revealed task and committed CPU work.
            transfer = size*sim.w.path_seconds_per_mbit[req.source] + np.expm1(obs[:,18])
            scores = transfer + tails[key][req.index] + (sim.inflight_cpu + task*extra) / capacities
            for node in choices:
                scores[node] += cpu_forecast(sim.cpu[node], sim.now, float(transfer[node]), task,
                                             sim.cpu_allocator,sim.cpu_reference_work,social)
            learner.s.actions += 1
            return int(np.argmin(np.where(mask, scores, np.inf)))
        return select
    with patch.object(physics,'ForkableMeasuredSimulator',Observed),patch.object(learner.s,'scheduler',make):
        yield
