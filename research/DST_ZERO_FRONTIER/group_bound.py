"""Tighten a disjoint CPU-pair certificate using short groups on a shared CPU."""
from heapq import heappop, heappush
from itertools import combinations
import math


def minimum_total_wait(jobs):
    """Relax dispatch and CPU sharing to optimal preemptive shortest-remaining-time service."""
    if len(jobs) < 2:
        return 0.
    jobs = sorted(jobs)
    queue = []
    clock = jobs[0][0]
    completion = 0.
    for start, end, *_ in jobs:
        while queue and clock < start:
            shortest = heappop(queue)
            available = start - clock
            if shortest > available:
                heappush(queue, shortest - available)
                clock = start
            else:
                clock += shortest
                completion += clock
        clock = start
        heappush(queue, end-start)
    while queue:
        clock += heappop(queue)
        completion += clock
    return max(0., completion - sum(job[1] for job in jobs))


def group_penalty(jobs):
    """Each job either pays its bypass gap or consumes its full CPU work on this host."""
    best = minimum_total_wait(jobs)
    for count in range(1, len(jobs)+1):
        for removed in combinations(range(len(jobs)), count):
            bypass = sum(jobs[idx][2] for idx in removed)
            if bypass < best:
                retained = [job for idx, job in enumerate(jobs) if idx not in removed]
                best = min(best, bypass + minimum_total_wait(retained))
    return max(0., best - 1e-8)


def tighten(by_host, pairs):
    """Retain the existing bound and apply only strictly improving disjoint replacements."""
    selected = {(i,j): cost for i,j,cost in pairs}
    owner = {i: key for key in selected for i in key}
    candidates = {}
    for jobs in by_host.values():
        ordered = sorted(jobs)
        for end in range(2,len(ordered)):
            # Nearby overlapping intervals supply small tractable CPU subproblems.
            for size in (3,4):
                if end+1 < size:
                    continue
                group = ordered[end+1-size:end+1]
                if group[-1][0] >= max(job[1] for job in group[:-1]):
                    continue
                key = tuple(sorted(job[3] for job in group))
                if len(set(key)) != size:
                    continue
                # A feasible zero-delay relaxation cannot certify extra waiting.
                candidate = minimum_total_wait(group)
                if candidate <= 1e-8:
                    continue
                value = group_penalty(group)
                if value > candidates.get(key, 0.):
                    candidates[key] = value
    def displaced(key):
        return {owner[i] for i in key if i in owner}
    for key, value in sorted(candidates.items(), key=lambda kv: -(
            kv[1]-sum(selected[k] for k in displaced(kv[0])))):
        old_keys = displaced(key)
        if value > sum(selected[k] for k in old_keys) + 1e-9:
            for old in old_keys:
                del selected[old]
                for i in old:
                    del owner[i]
            selected[key] = value
            owner.update((i,key) for i in key)
    # Replace moves may release members of old pairs. Retake every now unused one.
    for i,j,value in pairs:
        if i not in owner and j not in owner:
            selected[(i,j)] = value
            owner[i] = owner[j] = (i,j)
    if math.fsum(selected.values())+1e-7 < math.fsum(v for _,_,v in pairs):
        raise AssertionError('Weakened an existing bound')
    return selected
