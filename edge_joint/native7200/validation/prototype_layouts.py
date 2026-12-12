"""Matched controls for City D. No demand lookahead, policy calls or physical search."""
from hashlib import sha256
import json

import numpy as np

from ..paths import RESULTS
from .environment_b_build import routes
from .environment_b_design import legal, resources


WHOLE = RESULTS/"NATIVE7200_ENV_C_20261212/study/day7/20261113/plans.json"
WHOLE_SHA = "b102164c168e91bf975ad1878e65a329d8ffc2bae904c987d37021c58d53f917"


def _timing(hw):
    work = np.asarray(hw["work_by_host_CU"], float)
    if work.shape != (28, 32) or not np.isfinite(work).all() or work.min() <= 0:
        raise ValueError("Invalid per-stage, per-host work table")
    return work / np.asarray(hw["cpu_CU_s"]), routes(hw)[2]


def _idle(x, hw, seconds, delay):
    """Average minimum after uplink, uniform over 32 origins and 10 chains."""
    total = 0.
    for chain in hw["services"]:
        cost = np.zeros(32)
        for k in reversed(chain):
            visit = np.where(x[k], cost + seconds[k], np.inf)
            cost = (delay*hw["input_Mbit"][k] + visit).min(1)
        total += cost.mean()
    return total/len(hw["services"])


def static_layouts(hw):
    records = json.loads(WHOLE.read_text(encoding="utf8"))["whole5"]
    whole = np.unpackbits(np.frombuffer(bytes.fromhex(records[0]), dtype="u1")).reshape(28,32).astype(bool)
    if (len(records) != 12 or len(set(records)) != 1 or sha256(whole).hexdigest() != WHOLE_SHA
            or not legal(whole, hw)):
        raise ValueError("Historical whole5 matrix mismatch")
    seconds, delay = _timing(hw)
    size, _ = resources(hw)
    same = (size[:, None] == size[None, :]).all(2)
    x = whole.copy()
    score = _idle(x, hw, seconds, delay)
    for step in range(8):
        best, choice = np.inf, None
        for a, b in zip(*np.where(same & (x.sum(1)[:,None] > 1))):
            for node in np.flatnonzero(x[a] & ~x[b]):
                y = x.copy()
                y[a,node], y[b,node] = False, True
                if (y.sum(1) == 5).all():
                    continue
                value = _idle(y, hw, seconds, delay)
                if value < best-1e-12:
                    best, choice = value, y
        if choice is None or (step and best >= score-1e-12):
            break
        score, x = best, choice
    if (not legal(x, hw) or x.sum() != whole.sum() or (x.sum(1) == 5).all()
            or not np.array_equal(x.T @ size, whole.T @ size)):
        raise ValueError("Failed to produce matched uneven placement")
    return dict(whole5=whole, uneven=x)


def exchange(hw, base, previous, hosts, busy):
    """Rank one forced, two-way replica exchange using only the last complete observations."""
    seconds, delay = _timing(hw)
    size, cap = resources(hw)
    busy = np.asarray(busy, float)
    if (not legal(base, hw) or hosts.shape != (len(previous), 3) or not len(previous)
            or busy.shape != (32,) or not np.isfinite(busy).all() or busy.min() < -1e-8
            or busy.max() > 1+1e-8):
        raise ValueError("Invalid placement or prior-window evidence")
    counts = np.zeros((28,32), int)
    wire = np.zeros((28,32,32))
    service = np.repeat(np.arange(10), list(map(len, hw["services"])))
    if not np.isin(previous["service"], np.arange(10)).all():
        raise ValueError("Invalid service identifier")
    for sid, chain in enumerate(hw["services"]):
        selected = previous["service"] == sid
        nodes = hosts[selected,:len(chain)].astype(int)-1
        origin = previous["ap"][selected].astype(int)
        if ((origin < 0) | (origin >= 32)).any() or ((nodes < 0) | (nodes >= 32)).any():
            raise ValueError("Expected complete prior requests with valid AP and hosts")
        for j,k in enumerate(chain):
            here = nodes[:,j]
            counts[k] = np.bincount(here, minlength=32)
            inbound = np.bincount(here*32+origin, minlength=1024).reshape(32,32)
            wire[k] = inbound @ delay * hw["input_Mbit"][k]
            if j+1 < len(chain):
                onward = np.bincount(here*32+nodes[:,j+1], minlength=1024).reshape(32,32)
                wire[k] += onward @ delay.T * hw["output_Mbit"][k]
            origin = here
    if counts[~base].any():
        raise ValueError("Prior dispatch outside base placement")

    # Simultaneous swaps can release RAM on a full node. Different services
    # keep incoming and outgoing transfers disjoint for this local estimate.
    k, node = np.where(base)
    i, j = np.triu_indices(len(k), 1)
    a, b, u, v = k[i], k[j], node[i], node[j]
    slack = cap - base.T @ size
    valid = ((service[a] != service[b]) & ~base[a,v] & ~base[b,u]
             & (counts[a,u] + counts[b,v] > 0)
             & (slack[u]+size[a] >= size[b]).all(1)
             & (slack[v]+size[b] >= size[a]).all(1))
    if not valid.any():
        raise ValueError("No feasible exchange with observed activity")
    a,b,u,v = (f[valid] for f in (a,b,u,v))
    def delta(src, dst, old, new):
        resid = np.maximum(0, busy[src] - counts[old,src]*seconds[old,src]/7200)
        load = resid + counts[new,dst]*seconds[new,src]/7200
        cpu = 7200*sum(load**p - busy[src]**p for p in (1,2,3))
        return cpu, wire[old,src,dst]-wire[old,src,src]
    c1, w1 = delta(u,v,a,b)
    c2, w2 = delta(v,u,b,a)
    cost = c1+c2+w1+w2
    t = int(cost.argmin())
    a,b,u,v = (int(f[t]) for f in (a,b,u,v))
    changed = base.copy()
    changed[a,u], changed[a,v] = False, True
    changed[b,v], changed[b,u] = False, True
    if not legal(changed,hw) or (changed != base).sum() != 4:
        raise ValueError("Invalid simultaneous exchange")
    moves = [dict(stage=s, service=int(service[s]), src=m, dst=n, count=int(counts[s,m]),
                  busy=float(busy[m]), old_idle_s=float(seconds[s,m]), new_idle_s=float(seconds[s,n]))
             for s,m,n in ((a,u,v),(b,v,u))]
    return changed, dict(moves=moves, feasible_pairs=len(cost), proxy_cpu_delta_s=float(c1[t]+c2[t]),
                         proxy_wire_delta_s=float(w1[t]+w2[t]), proxy_delta_ms=float(cost[t]*1000/len(previous)))
