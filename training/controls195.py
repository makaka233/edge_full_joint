"""Static diagnostic deployments. No simulator feedback or learned state.

Each addition is one copy of every stage of a business. A copy can span
several hosts on a switch. The grouping is only a placement heuristic:
there is no routing affinity or constraint on the simulator's scheduler.
"""

from itertools import product

import numpy as np


def _copies(chain, nodes, incoming, mode):
    """All allowed placements of one chain copy, including colocation."""
    if mode == "whole":
        group = np.zeros(len(chain), dtype=int)
    elif mode == "free":
        group = np.arange(len(chain))
    elif len(chain) <= 2:
        group = np.zeros(len(chain), dtype=int)
    else:
        # incoming[i] is the payload entering stage i, not its output.
        cut = 1 + int(np.argmin(incoming[chain[1:]]))
        group = (np.arange(len(chain)) >= cut).astype(int)
    hosts = []
    for start in range(0, nodes, 4):
        block = range(start, min(start + 4, nodes))
        hosts.extend(product(block, repeat=int(group[-1]) + 1))
    return np.asarray(hosts, dtype=int)[:, group]


def _contention(load):
    # Extra time in service per second under a processor-sharing proxy.
    # Extend beyond saturation with a finite, increasing diagnostic score.
    # This does not change physical costs or discard overloaded placements.
    return load * load / np.maximum(1.0 - load, 0.01)


def placement(spec, mode, *, exhaust=False):
    """Return a uint8 stage-by-host matrix using only nominal inputs.

    Compare equal traffic shares across chain copies. Estimate unloaded
    seconds from core-seconds and parallelism, plus transmission of decimal
    MB at 10 Gbit/s on a switch. With unknown source locality assume uniform
    ingress switches and a 1 Gbit/s bottleneck for uncovered switches.
    The actual greedy per-stage dispatch and queueing remain in the engine.
    """
    if mode not in {"whole", "flat", "rank", "pair", "free"}:
        raise ValueError(f"unknown diagnostic mode {mode!r}")
    n = int(spec["nodes"])
    chains = [np.asarray(c, dtype=int) for c in spec["chains"]]
    if (n <= 0 or len(chains) != 8 or any(c.ndim != 1 or not len(c) for c in chains)
            or sorted(np.concatenate(chains)) != list(range(22))):
        raise ValueError("expected eight chains partitioning stages 0..21 and positive nodes")

    def read(key, shape, *, positive=False):
        a = np.asarray(spec[key], dtype=float)
        if (a.shape != shape or not np.isfinite(a).all() or (a < 0).any()
                or (positive and (a == 0).any())):
            raise ValueError(f"invalid {key}, expected shape {shape} and valid physical units")
        return a

    ram, ssd = read("ram", (n,)).copy(), read("ssd", (n,)).copy()
    mem, disk = read("memory", (22,)), read("storage", (22,))
    cap = read("capacity", (n,), positive=True)
    par = read("parallelism", (22,), positive=True)
    work = read("work", (22, n), positive=True)
    incoming = read("incoming", (22,))
    rates = read("rates", (8,))
    if mode in {"flat", "rank"}:
        work = np.outer(work.sum(axis=1), work.sum(axis=0)) / work.sum()
    if mode == "flat":
        rates = np.full(8, rates.mean())

    solo = work / np.minimum(par[:, None], cap)
    switches = (n + 3) // 4
    options = []
    for c, rate in zip(chains, rates):
        hosts = _copies(c, n, incoming, mode)
        row = np.arange(len(hosts))[:, None]

        def per_host(values):
            total = np.zeros((len(hosts), n))
            np.add.at(total, (row, hosts), values)
            return total

        m, d = per_host(mem[c]), per_host(disk[c])
        offered = per_host(rate * work[c, hosts]) / cap
        hops = (hosts[:, 1:] != hosts[:, :-1]) @ incoming[c[1:]]
        time = solo[c, hosts].sum(axis=1) + (incoming[c[0]] + hops) * 8 / 10000
        options.append((hosts, m, d, offered, time))

    x = np.zeros((22, n), dtype=np.uint8)
    load = np.zeros(n)
    by_chain = np.zeros((8, n))
    mean = np.zeros(8)
    count = np.zeros(8, dtype=int)
    local = np.zeros((8, switches), dtype=bool)

    def candidates(i):
        hosts, m, d, offered, time = options[i]
        c = chains[i]
        ok = ((m <= ram) & (d <= ssd)).all(axis=1) & ~x[c, hosts].any(axis=1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return None
        k = count[i]
        next_load = (k * by_chain[i] + offered[idx]) / (k + 1)
        projected = load - by_chain[i] + next_load
        next_mean = (k * mean[i] + time[idx]) / (k + 1)
        new_switch = ~local[i, hosts[idx, 0] // 4]
        # The first copy also establishes the base ingress cost. Later
        # copies only save cross-switch time for newly covered switches.
        remote = ((switches if k == 0 else 0) - new_switch.astype(int)) / switches
        ingress = incoming[c[0]] * 8 * (1 / 1000 - 1 / 10000) * remote
        delta = rates[i] * (next_mean - mean[i] + ingress)
        delta += (_contention(projected) - _contention(load)).sum(axis=1)
        best = int(np.argmin(delta))
        return (float(delta[best]), i, idx[best], next_load[best], next_mean[best])

    def add(choice):
        nonlocal ram, ssd, load
        _, i, j, new_load, new_mean = choice
        hosts, m, d, _, _ = options[i]
        h = hosts[j]
        x[chains[i], h] = 1
        ram -= m[j]
        ssd -= d[j]
        local[i, h[0] // 4] = True
        load += new_load - by_chain[i]
        by_chain[i], mean[i] = new_load, new_mean
        count[i] += 1

    # Cover large footprints first. Failure is evidence about this greedy
    # control only, never a certificate that the physical system is infeasible.
    def footprint(i):
        c = chains[i]
        return mem[c].sum() / max(ram.sum(), 1e-12) + disk[c].sum() / max(ssd.sum(), 1e-12)

    for i in sorted(range(8), key=footprint, reverse=True):
        choice = candidates(i)
        if choice is None:
            raise RuntimeError(f"{mode} failed to cover business {i}, stages {chains[i].tolist()}")
        add(choice)
    while True:
        choices = [c for i in range(8) if (c := candidates(i)) is not None]
        if not choices:
            break
        best = min(choices, key=lambda c: c[0])
        if not exhaust and best[0] >= -1e-12:
            break
        add(best)
    return x
