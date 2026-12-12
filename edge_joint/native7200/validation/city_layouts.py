"""Offline matched deployment controls. No requests, scheduler, training or physics."""
import numpy as np


def resources(hw):
    size = np.column_stack((hw["stage_ram_GiB"], hw["stage_ssd_GiB"]))
    cap = np.column_stack((hw["ram_GiB"], hw["ssd_GiB"])).astype(float)
    return size, cap


def _start(hw, n):
    """Place identical complete services, largest/least flexible first."""
    size, cap = resources(hw)
    cpu, work = np.asarray(hw["cpu_CU_s"]), np.asarray(hw["work_CU"])
    used, load = np.zeros_like(cap), np.zeros(32)
    x = np.zeros((28, 32), bool)

    def priority(chain):
        need = size[chain].sum(0)
        return int((cap >= need).all(1).sum()), -need[0], -need[1], chain[0]

    for chain in sorted(hw["services"], key=priority):
        need = size[chain].sum(0)
        share = work[chain].sum()/n
        hosts = np.flatnonzero((cap-used >= need).all(1))
        if hosts.size < n:
            raise ValueError("Failed to construct a full-service starting point")
        rank = np.argsort((load[hosts]+share)/cpu[hosts], kind="stable")
        nodes = hosts[rank[:n]]
        x[np.ix_(chain, nodes)] = True
        used[nodes] += need
        load[nodes] += share
    return x


def _scores(xs, hw, delay):
    """Estimated disutility under uniform offered load. Only used to rank controls."""
    size, cap = resources(hw)
    cpu = np.asarray(hw["cpu_CU_s"], float)
    inputs = np.asarray(hw["input_Mbit"])
    heads = [s[0] for s in hw["services"]]
    successors = np.array([k for s in hw["services"] for k in s[1:]])
    p = xs*cpu
    p /= p.sum(2, keepdims=True)
    rho = 2*np.einsum("bkj,k->bj", p, hw["work_CU"])/cpu
    compute = (rho + rho**2 + rho**3).sum(1)/20
    access = (p[:, heads] @ delay.mean(0) * inputs[heads]).sum(1)
    # Keep common probability mass at the same node. Transfer only the residual.
    diff = p[:, successors-1] - p[:, successors]
    sent, received = np.maximum(diff, 0), np.maximum(-diff, 0)
    cost = ((sent @ delay)*received).sum(2)
    mass = sent.sum(2)
    relay = (np.divide(cost, mass, out=np.zeros_like(cost), where=mass>0)*inputs[successors]).sum(1)
    holding = .08*(2/32)*((xs.transpose(0, 2, 1) @ size)/cap).sum((1, 2))
    return 10*(compute + (access+relay)/10) + holding


def _groups(hw, label):
    """Full services, independent stages, or the largest internal message per service."""
    group = np.eye(28, dtype=bool)
    for s in hw["services"]:
        if label == "whole":
            group[np.ix_(s, s)] = True
        elif label == "chain":
            i = max(range(1, len(s)), key=lambda j: hw["input_Mbit"][s[j]])
            pair = s[i-1:i+1]
            group[np.ix_(pair, pair)] = True
    return group


def _improve(start, hw, delay, group):
    """Deterministic coordinate descent with alternating relocation and exchange."""
    size, cap = resources(hw)
    x = start.copy()
    for sweep in range(8):
        for k in range(28):
            src, dst = np.where(x[k, :, None] & ~x[k, None, :])
            proposed = np.repeat(x[None], len(src), axis=0)
            i = np.arange(len(src))
            proposed[i, :, src] &= ~group[k]
            proposed[i, :, dst] |= group[k]
            if sweep % 2:
                # One deterministic resident per slot, no additional search.
                choices = x[:, dst].T & ~x[:, src].T
                counts = choices.sum(1)
                idx = (k + sweep//2) % np.maximum(1, counts)
                other = np.argmax(choices.cumsum(1) > idx[:, None], axis=1)
                swap = group[other] & (counts[:, None] > 0)
                proposed[i, :, src] |= swap
                proposed[i, :, dst] &= ~swap
            feasible = ((proposed.transpose(0, 2, 1) @ size) <= cap).all((1, 2))
            batch = np.concatenate((x[None], proposed[feasible]))
            values = _scores(batch, hw, delay)
            best = int(values.argmin())
            if values[best] < values[0]-1e-12:
                x = batch[best].copy()
    return x


def layouts(hw, delay):
    """Same-copy, same aggregate RAM/SSD controls with different co-location rules."""
    if np.shape(delay) != (32, 32) or not np.isfinite(delay).all() or (delay < 0).any():
        raise ValueError("Invalid route-delay matrix")
    result = {}
    size, cap = resources(hw)
    for n in (4, 5):
        start = _start(hw, n)
        for label in (("whole", "split") if n == 4 else ("whole", "split", "chain")):
            group = _groups(hw, label)
            x = _improve(start, hw, delay, group)
            if any(not np.all(x[mask] == x[k]) for k, mask in enumerate(group)):
                raise ValueError("Broken co-location control")
            if ((x.T @ size > cap).any() or not (x.sum(1) == n).all() or not x.flags.c_contiguous):
                raise ValueError("Invalid deployment control: "+label)
            result[label if label == "chain" else label+str(n)] = x
    return result
