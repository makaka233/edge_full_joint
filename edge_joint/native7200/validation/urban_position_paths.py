"""Offline finite counterfactuals, separate from D and from actual S dispatch."""
from hashlib import sha256

import numpy as np

from edge_d.graph_action import DELTA
from .environment_b_build import routes
from .environment_b_design import resources
from .environment_b_pair import require
from .urban_position_moves import neighbors


MODES = 'CNJU'
TOL_MS = 1e-9


def chain_times(matrices, chain, compute, links, mode):
    """Minimum isolated seconds by layout and AP, over all deployed chains."""
    require(mode in MODES, 'Unknown position score')
    n = compute.shape[1]
    future = np.zeros((len(matrices), n))
    for stage in reversed(chain):
        cost = future if mode == 'N' else future + compute[stage]
        cost = np.where(matrices[:, stage], cost, np.inf)
        if mode == 'C':
            future = cost.min(1, keepdims=True)
        else:
            future = (links[stage] + cost[:, None, :]).min(2)
    return np.broadcast_to(future, (len(matrices), n))


class Paths:
    def __init__(self, hw, counts):
        self.resources = resources(hw)
        self.compute = np.array(hw['work_by_host_CU']) / np.array(hw['cpu_CU_s'])
        self.links = np.array(hw['input_Mbit'])[:, None, None] * routes(hw)[2]
        self.chains = hw['services']
        require(counts.shape == (self.compute.shape[1], len(self.chains))
                and (counts >= 0).all() and counts.sum() > 0, 'History dimensions')
        self.mass = counts / counts.sum()

    def score(self, xs, mode):
        mass = np.full_like(self.mass, 1/self.mass.size) if mode == 'U' else self.mass
        value = np.zeros(len(xs))
        for sid, chain in enumerate(self.chains):
            # Many moves leave this entire service unchanged. Charge it once per layout.
            signature = np.ascontiguousarray(np.packbits(xs[:, chain], axis=2).reshape(len(xs), -1))
            _, ix, lookup = np.unique(signature.view(f'V{signature.shape[1]}').ravel(),
                                      return_index=True, return_inverse=True)
            chunks = [chain_times(xs[ix[k:k+512]], chain, self.compute, self.links, mode)
                      for k in range(0, len(ix), 512)]
            value += (np.concatenate(chunks) @ mass[:, sid])[lookup.ravel()]
        require(np.isfinite(value).all(), 'Unreachable service')
        return value * 1000

    def search(self, first, mode):
        current, trace = first, []
        for _ in range(2):
            xs = neighbors(current, *self.resources)
            costs = self.score(xs, mode)
            idx, tied = winner(xs, costs)
            chosen = xs[idx].copy()
            trace.append(dict(neighborhood=len(xs), tied=tied, selected=idx,
                              alternatives_sha256=sha256(np.packbits(xs)).hexdigest(),
                              start_ms=float(costs[0]), end_ms=float(costs[idx]),
                              strictly_better=int((costs < costs[0]-TOL_MS).sum()),
                              removed=np.argwhere(current & ~chosen).tolist(),
                              added=np.argwhere(chosen & ~current).tolist(),
                              matrix_sha256=sha256(chosen).hexdigest()))
            current = chosen
            del xs
            if idx == 0:
                break
        return current, trace


def winner(xs, costs):
    """xs starts with the incumbent. Remaining entries are in packed byte order."""
    tied = np.flatnonzero(costs <= np.min(costs)+TOL_MS)
    if tied[0] == 0:
        return 0, len(tied)
    changes = np.concatenate([np.count_nonzero(xs[tied[i:i+4096]] ^ xs[0], axis=(1, 2))
                              for i in range(0, len(tied), 4096)])
    return int(tied[changes.argmin()]), len(tied)


def score_difference(original, candidate, latent):
    """Components of original minus alternative in the original D objective."""
    dx = original.astype(int)-candidate.astype(int)
    require(not dx.sum(1).any(), 'Stage replica counts changed')
    k = np.rint(latent / DELTA).astype(np.int64)
    gap = int((k*dx).sum())
    require(gap >= 0, 'Found a score above the registered Q optimum')
    # Constant and row terms cancel. Column and centered interaction remain.
    col = float(k.mean(0) @ dx.sum(0))
    return dict(replaced=int((dx > 0).sum()), q_gap_units=gap, q_gap=gap*DELTA,
                host_component=col*DELTA, interaction_component=(gap-col)*DELTA)
