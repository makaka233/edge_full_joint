"""Exact global extension test. Only the Boolean subproblem forgets identities."""
import numpy as np

from .feasibility import Feasibility

ROWS, HOSTS = 22, 32
END = ROWS * HOSTS


class GlobalMask:
    def __init__(self, catalog, frame):
        self.check = Feasibility(frame[32:96].reshape(2, HOSTS).T, catalog.stages[:, 6:])
        self.capacity = np.asarray(self.check.capacities)
        self.needs = np.asarray(self.check.needs)
        self.kind = np.asarray(self.check.kind)

    def __call__(self, x):
        room = self.capacity - x.T @ self.needs
        if room.min() < 0:
            raise ValueError("overdrawn prefix")
        fit = ((self.needs[:, 0, None] <= room[:, 0]) &
               (self.needs[:, 1, None] <= room[:, 1]))
        allowed = fit & (x == 0)
        missing = ~x.any(1)
        if not missing.any():
            return allowed, True
        # Sufficient certificate: lose any single host to this move. Assign
        # the remaining uncovered stages to distinct hosts, scarcest first.
        counts = np.sort(fit[missing].sum(1))
        if np.all(counts > np.arange(1, len(counts) + 1)):
            return allowed, False

        types = np.bincount(self.kind[missing], minlength=len(self.check.types))
        nodes = list(map(tuple, room.tolist()))
        # Identical resource classes with the same missing flag have the
        # same completion test. Reuse that result only within this prefix.
        results = {}
        for m, v in zip(*np.nonzero(allowed)):
            key = (self.kind[m], missing[m], nodes[v])
            if key not in results:
                after = types.copy()
                after[self.kind[m]] -= int(missing[m])
                left = nodes.copy()
                left[v] = tuple((room[v] - self.needs[m]).tolist())
                results[key] = self.check.suffix(tuple(sorted(left)), tuple(after.tolist()))
            allowed[m, v] = results[key]
        if not allowed.any():
            raise RuntimeError("no feasible extension")
        return allowed, False

    def unpack(self, actions):
        x = np.zeros((ROWS, HOSTS), np.uint8)
        states, masks, stops = [], [], []
        if not len(actions) or actions[-1] != END:
            raise ValueError("unterminated graph")
        for j, a in enumerate(actions):
            mask, stop = self(x)
            states.append(x.copy())
            masks.append(mask)
            stops.append(stop)
            if a == END:
                if not stop or j != len(actions)-1:
                    raise ValueError("illegal stop")
            elif 0 <= a < END and mask.flat[a]:
                x.flat[a] = 1
            else:
                raise ValueError("illegal placement edge")
        self.check.validate(x)
        return np.stack(states), np.stack(masks), np.asarray(stops)
