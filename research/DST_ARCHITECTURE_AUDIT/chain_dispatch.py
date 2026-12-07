"""MECTF dispatch plus a causal, unloaded continuation on the current layout."""
import numpy as np

from research.DST_ARCHITECTURE_AUDIT.mectf import estimates


class ChainContinuation:
    def __init__(self):
        self.layout = None
        self.tables = {}
        self.route_time = None

    def scores(self, state, mask, sim, request):
        # A running request may span a redeployment. Invalidate on actual matrix contents.
        key = sim.deployment.tobytes()
        if key != self.layout:
            self.tables.clear()
            self.layout = key
        if self.route_time is None:
            self.route_time = np.array([
                [sum(1. / state.link_capacity[k] for k in route) for route in row]
                for row in sim.w.routes
            ])
        service = request.arrival.service
        if service not in self.tables:
            stages = sim.c.services[service]
            remaining = np.zeros((len(stages), len(mask)))
            rates = np.asarray(state.cpu_capacity)
            for i in range(len(stages) - 2, -1, -1):
                nxt = stages[i + 1]
                work, payload = sim.w.stages[nxt, :2]
                legal = np.flatnonzero(sim.deployment[nxt])
                remaining[i] = (payload * self.route_time[:, legal] + work / rates[legal]
                                + remaining[i + 1, legal]).min(axis=1)
            self.tables[service] = remaining
        tail = self.tables[service][request.index]
        return [(row[0], row[-1] + tail[row[0]]) for row in estimates(state, mask)]
