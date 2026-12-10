"""P3: opt-in exact-event performance optimization for the original 28-stage kernel.

No skipped arrivals, no queue resets, no approximated reward. Only the repeated
construction of frozen network-geometry observation columns is cached; the
foreground/background resource work, KKT allocation and event sequence remain
in the original event engine. Legacy physics and training paths are untouched.

The optimized observation has an explicit fallback for any configuration not
covered by the validated 24-column current competition context.
"""
from __future__ import annotations
import time
import numpy as np

from .cancellable import CancellablePeriodSimulator
from edge_d._engine.edge_rl.physics import Resource


class EmptyFastResource(Resource):
    """Avoid generator overhead on idle resources; nonempty path is bit-identical."""
    def outstanding(self):
        if not self.jobs:
            return 0.0
        return super().outstanding()


class FastExactPeriodSimulator(CancellablePeriodSimulator):
    """Opt-in current 24-feature observation accelerator; original physics preserved."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for resource in self.resources:
            resource.__class__ = EmptyFastResource
        self._next_cache = {}
        self._static_feature = None
        self._static_signature = None
        self._obs_supported = bool(
            getattr(self.c, 's_next_context', False)
            and self.competition_context
            and not self.system_credit
            and not self.reservation_context
            and not self.structured_context
        )
        if self._obs_supported:
            self._build_static_columns()

    def _build_static_columns(self):
        c = self.c
        w = self.w
        n = c.n
        # This can only be recomputed from the live immutable physical tables.
        a = np.empty((c.k, n, n, 8), dtype=np.float32)
        nodes = w.nodes[:, 0]
        for stage, spec in enumerate(w.stages):
            for source in range(n):
                cols = a[stage, source]
                cols[:, 0] = nodes/20.
                cols[:, 1] = w.hops[source]/10.
                cols[:, 2] = w.path_seconds_per_mbit[source]*spec[1]
                cols[:, 3] = np.arange(n) == source
                cols[:, 4] = spec[0]/2.
                cols[:, 5] = spec[1]/4.
                cols[:, 6] = spec[2]/4.
                cols[:, 7] = stage/max(1,c.k-1)
        self._static_feature = a
        self._static_signature = (c.n,c.k,len(w.directed))

    def change_deployment(self,matrix):
        super().change_deployment(matrix)
        self._next_cache = {}

    def _next_features(self, next_stage):
        if next_stage not in self._next_cache:
            nodes = self.w.nodes[:,0]
            replicas = np.flatnonzero(self.deployment[next_stage])
            # Caller has already ensured every stage retains coverage.
            next_spec = self.w.stages[next_stage]
            comm = self.w.path_seconds_per_mbit[:,replicas]*next_spec[1]
            work = next_spec[0]/nodes[replicas]
            self._next_cache[next_stage] = (
                replicas,
                comm,
                work,
                comm.min(axis=1),
                (comm+work[None,:]).min(axis=1)
            )
        return self._next_cache[next_stage]

    def observation(self,request):
        if not self._obs_supported:
            return super().observation(request)
        tick = time.perf_counter()
        n=self.c.n
        stage = self.c.services[request.arrival.service][request.index]
        src = request.source
        path = self.w.path_incidence[src]
        features=np.empty((n,24), dtype=np.float32)
        static=self._static_feature[stage,src]
        mask=self.deployment[stage].copy()
        counts=np.fromiter((len(res.jobs) for res in self.cpu),dtype=float,count=n)
        remaining=np.fromiter((res.outstanding() for res in self.cpu),dtype=float,count=n)
        link_counts=np.fromiter((len(res.jobs) for res in self.wired),dtype=float,count=len(self.wired))
        path_load=path@link_counts
        # Exactly the same scaling and float32 conversion as the old column_stack.
        features[:,0] = static[:,0]
        features[:,1] = counts/10.
        features[:,2] = remaining/20.
        features[:,3] = static[:,1]
        features[:,4] = path_load/20.
        features[:,5] = static[:,2]
        features[:,6] = static[:,3]
        features[:,7] = mask
        features[:,8:12]=static[:,4:8]
        chain=self.c.services[request.arrival.service]
        next_stage = chain[request.index+1] if request.index+1<len(chain) else None
        if next_stage is not None:
            replicas,comm,work,min_comm,min_full=self._next_features(next_stage)
            features[:,12]=self.deployment[next_stage]
            features[:,13]=min_comm
            features[:,14]=min_full
            features[:,15]=1.0
        else:
            features[:,12:16]=0.0
        caps=self.w.nodes[:,0]
        link_work=np.fromiter((res.outstanding() for res in self.wired),dtype=float,count=len(self.wired))/self.link_capacity
        route_work=path@link_work
        bottleneck=(path*link_work[None,:]).max(axis=1)
        features[:,16]=np.log1p(np.maximum(remaining/caps,0.))
        features[:,17]=np.log1p(np.maximum(self.inflight_cpu/caps,0.))
        features[:,18]=np.log1p(np.maximum(route_work,0.))
        features[:,19]=np.log1p(np.maximum(bottleneck,0.))
        features[:,20]=np.log1p(np.maximum(self.node_pressure,0.))
        features[:,21]=np.log1p(max(float(self.stage_pressure[stage]),0.))
        if next_stage is not None:
            nxt = (comm + (self.w.path_incidence[:,replicas]@link_work)
                   +(remaining[replicas]+self.inflight_cpu[replicas]+self.w.stages[next_stage][0])[None,:]/caps[replicas][None,:]).min(axis=1)
            features[:,22]=np.log1p(np.maximum(nxt,0.))
        else:
            features[:,22]=0.
        features[:,23]=np.log1p(max(self.now-request.arrival.time,0.))
        self.profile['feature_seconds']+=time.perf_counter()-tick
        return features,mask
