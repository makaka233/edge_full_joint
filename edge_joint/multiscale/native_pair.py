"""An independently advanced exact-vs-fluid *reference*, beginning from cold.

This is a forward error study, NOT a converter from arbitrary nonempty fluid
queues to exact native requests. Both models begin with empty state, receive
exactly the same **recorded** arrivals per window and advance on the same real
clock. The fluid distributes each window's arrivals uniformly; this is a
known approximation even when total arrival counts match.

Independent trajectories, not adjacent windows, are samples for a calibration
gate. The live exact engine preserves the entire native event heap and must be
run only for deliberately short reference horizons (explicit request cap).
"""
from dataclasses import dataclass
import hashlib
import struct
import numpy as np
from .native_checkpoint import capture_native_checkpoint, layout_digest
from .native_continuous import advance_native_reference
from .validation_gate import compare_native_projection
from .protocol import ValidationError


@dataclass(frozen=True)
class PairedWindow:
    study_id: str
    trajectory_id: str
    arrival_digest: str
    exact: object
    approximate: dict
    error: object
    output_source: str = 'cold_genesis_independently_advanced_forward_error'


def arrival_digest(arrivals):
    h=hashlib.sha256()
    for a in arrivals:
        h.update(struct.pack('>dqqq',float(a.time),int(a.user),int(a.access),int(a.service)))
    return h.hexdigest()


class PairedNativeFluidReference:
    def __init__(self, exact_sim, fluid, *, study_id, trajectory_id, policy_version):
        if not study_id or not trajectory_id or fluid.layout is None:
            raise ValidationError('Paired reference requires study, trajectory and layout')
        initial=capture_native_checkpoint(exact_sim)
        if (initial.active_requests or fluid.queue.sum()>1e-10 or
                abs(initial.time-fluid.time)>1e-7 or
                layout_digest(fluid.layout)!=initial.deployment_digest or
                len(initial.resource_work)!=len(fluid.capacities) or
                not np.array_equal(initial.resource_capacities,fluid.capacities) or
                policy_version!=initial.policy_version):
            raise ValidationError('Reference does not share exact zero-backlog genesis')
        self.exact=exact_sim
        self.fluid=fluid
        self.study_id=str(study_id)
        self.trajectory_id=str(trajectory_id)
        self.policy_version=int(policy_version)
        self.windows=[]

    def advance(self, arrivals, *, end: float, dt=1., max_requests=250_000):
        # Check all identity fields before changing either state. No user-provided
        # "matched" bool is accepted; the genesis and common arrival list are
        # established by this object's construction and its own event ledger.
        if (self.exact.version!=self.policy_version or
                layout_digest(self.exact.deployment)!=layout_digest(self.fluid.layout) or
                abs(self.exact.now-self.fluid.time)>1e-7):
            raise ValidationError('Reference policy, layout or clocks changed')
        arrivals=list(arrivals)
        digest=arrival_digest(arrivals)
        seconds=float(end-self.exact.now)
        if seconds<=0:
            raise ValidationError('Nonpositive paired window')
        rates=np.zeros((self.fluid.nodes,len(self.fluid.services)),dtype=float)
        for a in arrivals:
            if (not 0<=a.access<self.fluid.nodes or
                    not 0<=a.service<len(self.fluid.services)):
                raise ValidationError('Unknown service/access in paired exogenous flow')
            rates[a.access,a.service]+=1. / seconds
        native=advance_native_reference(self.exact,arrivals,end=end,
                                        maximum_active=max_requests)
        approx=self.fluid.advance(seconds,rates,dt=dt)
        error=compare_native_projection(self.fluid,native.checkpoint,
                 study_id=self.study_id,trajectory_id=self.trajectory_id,
                 same_initial_state=True,same_exogenous_arrivals=True,
                 policy_version=self.policy_version)
        row=PairedWindow(self.study_id,self.trajectory_id,digest,native,approx,error)
        self.windows.append(row)
        return row
