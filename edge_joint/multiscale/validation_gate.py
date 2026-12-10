"""Fail-closed comparison of native-state projections with fluid-state work.

This gate concerns REQUEST COUNTS and PHYSICAL RESOURCE WORK only.
It never certifies mean E2E, P99, failures or a training Reward. Approximate
work-mass conservation is not a bound on those quantities. Empirical maxima
reported here are *observed errors*, not distribution-free guarantees.
"""
from dataclasses import dataclass
import math
import numpy as np
from .native_checkpoint import NativeCheckpoint, layout_digest
from .protocol import ValidationError


@dataclass(frozen=True)
class ProjectionError:
    study_id: str
    trajectory_id: str
    time: float
    policy_version: int
    layout_digest: str
    native_active: int
    approximate_active: float
    native_completed: int
    approximate_completed: float
    total_resource_work_error: float
    maximum_resource_work_error: float
    active_request_error: float
    completion_error: float
    max_capacity_normalized_work_seconds: float
    matched_genesis: bool
    exogenous_trace_matched: bool
    method: str = 'paired_projection_comparison_not_e2e'


@dataclass(frozen=True)
class GateDecision:
    accepted_for_workload_diagnostics: bool
    reason: str
    trajectories: int
    max_request_error: float
    max_work_error: float
    e2e_certified: bool = False
    p99_certified: bool = False
    reward_certified: bool = False


def compare_native_projection(fluid, exact: NativeCheckpoint, *,
                              study_id, trajectory_id,
                              same_initial_state: bool,
                              same_exogenous_arrivals: bool,
                              policy_version: int):
    """Compare two continuously *independently* advanced models.

    The `same_initial_state` assertion is limited to cases such as an audited
    initially empty network, never inferred by a queue-length coincidence.
    `same_exogenous_arrivals` requires a separately recorded common trace ID.
    """
    if (not study_id or not trajectory_id or
            abs(float(fluid.time) - exact.time) > 1e-6 or
            fluid.layout is None or layout_digest(fluid.layout) != exact.deployment_digest or
            policy_version != exact.policy_version or
            len(fluid.capacities) != len(exact.resource_work) or
            exact.resource_capacities is None or
            not np.allclose(fluid.capacities,exact.resource_capacities,rtol=0,atol=1e-9)):
        raise ValidationError('Cannot pair different clocks, layouts, resources or policies')
    if not same_initial_state or not same_exogenous_arrivals:
        raise ValidationError('Paired reference must share original state and exogenous trace')
    predicted=fluid.snapshot().work_by_resource
    if predicted.shape != exact.resource_work.shape:
        raise ValidationError('Resource projection has different physical dimensions')
    difference=np.abs(predicted-exact.resource_work)
    normalized=difference/fluid.capacities  # seconds of resource-service work
    if not np.isfinite(difference).all():
        raise ValidationError('Nonfinite projected work')
    return ProjectionError(str(study_id),str(trajectory_id),exact.time,
                           int(policy_version),exact.deployment_digest,
                           int(exact.active_requests),float(fluid.queue.sum()),
                           int(exact.completed_requests),float(fluid.completed),
                           float(difference.sum()),float(difference.max(initial=0.)),
                           abs(float(fluid.queue.sum())-exact.active_requests),
                           abs(float(fluid.completed)-exact.completed_requests),
                           float(normalized.max(initial=0.)),
                           bool(same_initial_state),bool(same_exogenous_arrivals))


class WorkloadErrorGate:
    """Empirical fail-closed screening using independent trajectory IDs.

    Never authorizes D/T training Reward, even if all workload checks pass.
    A true e2e/Reward gate needs independent state-matched native response data.
    """
    def __init__(self, *, min_trajectories=3,
                 max_active_abs=1., max_resource_seconds=1., max_completion_abs=1.):
        if (min_trajectories<2 or any(not math.isfinite(x) or x < 0
                for x in (max_active_abs,max_resource_seconds,max_completion_abs))):
            raise ValueError('Invalid reference acceptance settings')
        self.minimum=int(min_trajectories)
        self.active_threshold=float(max_active_abs)
        self.work_threshold=float(max_resource_seconds)
        self.completion_threshold=float(max_completion_abs)
        self._evidence={}
        self._study=None
        self._policy=None
        self._layout=None

    def add(self, evidence: ProjectionError):
        if not isinstance(evidence,ProjectionError) or not evidence.matched_genesis or not evidence.exogenous_trace_matched:
            raise ValidationError('Projection must originate in a paired physical study')
        key=(evidence.study_id,evidence.policy_version,evidence.layout_digest)
        if self._study is None:
            self._study,self._policy,self._layout=key
        elif key != (self._study,self._policy,self._layout):
            raise ValidationError('Policy/deployment changed; reopen calibration study')
        if evidence.trajectory_id in self._evidence:
            raise ValidationError('Multiple windows from one trajectory are not independent samples')
        self._evidence[evidence.trajectory_id]=evidence

    def decision(self):
        samples=list(self._evidence.values())
        n=len(samples)
        active=max((s.active_request_error for s in samples),default=math.inf)
        work=max((s.max_capacity_normalized_work_seconds for s in samples),default=math.inf)
        completed=max((s.completion_error for s in samples),default=math.inf)
        eligible=n>=self.minimum and active<=self.active_threshold and work<=self.work_threshold and completed<=self.completion_threshold
        if n < self.minimum:
            reason='insufficient independent exact trajectories'
        elif not eligible:
            reason='observed workload/queue mismatch exceeds registered limits'
        else:
            reason='observed workload projection within registered limits; delay and reward remain uncertified'
        return GateDecision(bool(eligible),reason,n,float(active),float(work))

    def authorize_reward(self, *args, **kwargs):
        raise ValidationError('Workload agreement cannot authorize E2E, P99 or D/T Reward')
