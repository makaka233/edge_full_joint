"""Fixed-size partial-progress state for long-term placement and timing inputs.

One currently active request occupies exactly one operation (wireless, a wired
hop, or a CPU stage). A multi-hop request contributes one active request but may
have already consumed multiple resource operations. Pending link transfers keep
their original destination after a deployment change; the stored stage identity
does not depend on the newly installed replicas.

This is a *fluid request-equivalent* projection, not an exact native cohort
state or a valid source of E2E/P99/Reward.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PartialProgressState:
    time: float
    pending_cpu_by_stage: np.ndarray
    pending_wired_by_stage: np.ndarray
    pending_wireless_by_service: np.ndarray
    cpu_work_by_stage: np.ndarray
    wired_work_by_stage: np.ndarray
    pending_total: float
    completed_total: float
    age_band_counts: np.ndarray | None
    semantics: str = 'approximate_inflight_and_stage_work_no_e2e'


def project_partial_progress(sim, *, with_age_bands=True):
    queue=sim.queue
    cpu_ops=sim.cpu
    cpu_counts=queue[cpu_ops].sum(axis=1)
    cpu_work=(queue[cpu_ops]*sim.work_per_job[cpu_ops]).sum(axis=1)
    link_stage=np.empty(len(sim.link_ops),dtype=np.int64)
    link_ops=np.empty(len(sim.link_ops),dtype=np.int64)
    for i, ((stage,_src,_dst,_hop), op) in enumerate(sim.link_ops.items()):
        link_stage[i]=stage
        link_ops[i]=op
    link_counts=np.bincount(link_stage,weights=queue[link_ops],minlength=sim.stages)
    link_work=np.bincount(link_stage,weights=queue[link_ops]*sim.work_per_job[link_ops],
                         minlength=sim.stages)
    wireless=queue[sim.wireless].sum(axis=1)
    summed=float(cpu_counts.sum()+link_counts.sum()+wireless.sum())
    if abs(summed-queue.sum())>1e-7*max(1.,queue.sum()):
        raise ArithmeticError('Lost request mass while projecting stage progress')
    bands=None
    if with_age_bands and sim.age_ledger is not None and hasattr(sim.age_ledger,'mass'):
        mass=sim.age_ledger.mass
        bands=np.zeros((sim.stages,len(sim.age_ledger.floors)),dtype=float)
        for stage in range(sim.stages):
            bands[stage]+=mass[cpu_ops[stage]].sum(axis=0)
        np.add.at(bands,link_stage,mass[link_ops])
        # Wireless request ages are deliberately separate because they do not
        # belong to a CPU stage until their first stage becomes ready.
    return PartialProgressState(float(sim.time),cpu_counts,link_counts,wireless,
            cpu_work,link_work,summed,float(sim.completed),bands)
