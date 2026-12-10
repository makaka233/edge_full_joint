"""Atomic P4/P7/P8 full macro-boundary checkpoints; no policy/physics shortcuts.

P4 restores a P4-class simulator after the exact physical snapshot. P9 then
reinstates P7's nonphysical stage identity bookkeeping before any new event.
It never invents resource work, queued requests, S credit or terminal rewards.
"""
from __future__ import annotations
from collections import deque
from copy import deepcopy
from dataclasses import fields
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch

from .macro_reference import FullPhysicalMacroRunner, digest
from .p4_runner import BoundedMacroRunner
from .p7_stages import OnlineStageStreamingSimulator, StageTransitionReservoir
from .p7_s_learning import OnlineSUpdate
from .p6_joint import ContinuousJointPhysicalRollout, SettledPhysicalCredit
from .p8_learning import OnlineDTCredit

SCHEMA = 'p9-exact-continuous-dst-1'


def _p7_export(sim):
    if not isinstance(sim, OnlineStageStreamingSimulator):
        return None
    if sim._timeout_recording or sim.stage_reservoir.entries or sim.stage_reservoir.count:
        raise RuntimeError('Cannot checkpoint before real-stage samples have been trained/drained')
    sim.assert_stage_openings()
    versions = [[int(rid), int(stage), int(v), int(clock)]
                for (rid, stage), (v, clock) in sorted(sim._stage_versions.items())]
    return dict(schema='p7-dispatch-boundary-1', capacity=sim.stage_reservoir.capacity,
                state=deepcopy(sim.stage_reservoir.rng.bit_generator.state),
                versions=versions, total_stages_observed=sim.total_stages_observed)


def _p7_import(sim, record):
    if record is None:
        return sim
    if type(sim).__name__ != 'StreamingFastPeriodSimulator':
        raise ValueError('Expected restored P4 physical simulator before P7 attachment')
    if record.get('schema') != 'p7-dispatch-boundary-1':
        raise ValueError('Unknown P7 stage-resume schema')
    if not (0 < int(record['capacity']) <= 1000000):
        raise ValueError('Invalid P7 reservoir capacity')
    # P7 adds no slots and no separate physical jobs; all jobs, queues and event
    # callbacks already belong to the P4-restored object. This conversion must
    # happen before the next physical event is processed.
    sim.__class__ = OnlineStageStreamingSimulator
    sim.stage_reservoir = StageTransitionReservoir(int(record['capacity']), 0)
    sim.stage_reservoir.rng.bit_generator.state = deepcopy(record['state'])
    sim._stage_versions = {}
    for rid, stage, v, clock in record['versions']:
        key = (int(rid), int(stage))
        if key in sim._stage_versions:
            raise ValueError('Duplicate pending stage key in checkpoint')
        sim._stage_versions[key] = (int(v), int(clock))
    sim._timeout_recording = set()
    sim.total_stages_observed = int(record['total_stages_observed'])
    if sim.total_stages_observed < 0:
        raise ValueError('Negative cumulative stage count')
    sim.assert_stage_openings()
    return sim


def _physical_bundle(runner, fingerprint):
    if runner.active_writer is not None or runner.failed:
        raise RuntimeError('P9 snapshot requires an idle, valid physical macro boundary')
    stage_state = _p7_export(runner.sim)
    # Bypass only P4's intentional P7-recovery guard; all P4 checksum,
    # physical-resource, demand, request/fee and delayed-score checks stay intact.
    bundle = FullPhysicalMacroRunner.checkpoint(runner, external_fingerprint=fingerprint)
    bundle['payload']['p4_streaming'] = dict(
        schema='p4-bounded-runner-v1', chunk_seconds=runner.sim.stream_chunk_seconds,
        archive_manifest=list(runner.archive_manifest),
        max_retained_requests=runner.max_retained_requests, p99_bins=runner.scores.bins,
        p9_stage_state=stage_state)
    bundle['sha256'] = digest(bundle['payload'])
    return bundle


def _dt_state(learning):
    if learning is None:
        return None
    return dict(configuration=dict(seed=None, sigma=learning.sigma,
                gamma=learning.gamma, t_warmup_periods=learning.t_warmup,
                t_update_interval=learning.t_interval,
                d_update_interval=learning.d_interval,
                t_batch=learning.t_batch,
                t_replay_capacity=learning.t_replay.maxlen,
                max_importance_log_ratio=learning.max_importance_log_ratio,
                t_epsilon_start=learning.t_epsilon_start,
                t_epsilon_end=learning.t_epsilon_end,
                t_epsilon_decay_periods=learning.t_epsilon_decay_periods),
                np_rng_state=deepcopy(learning.np_rng.bit_generator.state),
                torch_rng_state=learning.torch_rng.get_state().clone(),
                t_replay=list(learning.t_replay),
                d_proposals=deepcopy(learning.d_proposals),
                executions=deepcopy(learning.executions),
                rewards=deepcopy(learning.rewards),
                successors=deepcopy(learning.successors),
                t_admitted=set(learning.t_admitted),
                d_last_closed_block=learning.d_last_closed_block,
                d_baseline=learning.d_baseline,
                t_gradients=learning.t_gradients,
                d_gradients=learning.d_gradients,
                d_skipped_stale=learning.d_skipped_stale,
                last_physical_period=learning.last_physical_period,
                next_decision=learning._next_decision,
                last_metrics=deepcopy(learning.last_metrics))


def _restore_dt(learner, state, seed):
    if state is None:
        return None
    cfg = dict(state['configuration'])
    cfg.pop('seed')
    dt = OnlineDTCredit(learner, seed=seed, **cfg)
    dt.np_rng.bit_generator.state = deepcopy(state['np_rng_state'])
    dt.torch_rng.set_state(state['torch_rng_state'])
    dt.t_replay = deque(state['t_replay'], maxlen=dt.t_replay.maxlen)
    for a in ('d_proposals','executions','rewards','successors','t_admitted',
              'd_last_closed_block','d_baseline','t_gradients','d_gradients',
              'd_skipped_stale','last_physical_period','last_metrics'):
        setattr(dt, a, deepcopy(state[a]))
    dt._next_decision = int(state['next_decision'])
    return dt


def create_checkpoint(rollout, path, *, external_fingerprint):
    """Write ONE checkpoint only after physical/optimizer steps have committed."""
    if not hasattr(rollout.learners, 'state') or not hasattr(rollout.learners, 'hashes'):
        raise TypeError('Full P9 checkpoint requires original restorable D/S/T learner')
    runner=rollout.runner
    if not external_fingerprint:
        raise ValueError('Missing exact demand/tape identity')
    p = runner.period
    if rollout.ledger.next_period != p or p <= 0 or runner.failed:
        raise RuntimeError('Learner/physical period mismatch at checkpoint')
    if rollout.s_learning is not None and rollout.s_learning.last_macro != p-1:
        raise RuntimeError('S optimizer not committed at physical boundary')
    if rollout.dt_learning is not None and rollout.dt_learning.last_physical_period != p-1:
        raise RuntimeError('D/T optimizer not committed at physical boundary')
    payload = dict(schema=SCHEMA, period=p, physical=_physical_bundle(runner,external_fingerprint),
       learner_state=rollout.learners.state(),learner_hashes=rollout.learners.hashes(),
       learner_seed=rollout.learners.seed,
       previous=None if rollout.previous is None else np.asarray(rollout.previous).copy(),
       anchor=None if rollout.anchor is None else np.asarray(rollout.anchor).copy(),
       changed=rollout.changed,executed=rollout.executed,
       training_updates=rollout.training_updates,
       ledgers=dict(pending=deepcopy(rollout.ledger.pending),
                    released=set(rollout.ledger.released),next_period=rollout.ledger.next_period),
       s_training=None if rollout.s_learning is None else dict(
                  settings=dict(capacity=rollout.s_learning.replay.capacity,
                                seed=rollout.learners.seed,
                                samples_per_update=rollout.s_learning.samples_per_update,
                                updates_per_macro=rollout.s_learning.updates_per_macro,
                                min_experience=rollout.s_learning.min_experience),
                  state=rollout.s_learning.state()),
       dt_training=_dt_state(rollout.dt_learning))
    path=Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    if tmp.exists():
        raise FileExistsError(tmp)
    try:
        with tmp.open('xb') as f:
            torch.save(payload,f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dict(path=str(path),physical_period=p,
                learner_hashes=payload['learner_hashes'],
                bytes=path.stat().st_size)


def restore_checkpoint(path, learners, env, *, archive_root,
                       external_fingerprint, t_observation=None):
    """Restore old physical state and ALL learning provenance before advancing."""
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema')!=SCHEMA or state.get('learner_seed')!=learners.seed:
        raise ValueError('Wrong P9 checkpoint schema/seed')
    p = int(state['period'])
    if p <= 0 or state['ledgers']['next_period']!=p:
        raise ValueError('Invalid saved macro/credit clock')
    learners.restore(state['learner_state'])
    if learners.hashes()!=state['learner_hashes']:
        raise RuntimeError('Restored learner weights differ from saved hashes')
    rng=np.random.default_rng(0)
    scheduler=learners.s.scheduler(rng,0.)
    runner=BoundedMacroRunner.from_checkpoint(
        state['physical'],env,scheduler,archive_root=archive_root,
        external_fingerprint=external_fingerprint,
        scheduler_identity='P6-frozen-S',environment_identity='P6-full7200-DST')
    p4=state['physical']['payload']['p4_streaming']
    _p7_import(runner.sim,p4.get('p9_stage_state'))
    if runner.period!=p or abs(runner.sim.now-7200.*p)>1e-6:
        raise RuntimeError('Recovered physical period did not match checkpoint')
    bridge=ContinuousJointPhysicalRollout.__new__(ContinuousJointPhysicalRollout)
    bridge.runner,bridge.learners=runner,learners
    from .p6_joint import native_t_observation
    bridge.t_observation=t_observation or native_t_observation
    bridge.ledger=SettledPhysicalCredit()
    bridge.ledger.pending=deepcopy(state['ledgers']['pending'])
    bridge.ledger.released=set(state['ledgers']['released'])
    bridge.ledger.next_period=p
    bridge.previous=None if state['previous'] is None else np.asarray(state['previous']).copy()
    bridge.anchor=None if state['anchor'] is None else np.asarray(state['anchor']).copy()
    bridge.changed=int(state['changed']);bridge.executed=int(state['executed'])
    bridge.training_updates=int(state['training_updates'])
    bridge.s_learning=None
    if state['s_training'] is not None:
        opts=state['s_training']['settings']
        if not isinstance(runner.sim,OnlineStageStreamingSimulator):
            raise ValueError('Missing P7 physical stage state for S learning restore')
        bridge.s_learning=OnlineSUpdate(learners.s,**opts)
        bridge.s_learning.restore(state['s_training']['state'])
        if bridge.s_learning.last_macro!=p-1:
            raise ValueError('Recovered S learning clock mismatches physical time')
    bridge.dt_learning=_restore_dt(learners,state['dt_training'],learners.seed)
    if bridge.dt_learning is not None:
        if bridge.dt_learning.last_physical_period!=p-1:
            raise ValueError('Recovered D/T learning clock mismatches physical time')
        if bridge.dt_learning._next_decision!=p:
            raise ValueError('Recovered D/T decision clock mismatches physical time')
    return bridge
