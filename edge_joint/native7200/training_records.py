"""Arrival-owned training accounts and stable CSV output schemas.

No simulator advance, demand generation, or optimizer update belongs here.
The caller decides when a cohort is settled, including the final deadline tail.
Frozen fixed-layout evaluation has a different cost contract; it does not use
this training settlement function.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .deployment_resources import holding_cost, switch_cost


def replay_from_storage(storage, dtype, count):
    """Reconstruct the original structured array before StrictS.__setstate__.

    This file deliberately has no native library dependency, so CPU-only
    checkpoint inspection still works without a simulator installation.
    """
    import numpy as np
    raw = storage.numpy()
    if (raw.ndim != 1 or raw.dtype != np.uint8 or not raw.flags.c_contiguous
            or dtype.hasobject or dtype.itemsize <= 0 or count < 0
            or raw.nbytes != count * dtype.itemsize):
        raise ValueError('Invalid packed replay storage')
    return raw.view(dtype)


ENGINEERING_COLUMNS = (
    'gs', 'arrival_mode', 'advance_chunk_seconds', 'physical_s', 'arrivals',
    'active_users', 'pending_credits', 'active_requests', 'S_updates',
    'D_updates', 'T_updates', 'heap_size', 'ring_capacity',
    'queued_arrival_records', 'events', 'stale_events', 'rss_max_kib',
    'conservation_error', 'capacity_error',
)
REWARD_COLUMNS = (
    'gs', 'action', 'reward_raw', 'e2e_penalized_ms', 'arrived', 'completed',
    'timed_out', 'replicas', 'reward_source',
)


def settled_record(period, deployment, cohort):
    """Compute one factual arrival cohort using the original arithmetic order.

    ``deployment`` is the layout pair saved at that cohort's arrival period,
    not the latest layout when its last request finishes. Pending cohorts must
    remain in the caller's open-period map and must not reach this function.
    """
    score = -(10 * cohort['mean_penalized_s']
              + holding_cost(deployment['layout'])
              + switch_cost(deployment['old'], deployment['layout']))
    return dict(
        gs=period,
        reward_raw=score,
        e2e_penalized_ms=cohort['mean_penalized_s'] * 1000,
        arrived=cohort['arrived'],
        completed=cohort['completed'],
        timed_out=cohort['timed_out'],
        action=deployment['action'],
        replicas=int(deployment['layout'].sum()),
        reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD',
    )


def settle_period(period, deployment, cohort, learner, history):
    """Admit factual credit before recording it, as in the original driver."""
    row = settled_record(period, deployment, cohort)
    learner.settle(period, deployment['action'], row['reward_raw'])
    history.append(row)


def write_engineering(folder, seed, history):
    """One physical chronology row per GS; never a Reward or agent input."""
    path = Path(folder) / f'seed{seed}_engineering.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ENGINEERING_COLUMNS)
        writer.writeheader()
        writer.writerows(history)


def write_reward_history(folder, seed, history, steps):
    """Keep original chronological ordering and final exactly-once check."""
    history.sort(key=lambda row: row['gs'])
    if [row['gs'] for row in history] != list(range(steps)):
        raise RuntimeError('Missing/duplicate original GS credit')
    path = Path(folder) / f'seed{seed}_raw.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, REWARD_COLUMNS)
        writer.writeheader()
        writer.writerows(history)
