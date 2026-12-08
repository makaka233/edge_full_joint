"""Physically install and hold a proposed layout for the registered training intervention."""

import numpy as np

from edge_joint.adaptive_training import matrix_hex
from scripts import exp088_run as physics


def settle_layout(learner, case, candidate, period, layout, expected_raw, *, include_health=False):
    from .experiment import HOLD, opening

    env, sim, ctx, model, obs, prefix = opening(learner, case, candidate, period)
    if matrix_hex(obs["candidate"]) != expected_raw:
        raise AssertionError("Matched opening produced a different native proposal")
    rows = []
    previous = None
    for offset in range(HOLD):
        p = period + offset
        if offset:
            obs = physics.observation(env, sim, ctx, p, case, model)
        else:
            obs["candidate"] = layout
        sim, row, current = physics.step(env, sim, ctx, p, case, model, obs,
                                          int(offset == 0), finalize=offset == HOLD - 1)
        if previous is not None:
            physics.settle(env, rows[-1], previous)
        if row["active_matrix"] != matrix_hex(layout):
            raise AssertionError("Training arm did not install and hold its registered layout")
        previous = current
        rows.append(row)
    result = dict(matrix=matrix_hex(layout), reward=float(np.mean([r["reward_raw"] for r in rows])),
                holding=[r["holding_cost"] for r in rows], switching=[r["switch_cost"] for r in rows],
                prefix=prefix, trace=[r["trace_sha256"] for r in rows],
                requests=[r["requests"] for r in rows],
                rewards_by_period=[r["reward_raw"] for r in rows],
                penalized_ms=[1000*r["e2e_penalized"] for r in rows])
    if include_health:
        result["censored"] = [int(r["censored"]) for r in rows]
        result["dropped"] = [int(r["drops"]) for r in rows]
        result["backlog_out"] = [int(r["backlog_out"]) for r in rows]
        result["terminal_backlog"] = int(sim.active_requests)
    return result
