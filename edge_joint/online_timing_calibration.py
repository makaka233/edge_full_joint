"""Calibrate T from completed physical branches of the current formal training run."""
from copy import deepcopy

import numpy as np
import torch

from edge_joint.paired_layout_timing import fit, install, terms
from edge_joint.system_timing import branch_means

HISTORY_SIZE = 63
REFIT_INTERVAL = 21


def observe(agent, pair, cycle, block_end):
    """Record one two-window pair after its eight-period block and refit on schedule."""
    if pair is None or block_end % 8 or not (8 <= block_end <= 168) or cycle < 0:
        raise ValueError("Online timing calibration requires a measured pair from a complete training block")
    keep, redeploy = (arm["rows"] for arm in pair["arms"])
    means = branch_means(pair, "reward")
    opening = keep[0]["period"]
    if not (block_end - 8 < opening < block_end) or not all(
            [r["period"] for r in rows] == [opening, opening + 1]
            and all(r["active_matrix"] == matrix for r in rows)
            for rows, matrix in ((keep, pair["old_matrix"]), (redeploy, pair["proposed_matrix"]))):
        raise ValueError("Timing fit must use two settled, held windows from the completed block")
    if [(r["requests"], r["trace_sha256"]) for r in keep] != [
            (r["requests"], r["trace_sha256"]) for r in redeploy]:
        raise ValueError("Timing calibration branches received different arrivals")

    obs = torch.as_tensor(pair["obs"], dtype=torch.float64).detach().cpu()
    features = terms(obs).tolist()
    fees = [sum(r["holding_cost"] + r["switch_cost"] for r in rows) / 2 for rows in (keep, redeploy)]
    fee_gain = fees[0] - fees[1]
    switch, old, new = obs[8:11].expm1().tolist()
    if not np.isclose(fee_gain, old - new - switch / 2, rtol=1e-5, atol=1e-7):
        raise ValueError("Timing features disagree with the original physical fees")
    measured = means[1] - means[0]
    if not np.isfinite([*features, measured, fee_gain]).all():
        raise ValueError("Nonfinite observation or physical reward in timing calibration")

    state = getattr(agent, "paired_fit_history", {"seen": 0, "rows": []})
    rows = state["rows"]
    if rows and (cycle, block_end) <= tuple(rows[-1]["block"]):
        raise ValueError("Duplicate or out-of-order timing training block")
    example = dict(block=[cycle, block_end], period=opening, features=features,
                   measured=measured, fee_gain=fee_gain)
    rows = [*rows[-(HISTORY_SIZE - 1):], example]
    seen = state["seen"] + 1
    refit = seen >= HISTORY_SIZE and (seen - HISTORY_SIZE) % REFIT_INTERVAL == 0
    result = dict(seen=seen, retained=len(rows), refit=refit, opening=opening,
                  raw_gain=measured, fee_gain=fee_gain, first_block=rows[0]["block"])
    if refit:
        scales, coefficients = fit(rows)
        install(agent, scales, coefficients)
        result.update(scales=scales.tolist(), coefficients=coefficients.tolist())
    agent.paired_fit_history = {"seen": seen, "rows": rows}
    return result


def restore_history(agent, checkpoint):
    if "paired_fit_history" in checkpoint:
        state = checkpoint["paired_fit_history"]
        if (not isinstance(state["seen"], int) or state["seen"] < 1
                or len(state["rows"]) != min(state["seen"], HISTORY_SIZE)):
            raise ValueError("Incomplete rolling timing calibration state in checkpoint")
        agent.paired_fit_history = deepcopy(state)
    elif hasattr(agent, "paired_fit_history"):
        del agent.paired_fit_history
