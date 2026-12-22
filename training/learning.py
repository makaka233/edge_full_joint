"""Paired, on-policy REINFORCE. A fresh mini-batch is used exactly once."""
import numpy as np
import torch

from training.deployment_feedback import NOMINAL


def advantages(rows, horizon, repeats):
    """Positive means larger loss. A trajectory never pays past residence twice."""
    if repeats < 2 or len(rows) % repeats or any(r["status"] not in ("window", "risk") for r in rows):
        raise ValueError("incomplete training group")
    loss = np.zeros((len(rows), horizon))
    risk = any(r["failed"] for r in rows)
    for i, r in enumerate(rows):
        if r["seed"] != rows[i-i%repeats]["seed"]:
            raise ValueError("unpaired rollouts")
        if risk:
            # Restricted time lost after a risk stop, zero on full trajectories.
            # No imputed latency after an engine stop.
            if r["failed"]:
                loss[i, :] = 1 - r["seconds"]/(7200*horizon)
        else:
            areas = np.array([s["risk"]["area"] for s in r["steps"]])
            if len(areas) != horizon:
                raise ValueError("censored delay")
            loss[i, :] = (areas[-1]-np.r_[0., areas[:-1]])/(NOMINAL*horizon)
    block = loss.reshape(-1, repeats, horizon)
    difference = (block-block.mean(1, keepdims=True))*repeats/(repeats-1)
    return ("risk" if risk else "area"), difference.reshape(loss.shape)


def update(model, optimizer, rows, records, horizon, repeats):
    objective, diff = advantages(rows, horizon, repeats)
    optimizer.zero_grad(set_to_none=True)
    error = 0.
    for j, (ids, tape) in enumerate(records):
        logp = tape.replay(model)
        error = max(error, float(np.max(np.abs(logp.detach().numpy()-tape.old))))
        if not np.isfinite(error) or error > 2e-4 or not torch.isfinite(logp).all():
            raise ArithmeticError("inconsistent training probabilities")
        coeff = torch.tensor(diff[ids, j][tape.batch], dtype=logp.dtype)
        ((coeff @ logp)/len(rows)).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if norm > 0:
        optimizer.step()
    return dict(objective=objective, grad=float(norm), updated=bool(norm > 0),
                replay_error=error, active_signals=int(np.count_nonzero(diff)),
                complete_history=sum(s.valid == 24 for _, t in records for s in t.states))
