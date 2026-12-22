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


def service_advantages(rows, horizon, repeats):
    """Auxiliary credit from residence measured per service, interval by interval."""
    area = np.asarray([[s["service_area"] for s in row["steps"]] for row in rows])
    future = np.cumsum(area[:, ::-1], axis=1)[:, ::-1]/(NOMINAL*horizon)
    grouped = future.reshape(-1, repeats, horizon, 8)
    return ((grouped-grouped.mean(1, keepdims=True))*repeats/(repeats-1)).reshape(future.shape)


def update(model, optimizer, rows, records, horizon, repeats):
    objective, diff = advantages(rows, horizon, repeats)
    local = service_advantages(rows, horizon, repeats) if objective == "area" else None
    if local is not None:
        np.testing.assert_allclose(local.sum(2), diff, rtol=1e-6, atol=1e-6)
    optimizer.zero_grad(set_to_none=True)
    error = 0.
    for j, (ids, tape) in enumerate(records):
        logp = tape.replay(model)
        error = max(error, float(np.max(np.abs(logp.detach().numpy()-tape.old))))
        if not np.isfinite(error) or error > 2e-4 or not torch.isfinite(logp).all():
            raise ArithmeticError("inconsistent training probabilities")
        signal = diff[ids, j][tape.batch]
        if local is not None:
            # Retain the network-wide signal for interference between services.
            service = model.service.numpy()[tape.stage]
            signal += 4*local[ids, j][tape.batch, service]
        coeff = torch.tensor(signal, dtype=logp.dtype)
        ((coeff @ logp)/len(rows)).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if norm > 0:
        optimizer.step()
    return dict(objective=objective, grad=float(norm), updated=bool(norm > 0),
                replay_error=error, active_signals=int(np.count_nonzero(diff)),
                complete_history=sum(s.valid == 24 for _, t in records for s in t.states))
