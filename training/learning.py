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
    measured = all("service_area" in s for r in rows for s in r["steps"])
    local = service_advantages(rows, horizon, repeats) if objective == "area" and measured else None
    if local is not None:
        np.testing.assert_allclose(local.sum(2), diff, rtol=1e-6, atol=1e-6)
    optimizer.zero_grad(set_to_none=True)
    error = 0.
    for j, (ids, tape) in enumerate(records):
        logp = tape.replay(model)
        order = tape.replay_order(model)
        np.testing.assert_allclose(order.detach().numpy(), tape.order_lp, atol=1e-6)
        error = max(error, float(np.max(np.abs(logp.detach().numpy()-tape.old))))
        if not np.isfinite(error) or error > 2e-4 or not torch.isfinite(logp).all():
            raise ArithmeticError("inconsistent training probabilities")
        paired = np.asarray(ids) >= 0
        total = diff[ids, j]*paired
        signal = total[tape.batch]
        if local is not None:
            # Retain the network-wide signal for interference between services.
            service = model.service.numpy()[tape.stage]
            signal += 4*local[ids, j][tape.batch, service]*paired[tape.batch]
        coeff = torch.tensor(signal, dtype=logp.dtype)
        global_signal = torch.as_tensor(total, dtype=order.dtype)
        ((coeff @ logp + global_signal @ order)/len(rows)).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if norm > 0:
        optimizer.step()
    return dict(objective=objective, grad=float(norm), updated=bool(norm > 0),
                replay_error=error, active_signals=int(np.count_nonzero(diff)),
                complete_history=sum(s.valid == 24 for _, t in records for s in t.states))


def update_block(model, optimizer, logs, keys, records, start, repeats):
    """Train once on the current two periods. No cached actions or old parameters."""
    span = len(records)
    indices = records[0][0]
    remap = {}
    rows = []
    for i in indices:
        base = i - i % repeats
        if not all(other in indices for other in range(base, base+repeats)):
            continue
        remap[i] = len(rows)
        steps = logs[i][start:start+span]
        previous = logs[i][start-1]["risk"]["area"] if start else 0.
        failed = bool(steps[-1]["risk"]["reason"])
        values = [dict(risk=dict(area=s["risk"]["area"]-previous),
                       service_area=s["service_area"]) for s in steps if "service_area" in s]
        if not failed and len(values) != span:
            values = [dict(risk=dict(area=s["risk"]["area"]-previous)) for s in steps]
        rows.append(dict(seed=keys[i][0], failed=failed, status="risk" if failed else "window",
                         seconds=steps[-1]["report"]["time"]-start*7200, steps=values))
    if not rows:
        return dict(updated=False, objective="no_pair", complete_history=0)
    # Retain unpaired lanes for simulation only. They have zero score coefficient.
    tapes = [([remap.get(i, -1) for i in ids], tape) for ids, tape in records]
    return update(model, optimizer, rows, tapes, span, repeats)
