"""Synthetic histories and ledger payments exercise the single optimizer cut."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from edge_d.urban_graph import observe
from edge_d.urban_temporal import TemporalD
from edge_joint.native7200.validation.urban_dst_timing import TimingQ, choose
from edge_joint.native7200.validation.urban_dst_update import update_batch
from edge_joint.native7200.validation.urban_profile import city_profile


@pytest.fixture(scope="module")
def example():
    hw = city_profile()["hardware"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261113)
        d = TemporalD()
        torch.manual_seed(20272104)
        timing = TimingQ()
    rng = np.random.default_rng(19)
    counts = rng.integers(0, 1000, (9, 32, 10))
    utilization = rng.random((9, 168))
    decisions, candidates, installed, latents, payments = [], [], [], [], []
    generator = torch.Generator().manual_seed(20272103)
    behavior = np.random.default_rng(20272105)
    old, age = None, 0
    with torch.no_grad():
        for t in range(9):
            step = 276+t
            obs = dict(counts=counts[:t], utilization=utilization[:t], old=old)
            mean = d(hw, **obs, step=step)
            draw = observe(hw, **obs).constraints(mean, generator=generator)
            candidate = draw.solution.matrix
            q, p, cmd = None, None, "INITIAL"
            if t:
                q = timing(hw, **obs, candidate=candidate, age=age,
                           step=step, remaining=10-t).tolist()
                take, p = choose(q, .2, behavior)
                cmd = "REDEPLOY" if take else "KEEP"
            current = old if cmd == "KEEP" else candidate
            age = age+1 if np.array_equal(current, old) else 1
            old = current
            decisions.append(dict(t=t, step=step, command=cmd, d_version=0, t_version=0,
                                  s_version=t, age=age, q=q, p_redeploy=p,
                                  mean_sha256=sha256(mean.numpy().tobytes()).hexdigest(),
                                  log_density=draw.log_density.item()))
            candidates.append(candidate)
            installed.append(current)
            latents.append(draw.latent.numpy())
            payments.append(dict(t=t, reward=-t if t else -1.e6, final=False))
    return dict(hw=hw, counts=counts, utilization=utilization, decisions=decisions,
                candidates=np.stack(candidates), installed=np.stack(installed),
                latents=np.stack(latents), payments=payments, d=d, timing=timing)


def _prepare(example):
    x = deepcopy(example)
    x["target"] = deepcopy(x["timing"])
    for key, opt in (("d", "dopt"), ("timing", "topt")):
        x[opt] = torch.optim.Adam(x[key].parameters(), lr=.0003)
    return x


def test_rewards_real_successors_and_parameter_deltas(example):
    x = _prepare(example)
    audit = update_batch(**x)
    assert json.loads(json.dumps(audit, allow_nan=False)) == audit
    assert audit["d"]["samples"] == 8 and audit["t"]["samples"] == 7
    assert audit["d"]["targets"] == [-sum(range(t, 9)) for t in range(1, 9)]
    assert audit["pending_t"] == 8 and audit["rows"][-1]["t_target"] is None
    for t, y in enumerate(audit["t"]["targets"], 1):
        nxt = example["decisions"][t+1]
        p = nxt["p_redeploy"]
        assert y == pytest.approx(-t + np.dot([1-p, p], nxt["q"]))
    for name in ("d", "t"):
        record = audit[name]
        assert record["updates"] == 1 and record["delta_l2"] > 0
        assert record["before_sha256"] != record["after_sha256"]
        assert record["grad_norm"] > 0
    assert audit["target"]["delta_l2"] == 0
    assert all(p.grad is None for p in x["target"].parameters())
    # A restored state must recompute the same samples and gradients.
    assert update_batch(**_prepare(example)) == audit


@pytest.mark.parametrize("tamper", ["d_version", "mean_sha256", "q", "latent", "final"])
def test_misaligned_batch_fails_before_optimizer_step(example, tamper):
    x = _prepare(example)
    if tamper == "latent":
        x["latents"][-1, 1, 0] += 1.
    elif tamper == "final":
        x["payments"][-1]["final"] = True
    else:
        x["decisions"][-1][tamper] = {"d_version": 1, "mean_sha256": "bad",
                                      "q": [1., 1.]}[tamper]
    with pytest.raises(ValueError):
        update_batch(**x)
    assert not x["dopt"].state and not x["topt"].state
