"""Regression checks for frozen H3 output interventions. No training files."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simulation.catalog192 import AP, B, M
from training import collapse192 as c


@pytest.mark.parametrize("mode", ["mean_b", "mean_c", "mean_bc"])
@pytest.mark.parametrize("n", [20, 37])
def test_means_use_every_cell_in_this_state_but_not_stop(mode, n):
    size = M*n
    def actor(z):
        v = torch.arange(size+1, dtype=torch.double) + z[0,0,0]
        v[-1] = -12345
        return v, v[:,None] + torch.arange(11)

    wrapper = c.MeanActor(actor, mode)
    for value in (0., 5.):
        z = torch.full((M, n, 18), value)
        pair = wrapper(z)
        for j,(before,after) in enumerate(zip(actor(z), pair)):
            assert torch.equal(before[-1], after[-1])
            expected = before[:-1]
            if (j==0 and mode!="mean_c") or (j==1 and mode!="mean_b"):
                expected = expected.mean(0).expand_as(expected)
            assert torch.equal(after[:-1], expected)


def test_forecast_preserves_each_batch_and_service_total():
    rate = torch.arange(2*AP*B, dtype=torch.float).reshape(2, AP, B) * .023
    wrapper = c.FlatForecast(lambda h,l: rate)
    out = wrapper(torch.zeros((2,1,AP,B)), torch.ones(2))
    assert torch.equal(out.sum(1), rate.double().sum(1))
    assert torch.equal(out, out[:, :1].expand_as(out))
    assert not torch.equal(rate[0], rate[1])


def test_reference_checks_every_array_and_physical_time():
    expected = {k: np.ones(2) for k in c.KEYS}
    row = dict(actor_s=1., engine_s=1., wall_s=2., elapsed_physical=86501.)
    episode = SimpleNamespace(row=dict(row, wall_s=3.), tape=expected.copy())
    episode.tape["pulls"] = [1., 1.]
    def verify():
        buf = BytesIO()
        np.savez_compressed(buf, **expected)
        buf.seek(0)
        c.check_reference(episode, (row, buf))
    verify()
    episode.row["elapsed_physical"] += 1
    with pytest.raises(ValueError, match="elapsed_physical"):
        verify()
    episode.row = row.copy()
    for k in c.KEYS:
        episode.tape[k] = expected[k].astype("float32")
        with pytest.raises(ValueError, match="base tape"):
            verify()
        episode.tape[k] = expected[k]


def test_contrast_uses_request_weights_and_includes_failed_systems():
    def item(i, n, delay, peak, drain):
        return c.point(dict(index=i, steps=12, requests=n, total=delay*n, delay=delay,
                            backlog=peak, elapsed_physical=86400+drain))
    base = [item(1, 100, 2., 20, 0), item(2, 10, 2., 5, 0)]
    other = [item(1, 100, 1., 20, 0), item(2, 10, 102., 10001, 901)]
    assert not item(3, 1, 2., 10000, 900)["unstable"]
    assert item(4, 1, 2., 10, 901)["unstable"]
    report = c.summary([dict(base=x, mean_b=y, mean_c=y, mean_bc=y, flat_ap=x)
                        for x,y in zip(base,other)])
    comp = report["contrasts"]["mean_b"]
    assert comp["all"]["weighted_delta_s"]["value"] == pytest.approx(900/110)
    assert comp["all"]["base_wins"] == 1
    assert comp["all"]["severe_risk_delta"]["value"] == .5
    assert comp["jointly_stable"]["cases"] == comp["strict"]["cases"] == 1
    assert comp["strict"]["weighted_delta_s"]["paired95"] is None
    with pytest.raises(ValueError, match="unpaired"):
        c.contrast(base, other[::-1])
    assert c.contrast([], [])["cases"] == 0
