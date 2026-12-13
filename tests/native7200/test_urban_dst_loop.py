"""Integration guards with no native advance or learning budget."""
import numpy as np
import pytest
import torch

from edge_joint.native7200.validation.urban_dst_native import enable_collection, weights
from edge_joint.native7200.validation.urban_dst_policy import Policy
from edge_joint.native7200.validation.urban_dst_evidence import _timeout_resources
from edge_joint.native7200.validation.urban_profile import city_profile
from scripts.native_7200s import command_for


def test_launch():
    command, _, _ = command_for("env-d", ["--urban-dst", "--preflight", "--output",
                                         "runs/results/URBAN_DST_LOOP_20261213/dry"])
    assert "--urban-dst" in command
    assert "edge_joint.native7200.validation.prototype_city" in command


def test_private_patch_only(tmp_path):
    kernel = tmp_path/"native_exact.cpp"
    kernel.write_bytes(b"unknown")
    with pytest.raises(ValueError):
        enable_collection(tmp_path)
    assert kernel.read_bytes() == b"unknown"


def test_single_realization():
    hw = city_profile()["hardware"]
    p = Policy()
    t_rng = p.t_rng.bit_generator.state
    assert weights(p.s).shape == (14081,)
    first = p.act(hw, 0)
    assert first["switch"] == 0 and first["q"] is None and p.t_rng.bit_generator.state == t_rng
    assert len(p.candidates) == 1 and np.array_equal(p.installed[0], p.candidates[0])
    with pytest.raises(ValueError):
        p.act(hw, 0)
    with pytest.raises(ValueError):
        p.update(hw)
    assert not p.dopt.state and not p.topt.state
    assert torch.equal(next(p.target.parameters()), next(p.timing.parameters()))


def test_where_expiry_occurred():
    nodes = np.array([[0, 0, 0], [5, 2, 0], [7, 0, 0], [9, 0, 0]])
    ticks = np.zeros((4, 3, 2))
    ticks[1:, 0, 1] = 1.
    assert _timeout_resources(nodes, ticks, np.array([-1.5, -1.5, -1.5, 1.1])) == dict(
        expired_wireless=1, expired_wired=1, expired_cpu=1)
