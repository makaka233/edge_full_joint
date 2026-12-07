from types import SimpleNamespace

import numpy as np
import torch

from edge_joint import adaptive_training
from research.DST_ZERO_FRONTIER.online import OnlineLocation


def test_decoding_applies_one_position_policy_and_preserves_old_default(monkeypatch):
    raw = np.array([[True,False]])
    new = np.array([[False,True]])
    calls = []
    def fixed_decode(*args, **kwargs):
        return SimpleNamespace(matrix=raw,coverage_fallback=False)
    def locate(env, layout):
        assert layout is raw
        calls.append(1)
        return new
    monkeypatch.setattr(adaptive_training, "decode",fixed_decode)
    cfg = SimpleNamespace(d_actor="global", d_decoder="cpu",location_transform=None)
    assert adaptive_training.decode_placement(cfg, None, np.zeros(8), 5).matrix is raw
    cfg.location_transform = locate
    assert adaptive_training.decode_placement(cfg, None, np.zeros(8), 5).matrix is new
    assert calls == [1]


def test_zero_initialization_and_location_training_state_recovery():
    saved = OnlineLocation()
    matrix = np.array([[True,False],[False,True]])
    assert saved.deploy(None,matrix) is matrix
    with torch.no_grad():
        saved.head.weight.add_(0.25)
    saved.fits=3
    loaded = OnlineLocation()
    loaded.restore(saved.state())
    assert loaded.fits == 3 and loaded.fingerprint() == saved.fingerprint()
