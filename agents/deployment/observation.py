"""Translate the REBUILD03 boundary observation to Agent-D network inputs."""
from typing import NamedTuple

import numpy as np
import torch


class Inputs(NamedTuple):
    history: torch.Tensor  # 24 rates, optional 24 in-flight means, 24 valid flags
    old: torch.Tensor      # [node, stage]
    work: torch.Tensor     # [node, has_layout + current and inbound CPU seconds]
    link: torch.Tensor     # [edge, 1]


def encode(raw, valid):
    if raw.shape not in ((7016,), (13160,)) or not 0 <= valid <= 24:
        raise ValueError("invalid observation")
    recent = raw[:6144].reshape(24, 32, 8)
    previous = raw[6144:6848].reshape(22, 32)
    has_layout = bool(valid)
    if not np.isnan(recent[valid:]).all() or not np.isfinite(recent[:valid]).all():
        raise ValueError("invalid history padding")
    work = raw[6848:7016]
    if (recent[:valid] < 0).any() or not np.isfinite(work).all() or (work < 0).any():
        raise ValueError("invalid rate or residual")
    if has_layout and not np.isin(previous, (0, 1)).all():
        raise ValueError("invalid previous layout")
    if not has_layout and not np.isnan(previous).all():
        raise ValueError("expected empty initial layout")
    extended = raw.size == 13160
    history = np.zeros((32, 8, 72 if extended else 48), dtype=np.float32)
    history[:, :, 24-valid:24] = np.log1p(recent[:valid][::-1].transpose(1, 2, 0))
    if extended:
        active = raw[7016:].reshape(24, 32, 8)
        if (not np.isnan(active[valid:]).all() or not np.isfinite(active[:valid]).all()
                or (active[:valid] < 0).any()):
            raise ValueError("invalid in-flight history")
        history[:, :, 48-valid:48] = np.log1p(active[:valid][::-1].transpose(1, 2, 0))
    history[:, :, history.shape[2]-valid:] = 1
    old = previous.T if has_layout else np.zeros((32, 22))
    # Compress seconds without using future observations for normalization.
    work = np.column_stack((np.full(32, has_layout), np.log1p(raw[6848:6912].reshape(2, 32).T)))
    link = np.log1p(raw[6912:7016, None])
    return Inputs(*(torch.as_tensor(x, dtype=torch.float32) for x in (history, old, work, link)))
