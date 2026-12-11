"""Compatibility path only; current implementation lives in the core package.

Historical source and checkpoints must use their original Git identity.
Pre-consolidation source is recoverable at dfc62bfc9aa5112c3a460d3a1faef49582043aed.
"""
from pathlib import Path as _Path
import sys as _sys

_PROJECT = _Path(__file__).resolve().parents[4]
_sys.path.insert(0, str(_PROJECT))

from edge_d.native7200 import DirectMatrix39, can_complete, decode_scores_original
from edge_s.native7200 import RealStageS24, StrictS
from edge_joint.native7200.timing import Timing74, DSample, StrictP8
