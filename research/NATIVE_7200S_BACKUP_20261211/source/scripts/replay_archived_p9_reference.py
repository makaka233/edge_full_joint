"""Compatibility path only; current implementation lives in the core package.

Historical source and checkpoints must use their original Git identity.
Pre-consolidation source is recoverable at dfc62bfc9aa5112c3a460d3a1faef49582043aed.
"""
from pathlib import Path as _Path
import sys as _sys

_PROJECT = _Path(__file__).resolve().parents[4]
_sys.path.insert(0, str(_PROJECT))

if __name__ == '__main__':
    import os as _os
    import runpy as _runpy
    _os.chdir(_PROJECT)
    _runpy.run_module('edge_joint.native7200.validation.replay_archived_p9_reference', run_name='__main__')
else:
    from importlib import import_module as _import_module
    _implementation = _import_module('edge_joint.native7200.validation.replay_archived_p9_reference')
    globals().update({name: value for name, value in vars(_implementation).items()
                      if name not in {'__name__', '__loader__', '__package__', '__spec__', '__file__'}})
    _sys.modules[__name__] = _implementation
