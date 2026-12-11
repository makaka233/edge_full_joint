"""Compatibility path only; current implementation lives in the core package.

Historical source and checkpoints must use their original Git identity.
Pre-consolidation source is recoverable at dfc62bfc9aa5112c3a460d3a1faef49582043aed.
"""
from pathlib import Path as _Path
import sys as _sys

_PROJECT = _Path(__file__).resolve().parents[4]
_sys.path.insert(0, str(_PROJECT))

if __name__ == '__main__':
    from scripts.native_7200s import main as _main
    _arguments = _sys.argv[1:]
    _action = 'prepare'
    _arguments = ['--build-dir' if a == '--output-dir' else '--build-dir=' + a.split('=', 1)[1] if a.startswith('--output-dir=') else a for a in _arguments]
    raise SystemExit(_main([_action, *_arguments]))
else:
    from importlib import import_module as _import_module
    _implementation = _import_module('edge_joint.native7200.build_native')
    globals().update({name: value for name, value in vars(_implementation).items()
                      if name not in {'__name__', '__loader__', '__package__', '__spec__', '__file__'}})
    _sys.modules[__name__] = _implementation
