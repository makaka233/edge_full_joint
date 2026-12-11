"""Platform-specific artifact locations; no engine is imported or started."""
from __future__ import annotations

import os
from pathlib import Path
from .paths import RESULTS


def build_directory() -> Path:
    configured = os.environ.get("FAST_NATIVE_BUILD_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return RESULTS / 'NATIVE7200_BUILD'


def library_path() -> Path:
    return build_directory() / ("fast_exact.dll" if os.name == "nt" else "libfast_exact.so")


def executable_path() -> Path:
    return build_directory() / ("native_exact.exe" if os.name == "nt" else "native_exact")
