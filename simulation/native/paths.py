"""Repository-owned locations, independent of the process working directory."""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parent
CONFIG = PROJECT / 'configs'
CONTRACT = PACKAGE / 'native' / 'contract.json'
NATIVE = PACKAGE / 'native'
RESULTS = PROJECT / 'runs' / 'results'
TESTS = PROJECT / 'tests' / 'native7200'
FIXTURES = PROJECT / 'tests' / 'fixtures' / 'native7200'


def build_directory() -> Path:
    configured = os.environ.get("FAST_NATIVE_BUILD_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return RESULTS / 'ENV_REGIONAL_20261213' / 'build'


def library_path() -> Path:
    return build_directory() / ("fast_exact.dll" if os.name == "nt" else "libfast_exact.so")


def executable_path() -> Path:
    return build_directory() / ("native_exact.exe" if os.name == "nt" else "native_exact")
