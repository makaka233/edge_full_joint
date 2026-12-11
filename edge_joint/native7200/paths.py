"""Repository-owned locations, independent of the process working directory."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[1]
CONFIG = PROJECT / 'configs' / 'native7200'
NATIVE = PACKAGE / 'native'
RESULTS = PROJECT / 'runs' / 'results'
TESTS = PROJECT / 'tests' / 'native7200'
FIXTURES = PROJECT / 'tests' / 'fixtures' / 'native7200'
