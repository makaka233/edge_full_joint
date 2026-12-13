"""Frozen source-reference imports are test fixtures, never runtime policies."""
import sys
from simulation.native.paths import FIXTURES
sys.path.insert(0, str(FIXTURES))
