"""Frozen source-reference imports are test fixtures, never runtime policies."""
import sys
from edge_joint.native7200.paths import FIXTURES
sys.path.insert(0, str(FIXTURES))
