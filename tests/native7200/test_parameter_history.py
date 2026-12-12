"""Synthetic unit checks. No historical weights or physics are needed."""
from hashlib import sha256

import numpy as np
import pytest

from edge_joint.native7200.validation.parameter_history import (
    _counts, _flips, _idle, _leaders, _verified,
)


def test_distinct_service_lengths_and_real_host_indices():
    requests = np.array([(0, 8), (0, 17), (1, 0)], dtype=[("service", "i4"), ("ap","i4")])
    hosts = np.array([[1, 2, 32], [1, 2, 31], [6, 7, 0]], dtype="u1")
    x = np.ones((5, 32), bool)
    chains = [[0, 1, 2], [3, 4]]
    counts, origin = _counts(requests, hosts, x, chains)
    assert counts.sum() == 8 and counts[2,31] == 1 and counts[4,6] == 1
    assert np.array_equal(origin[:2], [[0,1,1,0], [1,0,0,0]])
    x[2,30] = False
    with pytest.raises(ValueError, match="outside"):
        _counts(requests, hosts, x, chains)
    hosts[2,2] = 8
    with pytest.raises(ValueError, match="extra stage"):
        _counts(requests, hosts, x, chains)


def test_idle_excludes_undeployed_and_strict_thresholds():
    x = np.array([[True, True, True, True, True, False]])
    counts = np.array([[0, 1, 2, 10, 187, 0]])
    assert _idle(counts, x) == {"zero":1, "lt1":2, "lt5":3}
    assert _idle(np.stack([counts, counts]), x) == {"zero":2, "lt1":4, "lt5":6}
    with pytest.raises(ValueError, match="Undefined"):
        _idle(counts*0, x)


def test_ties_and_group_boundaries_are_not_moves():
    loads = np.array([[[2,1],[3,3],[0,2]], [[2,0],[2,1],[0,2]]])
    ids = _leaders(loads)
    assert ids.tolist() == [[0,-1,1], [0,0,1]]
    assert _flips(ids) == 1


def test_proof_validation(tmp_path):
    path = tmp_path/"proof.json"
    path.write_bytes(b'{"a":1}')
    proof = sha256(path.read_bytes()).hexdigest()
    assert _verified(path, proof) == {"a": 1}
    path.write_bytes(b'{"a":2}')
    with pytest.raises(ValueError, match="SHA256"):
        _verified(path, proof)
