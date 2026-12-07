from copy import deepcopy
import json

import numpy as np
import pytest

from research.DST_PLACEMENT_LEARNING.experiment import (
    assigned_rewards, file_hash, measured_pairs, verify_training_source, write_json, write_rows,
)


def arms():
    return [dict(name=name, matrix=matrix, reward=reward, rewards_by_period=[reward] * 2)
            for name, matrix, reward in (("native", "f0", -3.), ("midpoint", "cc", -1.), ("endpoint", "aa", -2.))]


def test_permutation_keeps_each_opening_distribution_and_pairs_consistent():
    inputs = arms()
    original = deepcopy(inputs)
    assigned = assigned_rewards(inputs, None)
    assert all(assigned[a["name"]] == {"source": a["name"], "value": a["reward"]} for a in inputs)
    rng = np.random.default_rng(46991)
    draws = [assigned_rewards(inputs, rng) for _ in range(12)]
    repeat = np.random.default_rng(46991)
    assert draws == [assigned_rewards(inputs, repeat) for _ in range(12)]
    assert any(draw == assigned for draw in draws) and any(draw != assigned for draw in draws)
    assert inputs == original
    for draw in draws:
        assert sorted(pair["value"] for pair in draw.values()) == sorted(a["reward"] for a in inputs)
        for name in draw:
            assert draw[name]["value"] == assigned[draw[name]["source"]]["value"]


def test_completed_source_provenance_and_reward_corruption(tmp_path):
    src, dest = tmp_path / "factual", tmp_path / "control"
    src.mkdir()
    spec = dict(checkpoint_sha256="abc", model=dict(training_gs=2048, seed=17),
                schedule=[dict(case={"id": "train"}, period=2)], hold=2)
    write_json(src / "registration.json", spec)
    record = dict(**spec["schedule"][0], hold=2, arms=arms())
    context = src / "context_00.json"
    write_json(context, record)
    measured = [dict(case="train", period=2, left=l["name"], right=r["name"], left_reward=l["reward"],
                     right_reward=r["reward"]) for l,r in measured_pairs(record)]
    write_rows(src / "pairs.jsonl", measured)
    (src / "head.pt").write_bytes(b"weights for unit test")
    receipt = dict(checkpoint_sha256="abc", seed=17, training_gs=2048, contexts=1, training_pairs=3,
                   head_sha256=file_hash(src / "head.pt"), context_sha256=[file_hash(context)])
    write_json(src / "complete.json", receipt)
    assert verify_training_source(src, dest, spec) == [file_hash(context)]
    for invalid in (src, src / "descendant", tmp_path):
        with pytest.raises(ValueError, match="disjoint"):
            verify_training_source(src, invalid, spec)
    with pytest.raises(ValueError, match="checkpoint or schedule"):
        verify_training_source(src, dest, {**spec, "checkpoint_sha256": "different"})
    corrupt = json.loads(context.read_text())
    corrupt["arms"][1]["reward"] -= .5
    write_json(context, corrupt)
    with pytest.raises(ValueError, match="physical rewards"):
        verify_training_source(src, dest, spec)
    corrupt["arms"][1]["rewards_by_period"] = [corrupt["arms"][1]["reward"]]*2
    write_json(context, corrupt)
    with pytest.raises(ValueError, match="differ from the original"):
        verify_training_source(src, dest, spec)
