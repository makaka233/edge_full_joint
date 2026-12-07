import json

import pytest

from edge_joint.paired_runner import training_period_limit


def test_5040_ends_after_nineteen_complete_joint_blocks_of_last_cycle():
    current_gs = 704
    periods = []
    while current_gs < 5040:
        run = training_period_limit(current_gs, 5040)
        periods.append(run)
        current_gs += 2 * run
    assert current_gs == 5040
    assert periods == [168] * 12 + [152]


@pytest.mark.parametrize("current,target", [(704, 704), (704, 703), (704, 719)])
def test_invalid_budget_does_not_split_a_native_episode(current, target):
    with pytest.raises(ValueError, match="complete"):
        training_period_limit(current, target)


def test_formal_5040_receipt_requires_every_native_update_and_scheduled_refit(tmp_path):
    from scripts.train_formal_joint import verify_completed_run

    # Fourteen full timing trajectories and nineteen blocks of the fifteenth.
    d_events = [dict(cycle=c, period=p) for c in range(15) for p in (56, 136)]
    pairs = [dict(fit=dict(seen=n, refit=n >= 63 and n % 21 == 0)) for n in range(1, 314)]
    (tmp_path / "online_deployment.jsonl").write_text("\n".join(map(json.dumps, d_events)))
    timing_file = tmp_path / "online_timing.jsonl"
    timing_file.write_text("\n".join(map(json.dumps, pairs)))
    counts = dict(D=317, S=20288, T=4860)
    receipt = dict(checkpoint_gs=5040, counts=counts)
    assert verify_completed_run(tmp_path, receipt, 5040) == dict(
        deployment_updates=30, timing_pairs=313, timing_refits=12)
    with pytest.raises(ValueError, match="Native gradient updates"):
        verify_completed_run(tmp_path, dict(receipt, counts=dict(counts, S=20224)), 5040)
    pairs[293]["fit"]["refit"] = False
    timing_file.write_text("\n".join(map(json.dumps, pairs)))
    with pytest.raises(ValueError, match="timing pairs or refits"):
        verify_completed_run(tmp_path, receipt, 5040)
