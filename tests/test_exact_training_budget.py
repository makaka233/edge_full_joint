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
