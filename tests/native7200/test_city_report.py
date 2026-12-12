from pathlib import Path

import pytest

from edge_joint.native7200.validation.city_report import contrast
from scripts.native_7200s import command_for


def test_required_net_effect_and_separate_failure_modes():
    ref = dict(gs=29,arrived=50000,penalized_ms=300.,p99_completed_ms=612.,
               reward=-87.,holding=4.,switch=0.,timeouts=0)
    x = dict(ref,penalized_ms=288.,reward=-84.)
    assert contrast(x,ref)["pass_10"] == 1
    assert contrast(dict(x,reward=-86.5),ref)["pass_10"] == 0
    assert contrast(dict(x,reward=-86.5),ref)["pass_1"] == 1
    for change in (dict(penalized_ms=301.), dict(timeouts=1), dict(p99_completed_ms=613.),
                   dict(reward=-87.), dict(p99_completed_ms=None)):
        assert contrast(dict(x,**change),ref)["pass_0"] == 0
    with pytest.raises(ValueError):
        contrast(dict(x,arrived=50001),ref)


def test_review_has_no_physical_side_effects():
    args,_,out=command_for("env-c",["--review","runs/results/check/source",
                                     "--output","runs/results/check/new"])
    assert "edge_joint.native7200.validation.city_report" in args and out.name=="new"
    assert "edge_joint.native7200.validation.city_value" not in args
