from copy import deepcopy

import numpy as np
import pytest

from edge_joint.native7200.validation.city_e import (CASES, HARDWARE, change_interfaces,
                                                      controls, make_profile, reference)
from scripts.native_7200s import command_for


def test_middle_only_and_serialized_bytes():
    spec,_=reference()
    hw=make_profile(HARDWARE[0])["hardware"]
    old=deepcopy(hw)
    ledger=change_interfaces(hw,spec)
    assert len(ledger)==18 and sum(r["new_Mbit"]!=r["old_Mbit"] for r in ledger)==9
    assert ledger[1]["packed_bytes"]==32+4*2100*3*85*2
    for r in ledger:
        assert r["new_Mbit"] == hw["input_Mbit"][r["dst"]] == hw["output_Mbit"][r["src"]]
        assert r["new_Mbit"] == pytest.approx(r["packed_bytes"]*8e-6)
        hw["input_Mbit"][r["dst"]]=hw["output_Mbit"][r["src"]]=r["old_Mbit"]
    assert old==hw


@pytest.mark.parametrize("change",[{"after":0},{"after":3},{"dtype":"int8"},{"shape":[0,10]}])
def test_refuse_unregistered_edges(change):
    spec,_=reference()
    spec["interfaces"][0].update(change)
    with pytest.raises(ValueError):
        change_interfaces(make_profile(HARDWARE[0])["hardware"],spec)


def test_frozen_d_calendars():
    spec,refs=reference()
    for h in HARDWARE:
        hw=make_profile(h)["hardware"]
        change_interfaces(hw,spec)
        for _,k in CASES:
            plans,_=controls(h,k,hw,refs)
            assert len(plans)==6
            assert np.array_equal(plans["exchange"][:5],plans["keep"][:5])
            assert np.array_equal(plans["exchange"][5:],plans["early"][5:])
            assert np.array_equal(plans["back"][9:],plans["keep"][9:])
            assert np.all(plans["keep"].sum((1,2))==140)


def test_prototype_command():
    cmd,_,_=command_for("env-e",["--probe","--output","runs/results/test"])
    assert "edge_joint.native7200.validation.city_e" in cmd
    with pytest.raises(ValueError):
        command_for("env-e",["--probe","--output","runs/results/test"],build_dir="elsewhere")
