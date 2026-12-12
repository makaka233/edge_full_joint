from hashlib import sha256

import pytest

from edge_joint.native7200.validation.prototype_report import actions, check_files, difference


def test_pair_is_signed_and_cost_sensitive():
    control = dict(reward=-31,penalized_ms=250,p99_completed_ms=400,timeouts=0,holding=1,switch=0)
    good = dict(control,reward=-29.8,penalized_ms=245)
    result = difference(good,control)
    assert result["saved_ms"] == 5 and result["positive"]
    assert result["net_ms_per_gs"] == pytest.approx(10)
    for change in (dict(p99_completed_ms=401),dict(timeouts=1),dict(reward=-31.1),dict(penalized_ms=250)):
        assert not difference({**good,**change},control)["positive"]


def test_cut_is_not_the_first_new_gs():
    base = {"whole5": dict(matrix="a")}
    decision = dict(old="a",new="b",applied_after=5,restore_after=9)
    plans = dict(keep=list("a"*12),early=list("b"*12),exchange=list("a"*5+"b"*7),
                 back=list("a"*5+"b"*4+"a"*3))
    actions(plans,base,decision)
    plans["back"][8]="a"
    with pytest.raises(ValueError,match="executed plan"):
        actions(plans,base,decision)


def test_only_missing_local_evidence_is_optional(tmp_path):
    file = tmp_path/"record.json"
    file.write_bytes(b"a")
    seals = {name:sha256(b"a").hexdigest() for name in ("record.json","hosts.npy")}
    assert check_files(tmp_path,seals,["record.json"]) == 1
    with pytest.raises(ValueError,match="Missing seals"):
        check_files(tmp_path,seals,["unexpected"])
    file.write_bytes(b"b")
    with pytest.raises(ValueError,match="Changed evidence"):
        check_files(tmp_path,seals,["record.json"])
