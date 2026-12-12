import json

import numpy as np
import pytest

from edge_joint.native7200.validation.prototype_profile import make_profile, work_matrix
from edge_joint.native7200.validation.prototype_city import maps_for, prepare
from edge_joint.native7200.validation.prototype_build import matrices, _edit
from edge_joint.native7200.validation.environment_b_design import fees
from scripts.native_7200s import command_for


def test_task_residual_and_conservation():
    scalar=make_profile()["hardware"]
    base,_=matrices(scalar)
    for key in (2026122301,2026122302):
        spec=make_profile(key)
        hw=spec["hardware"]
        table,cap=matrices(hw)
        labels=np.array(hw["execution_profile"])
        assert (labels.reshape(4,8).sum(1)==4).all()
        np.testing.assert_allclose(cap.sum(1),sum(hw["cpu_CU_s"]),rtol=1e-13)
        assert np.flatnonzero((table!=base).any(1)).tolist()==[4,9,12,15,24]
        speed=spec["operator_speedups"]
        for i,name in spec["protocol"]["residual_operator_by_stage"].items():
            ratio=table[int(i),labels==0].mean()/table[int(i),labels==1].mean()
            assert ratio==pytest.approx(speed[name]/np.prod(list(speed.values()))**.2)
        assert hw["stage_ram_GiB"]==scalar["stage_ram_GiB"]
        assert hw["edges"]==scalar["edges"] and hw["input_Mbit"]==scalar["input_Mbit"]


def test_invalid_costs_and_overlay_are_rejected():
    hw=make_profile()["hardware"]
    with pytest.raises(ValueError):
        work_matrix(hw, {"bad":0}, {0:"bad"}, np.arange(32)%2)
    hw["work_by_host_CU"][0][0]=np.nan
    with pytest.raises(ValueError):
        matrices(hw)
    with pytest.raises(ValueError):
        _edit("a a",[("a","b",1)])


def test_pinned_and_uneven_constraints_on_actual_tables(tmp_path):
    cases=prepare(tmp_path)
    for label,(spec,maps) in cases.items():
        hw=spec["hardware"]
        x,y=maps["whole5"],maps["uneven"]
        assert all((x[chain]==x[chain[0]]).all() for chain in hw["services"])
        assert x.sum()==y.sum()==140 and (y.sum(1)!=5).any()
        assert fees(x,x,hw)==fees(y,y,hw)
        assert (maps["split5"].sum(1)==5).all()
        assert json.loads((tmp_path/label/"scenario.json").read_text())==spec


def test_cli_isolated():
    a,_,out=command_for("env-d",["--preflight","--output","runs/results/example"])
    assert "edge_joint.native7200.validation.prototype_city" in a
    assert out.name=="example"
    with pytest.raises(ValueError):
        command_for("env-d",["--output","runs/results/a"],build_dir="elsewhere")
