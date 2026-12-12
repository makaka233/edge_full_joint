import numpy as np
import pytest

from edge_joint.native7200 import environment_b as env
from edge_joint.native7200.paths import FIXTURES
from scripts.native_7200s import command_for


def test_fixed_across_demand_keys(monkeypatch):
    monkeypatch.setattr(env,"COMPILER",env.SPEC)
    spec,hw,_,first=env.profile(20261113)
    other=env.profile(20261117)[-1]
    assert "resource_keys" not in spec and "jitter" not in spec
    assert first["hardware_sha256"]==other["hardware_sha256"]
    assert first["hardware_id"]==other["hardware_id"]==2026121201
    assert first["demand_key"]!=other["demand_key"]
    assert env.capacity(hw).shape==(168,)
    assert len(hw["edges"])==52 and first["capacity_scope"]=="fixed_all_runs"
    assert len(set(hw["cpu_CU_s"]))>1
    with pytest.raises(ValueError,match="demand"):
        env.profile(42)


def test_no_repair_or_coercion():
    hw=env.read(env.SPEC)["hardware"]
    x=np.array(env.read(FIXTURES/"environment_b_layout.json"),float)
    assert np.array_equal(env.layout(x,hw),x)
    for invalid in (np.zeros_like(x),np.ones_like(x),x*.5,x[:-1],x*2):
        with pytest.raises(ValueError):
            env.layout(invalid,hw)


def test_checkpoint_identity_and_integrity(tmp_path):
    case={"hardware_sha256":"abc","demand_key":20261113}
    for f in ("engine.chk","cohort.npz"):
        (tmp_path/f).write_bytes(b"fixture")
    env.dump(tmp_path/"checkpoint.json",dict(identity=case,
        files={p.name:env.digest(p) for p in tmp_path.iterdir()}))
    assert env.check_resume(tmp_path,case)["identity"]==case
    for change in (dict(hardware_sha256="def"),dict(demand_key=20261117)):
        with pytest.raises(ValueError,match="same hardware"):
            env.check_resume(tmp_path,case|change)
    (tmp_path/"engine.chk").write_bytes(b"changed")
    with pytest.raises(ValueError,match="changed"):
        env.check_resume(tmp_path,case)


def test_entry_is_separate_from_previous_runtime():
    args=["--steps","1","--output","runs/results/trial/check"]
    command,_,_=command_for("env-b",args)
    assert "edge_joint.native7200.environment_b" in command
    with pytest.raises(ValueError):
        command_for("env-b",args,build_dir=FIXTURES)
