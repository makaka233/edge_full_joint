import importlib.util
from pathlib import Path

import pytest

from scripts import exp125r4_calibrate as calibration
from scripts import exp125r4_joint as study
from scripts import exp125_train as driver


def test_registered_budget_is_closed_and_evaluation_pairs_share_only_test_demand():
    protocol = study.registration({"passed":True}, "fixture", {})
    assert sum(protocol["job_caps"].values()) == 436
    for seed in study.POLICY_SEEDS:
        train = protocol["jobs"][f"train.{seed}"]
        initial = protocol["jobs"][f"eval.{seed}.gs0"]
        trained = protocol["jobs"][f"eval.{seed}.gs168"]
        assert train["steps"] == 168 and initial["steps"] == trained["steps"] == 25
        assert initial["case"] == trained["case"]
        assert initial["case"]["population"] != train["case"]["population"]
        assert initial["case"]["traffic"] != train["case"]["traffic"]


def test_joint_cannot_run_without_new_budget_authorization(monkeypatch,tmp_path):
    monkeypatch.setattr(study,"ROOT",tmp_path)
    protocol = study.registration({"passed":True},"fixture",{})
    with pytest.raises(PermissionError,match="has not been authorized"):
        study.authorize_step(tmp_path,protocol,"train.20350111",True)


def test_contrast_rejects_mismatched_exogenous_stream():
    step = {"trace":["a"],"request_identity":"same",
            "horizons":{str(n):{"reward":0.} for n in calibration.HORIZONS}}
    with pytest.raises(AssertionError):
        calibration.contrasts(step,dict(step,trace=["b"]))


def test_saved_queue_and_all_pending_learning_state_restore(monkeypatch,tmp_path):
    spec = importlib.util.spec_from_file_location("r2_restore_fixture","tests/test_exp125r2_integration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def local_output(patch,name):
        root = Path(tmp_path)/name
        root.mkdir(parents=True)
        patch.setattr(driver,"ROOT",root)
        patch.setattr(driver,"EXPERIMENT","EXP125R4")
        patch.setattr(driver.r,"ROOT",root)
        driver.r.write(root/"physical_budget.json",dict(D=0,S=0,T=0,jobs={},completed_jobs={}))
        return root
    monkeypatch.setattr(module,"output_root",local_output)
    module.test_restore_real_queue_ledger_history_fresh_pending_and_rng(monkeypatch)
