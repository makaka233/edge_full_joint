"""Static configuration audit: real sources and isolated corruption checks."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest

from simulation.native import configuration as audit_module
from simulation.native.paths import PROJECT


@pytest.fixture
def source_copy(tmp_path):
    for name in audit_module.FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / name, target)
    return tmp_path


def failed_names(root):
    report = audit_module.audit(root)
    assert report["status"] == "FAIL"
    return {c["name"] for c in report["checks"] if c["status"] == "FAIL"}


def test_current_sources_pass_without_loading_native():
    report = audit_module.audit(PROJECT)
    assert report["status"] == "PASS", report["checks"]
    rounding = next(c for c in report["checks"] if c["name"] == "output_known_rounding")
    assert rounding["details"]["comparison"] == "exact"
    assert rounding["details"]["cpp_minus_python_hex"] == {}


@pytest.mark.parametrize("key", ["cpu", "work", "input"])
def test_physical_parameter_drift_fails(source_copy, key):
    path = source_copy / ("configs/environment.yaml" if key == "cpu" else "configs/services.yaml")
    data = json.loads(path.read_text())
    data[key][0] += 0.001
    path.write_text(json.dumps(data))
    assert "physical_" + key in failed_names(source_copy)


def test_topology_drift_fails(source_copy):
    path = source_copy / "configs/environment.yaml"
    data = json.loads(path.read_text())
    data["edges"][0][1] = 2
    path.write_text(json.dumps(data))
    assert "route_topology" in failed_names(source_copy)


def test_service_order_drift_fails(source_copy):
    path = source_copy / "configs/services.yaml"
    data = json.loads(path.read_text())
    data["services"][0] = [1, 0, 2]
    path.write_text(json.dumps(data))
    assert "service_mapping" in failed_names(source_copy)


@pytest.mark.parametrize("relative,before,after,expected", [
    ("simulation/native/scenario.hpp", "0.00031999999999999997", "0.0003200000000000001", "output_known_rounding"),
    ("simulation/topology.py", "[ss]*8e-6", "[ss]*9e-6", "output_known_rounding"),
    ("configs/environment.yaml", '"macro_seconds": 7200', '"macro_seconds": 24', "physical_time_sources"),
    ("simulation/native/native_exact.cpp", "j.remaining/CPU_REFERENCE_WORK", "j.remaining*CPU_REFERENCE_WORK", "physical_time_sources"),
    ("configs/environment.yaml", "until_completion", "cancel", "physical_time_sources"),
    ("training/trainer.py", "r.complete_cohorts", "r.advance", "physical_time_sources"),
    ("configs/environment.yaml", '"ap_mbps": 300', '"ap_mbps": 100', "wireless_source"),
    ("configs/training.yaml", '"delay_weight": 10', '"delay_weight": 11', "storage_cost_and_reward"),
    ("simulation/native/native_exact.cpp", "resources[136+i].cap=300.", "resources[136+i].cap=100.", "wireless_source"),
])
def test_source_drift_fails(source_copy, relative, before, after, expected):
    path = source_copy / relative
    original = path.read_text(encoding="utf-8")
    assert before in original
    path.write_text(original.replace(before, after, 1), encoding="utf-8")
    assert expected in failed_names(source_copy)


def test_missing_source_is_explicit_failure(source_copy):
    (source_copy / "configs/environment.yaml").unlink()
    assert "read:configs/environment.yaml" in failed_names(source_copy)


def test_cli_stdout_is_read_only_and_stdlib_only(tmp_path):
    # -S excludes site-packages: this must work without NumPy, Torch or a DLL.
    result = subprocess.run([sys.executable, "-B", "-S", "-m", "simulation.native.configuration"],
                            cwd=PROJECT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "PASS"
    assert list(tmp_path.iterdir()) == []


def test_cli_output_never_overwrites_existing_file(tmp_path):
    target = tmp_path / "receipt.json"
    target.write_text("existing evidence", encoding="utf-8")
    result = subprocess.run([sys.executable, "-B", "-S", "-m", "simulation.native.configuration", "--output", str(target)],
                            cwd=PROJECT, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert target.read_text(encoding="utf-8") == "existing evidence"


def test_optimized_python_does_not_disable_validation(source_copy):
    path = source_copy / "configs/environment.yaml"
    data = json.loads(path.read_text())
    data["cpu"][0] += 1
    path.write_text(json.dumps(data))
    code = ("import json,sys; "
            "from simulation.native import configuration as m; "
            "print(json.dumps(m.audit(sys.argv[1])))")
    result = subprocess.run([sys.executable, "-B", "-S", "-O", "-c", code, str(source_copy)],
                            cwd=PROJECT, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["status"] == "FAIL"
