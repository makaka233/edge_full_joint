"""Regression boundaries for the shared CLI and the independent P9 oracle."""
from pathlib import Path

import pytest

import main as entry


def test_compare_does_not_require_native_build(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(entry.subprocess, "call", lambda argv, **kw: calls.append(argv) or 0)
    assert entry.main(["compare", "--build-dir", str(tmp_path)]) == 0
    assert calls[0][-2:] == ["-m", "comparison.run"]
    assert not list(tmp_path.iterdir())


def test_compare_cannot_overwrite_existing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "RESULTS", tmp_path)
    out = tmp_path / "old.json"
    out.write_text("[]")
    with pytest.raises(SystemExit, match="2"):
        entry.main(["compare", "--input", "run.json", "--output", str(out)])
    assert out.read_text() == "[]"


@pytest.mark.parametrize("options", [
    ["--input", "trial.json"], ["--output", "runs/results/test/new.json"],
    ["--input", "trial.json", "--output", "../outside.json"],
])
def test_compare_requires_paired_arguments(options):
    with pytest.raises(ValueError):
        entry.command_for("compare", options)


def test_formal_acceptance_requires_explicit_destination():
    with pytest.raises(ValueError):
        entry.command_for("acceptance", [])
    cmd, env, out = entry.command_for("acceptance", ["--output", "runs/results/check/official"])
    assert cmd[5] == "tests.validation.acceptance"
    assert cmd[cmd.index("--build-dir") + 1] == env["FAST_NATIVE_BUILD_DIR"]
    assert Path(cmd[cmd.index("--output") + 1]) == out


def test_reference_config_is_separate_from_runtime():
    import tests.fixtures.p9_engine
    from edge_d.world import CONFIG_DIR
    from simulation.native.paths import CONFIG, FIXTURES

    assert CONFIG_DIR == FIXTURES / "p9"
    assert {p.name for p in CONFIG.iterdir() if p.is_file()} == {
        "environment.yaml", "services.yaml", "training.yaml", "city.yaml", "city_demand.yaml", "city_regional.yaml",
    }
    for name in ("experiment.json", "world.json"):
        assert (CONFIG_DIR / name).is_file()
        assert not (CONFIG / name).exists()
