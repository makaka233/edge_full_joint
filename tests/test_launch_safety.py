import pytest

from edge_joint.adaptive_storage import RunFiles, run_lock
from scripts.prepare_joint_inputs import EXPECTED, prepare


@pytest.mark.parametrize("legacy_prefix", [False, True])
def test_busy_run_identifies_its_lock_and_can_be_reopened(tmp_path, legacy_prefix):
    folder = tmp_path / "worker"
    out = RunFiles(folder) if legacy_prefix else folder
    with run_lock(out):
        with pytest.raises(RuntimeError, match="already in use") as error:
            with run_lock(out):
                pytest.fail("A second writer acquired a busy run")
        assert str(out / "run.lock") in str(error.value)
    with run_lock(out):
        assert (out / "run.lock").is_file()


def test_frozen_inputs_preserve_existing_files(tmp_path):
    assert prepare(tmp_path) == len(EXPECTED)
    assert prepare(tmp_path, check_only=True) == 0
    target = tmp_path / "runs" / "results" / "EXP043" / "protocol.json"
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="expected SHA-256"):
        prepare(tmp_path)
    assert target.read_bytes() == b"changed"
