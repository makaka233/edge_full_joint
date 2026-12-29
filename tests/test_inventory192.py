from pathlib import Path
from research.REBUILD192 import ensemble_audit as audit


def test_all_validation_dirs_including_joint_992_1000(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "folder", lambda name: Path(tmp_path) / name)
    complete, v = audit.inventory({}, 1536, None)
    assert not complete and not v["unpaired"]
    dirs = v["pending"]
    assert len(dirs) == len(set(dirs)) == 74
    for k in (0, 24):
        assert f"h6_dev_{k}_1000" in dirs
        assert f"h6_dev_{k}_992" not in dirs
        assert f"h5_dev_{k}_1000" in dirs and f"h5_dev_{k}_992" in dirs
    for variant in ("h5", "h6"):
        assert {s for s in dirs if s.startswith(variant+"_dev_36_")} == {
            f"{variant}_dev_36_{k}" for k in [48, 512, 1000, 1536]}
