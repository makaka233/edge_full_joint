import pytest
import torch

from research.DST_PLACEMENT_LEARNING.experiment import file_hash, write_json
from research.DST_PLACEMENT_LEARNING.on_policy_check import checked_refit


def test_second_measurement_checks_physical_parent_and_source_contexts(tmp_path):
    first, second, output = [tmp_path / n for n in ("first", "second", "simulation")]
    first.mkdir()
    second.mkdir()
    (first / "head.pt").write_bytes(b"first head fixture")
    ancestor = file_hash(first / "head.pt")
    ident = dict(seed=13, training_gs=2048, hashes={"D": "native"})
    schedule = [dict(case={"id": "train"}, period=1)]
    reg = dict(version=2, **{k:ident[k] for k in ("seed", "training_gs")}, original_hashes=ident["hashes"],
               schedule=schedule, context_sha256=["context"], checkpoint_sha256="checkpoint", parent_head_sha256=ancestor)
    write_json(second / "registration.json", reg)
    payload = dict(version=1, fit_round=2, model_seed=13, training_gs=2048,
                   checkpoint_sha256="checkpoint", parent_head_sha256=ancestor,
                   training_registration_sha256=file_hash(second / "registration.json"))
    torch.save(payload, second / "head.pt")
    receipt = dict(seed=13, training_gs=2048, checkpoint_sha256="checkpoint", parent_head_sha256=ancestor,
                   contexts=1, head_sha256=file_hash(second / "head.pt"))
    write_json(second / "complete.json", receipt)

    def check():
        return checked_refit(second, first, output, ident, "checkpoint", ["context"], schedule)

    path, _, meta = check()
    assert path == second / "head.pt" and meta["parent_head_sha256"] == ancestor
    with pytest.raises(ValueError, match="Incompatible refit"):
        checked_refit(second, first, output, ident, "checkpoint", ["wrong context"], schedule)
    for key, bad_value in (("seed", 14), ("checkpoint_sha256", "other"), ("parent_head_sha256", "other"),
                           ("head_sha256", "other")):
        write_json(second / "complete.json", {**receipt, key: bad_value})
        with pytest.raises(ValueError, match="Incompatible refit"):
            check()
    write_json(second / "complete.json", receipt)
    (first / "head.pt").write_bytes(b"other genuine checkpoint with same shape")
    with pytest.raises(ValueError, match="Incompatible refit"):
        check()
