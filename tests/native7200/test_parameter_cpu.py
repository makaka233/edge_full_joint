"""Short structural checks only. These timings are not the study sample."""
import csv

import pytest
import torch

from edge_joint.native7200.validation import parameter_cpu as probe


def test_small_paired_probe(tmp_path):
    before = torch.get_num_threads()
    rng = torch.random.get_rng_state()
    result = probe._measure(tmp_path, blocks=2, repeats=2)
    assert torch.get_num_threads() == before == result["final_threads"]
    assert torch.equal(rng, torch.random.get_rng_state())
    assert result["timings"] == 40
    expected = {"acoustic":[400,64], "speech":[600,80], "vibration":[8,3,4097],
                "search":[6,16384], "crop":[12,3,112,112]}
    assert {k:v["output_shape"] for k,v in result["operators"].items()} == expected
    with (tmp_path/"cpu_samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == 20
    for row in samples:
        assert row["first_threads"] == ("1" if row["block"] == "1" else "4")
        assert float(row["max_scaled"]) <= 1
        assert min(int(row[k]) for k in ("ns1", "ns4")) > 0


def test_restoration_on_error(tmp_path, monkeypatch):
    before = torch.get_num_threads()
    def fail():
        raise RuntimeError("operator failed")
    monkeypatch.setattr(probe, "_operators", fail)
    with pytest.raises(RuntimeError, match="operator failed"):
        probe._measure(tmp_path, blocks=1, repeats=1)
    assert torch.get_num_threads() == before
    assert not list(tmp_path.iterdir())
