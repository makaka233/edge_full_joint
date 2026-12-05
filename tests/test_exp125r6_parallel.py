"""Zero-GS checks for the five-seed plan and recovery boundaries."""
from scripts.exp125r6_parallel import CHECKPOINTS, HARD_CAP, SEEDS, protocol_for
from scripts.exp125r6_report import training_points
from scripts.exp125r6_worker import expected_segment
import json


def test_physical_caps_partition_and_holdouts():
    plans=[protocol_for(seed,{}) for seed in SEEDS]
    assert sum(p["hard_cap_gs"] for p in plans)==HARD_CAP
    all_cases=[]
    for p in plans:
        assert len(p["worlds"])==30
        assert p["job_caps"]["train"]==30*168
        assert sum(p["job_caps"].values())==5390
        assert len({p["jobs"][f"eval.{gs}"]["case"]["id"] for gs in CHECKPOINTS})==1
        all_cases.extend(p["worlds"]+[p["jobs"]["eval.0"]["case"],p["jobs"]["test"]["case"]])
    for key in ("id","population","traffic","scene","decoder"):
        assert len({case[key] for case in all_cases})==len(all_cases)


def test_segment_index_at_each_update_and_reset_boundary():
    for segment in range(30):
        assert expected_segment(segment*168)==segment
        assert expected_segment(segment*168+167)==segment


def test_plot_reducer_preserves_settled_rows_across_reset(tmp_path,monkeypatch):
    from scripts import exp125r6_report as report
    monkeypatch.setattr(report,"point",lambda row:row["global_gs"])
    path=tmp_path/"train.jsonl"
    with path.open("w",encoding="utf8") as f:
        for data in (
            {"row":{"global_gs":167},"previous_scored":None},
            {"row":{"global_gs":168,"reward_raw":-9},"previous_scored":{"global_gs":167,"reward_raw":-1}},
            {"row":{"global_gs":169},"previous_scored":None},
            {"row":{"global_gs":170},"previous_scored":{"global_gs":169,"reward_raw":-5}},
        ):
            f.write(json.dumps(data)+"\n")
    assert list(training_points(path))==[167,168,169]
