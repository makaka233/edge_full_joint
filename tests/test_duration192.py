"""Synthetic evidence only. No physical engine, training or saved project runs."""
import json
import sys

import numpy as np
import pytest

from research.REBUILD192 import duration as d


ACTUAL = list(range(1537))


def curve(u):
    return 1. + .004 * max(0, 1024 - u)


def cases(value, n=12):
    result = []
    for i, delay in enumerate(np.broadcast_to(value, (n,))):
        req = 100+i
        result.append(dict(index=i, requests=req, total=float(delay)*req, delay=float(delay),
                           backlog=2, severe=0, maximum=float(delay), drain_s=.1, stable=True))
    return result


def series(f=curve, *, edit=None, omit=(), actual=ACTUAL):
    panel = {}
    for u in d.SHORT:
        if u in omit:
            continue
        rows = cases(f(u))
        if edit:
            edit(u, rows)
        panel[u] = dict(rows=rows, stats=d.point(rows), run="fake", sha="fake")
    return d.analyze(0, panel, actual, 200)


def test_natural_plateau():
    report = series()
    out = report["timing"]
    assert out["status"] == "supported_on_grid"
    assert out["first_terminal"]["start"] == 1024
    assert out["first_terminal"]["previous"] == 1000
    assert out["first_terminal"]["through"] == 1536
    assert out["local_windows"][0]["through"] == 1408
    assert not out["unstable"] and not out["early_windows_not_excluded"]


@pytest.mark.parametrize("backlog,drain", [(10001, 0), (0, 900.001)])
def test_delayed_instability_even_with_identical_delays(backlog, drain):
    def fail(u, rows):
        if u == 1536:
            rows[5].update(stable=False, severe=int(backlog > 10000), backlog=backlog, drain_s=drain)
    report = series(edit=fail)
    out = report["timing"]
    assert out["status"] == "unstable_final" and out["first_terminal"] is None
    assert out["local_windows"][0]["through"] == 1408
    assert report["contrasts"][-1]["both_stable"]["systems"] == 11
    assert report["contrasts"][-1]["all"]["systems"] == 12


def test_early_equivalence_then_improvement_is_not_late_onset():
    out = series(lambda u: curve(max(384, u)))["timing"]
    assert out["first_terminal"]["start"] == 1024
    assert out["local_windows"][0]["start"] == 0
    assert out["status"] == "early_equivalence"


def test_recovery_does_not_count_as_new_performance():
    out = series(lambda u: 1. if u == 256 else curve(u))["timing"]
    assert out["status"] == "early_near_final" and 256 in out["early_near_final"]
    assert [256, 384] in out["regressions"]


def test_statistical_uncertainty_is_not_equivalence_or_learning():
    def noisy(u):
        if u < 1024:
            return curve(u)
        return np.roll(np.r_[np.full(6, .6), np.full(6, 1.4)], d.SHORT.index(u)*3)
    report = series(noisy)
    assert report["timing"]["status"] == "no_confirmed_terminal_equivalence"
    c = report["contrasts"][-1]
    assert c["near"] and not c["equivalent"] and not c["clearly_better"]


def test_non_equivalence_does_not_prove_early_window_excluded():
    out = series(lambda u: np.array([.1]*6+[2.1]*6) if u == 896 else curve(u))["timing"]
    assert out["first_terminal"]["start"] == 1024
    assert out["status"] == "insufficient_evidence_of_prior_improvement"
    assert 896 in out["early_windows_not_excluded"]


def test_threshold_crossing_and_missing_checkpoint_and_nonzero_actor_count():
    cross = series(lambda u: 1.+.004*max(0, 1000-u))["timing"]
    assert cross["first_terminal"]["previous"] == 992
    assert cross["status"] == "onset_interval_crosses_limit"
    partial = series(omit=(8, 1280))["timing"]
    assert partial["status"] == "incomplete" and partial["missing"] == [8, 1280]
    assert partial["first_terminal"] is None
    skipped = [max(u-1, 0) for u in ACTUAL]
    out = series(actual=skipped)["timing"]
    assert out["status"] == "skipped_actor_updates"
    assert out["first_terminal"]["actual_start"] == 1023


def test_inconclusive_at_1000_cannot_prove_late_onset():
    out = series(lambda u: np.array([.8]*6+[1.2]*6) if u == 1000 else curve(u))["timing"]
    assert out["first_terminal"]["start"] == 1024
    assert out["boundary_window_inconclusive"]
    assert out["status"] == "insufficient_evidence_of_prior_improvement"


def test_request_weighting_and_ratio_of_medians():
    a, b = cases([1., 3., 10.], 3), cases([2., 1., 4.], 3)
    result = d.contrast(a, b, 200)["all"]
    assert result["weighted"]["change"] == pytest.approx((200+101+408)/(100+303+1020)-1)
    assert result["median"]["change"] == pytest.approx(2/3-1)
    assert result["median_pair"]["change"] == pytest.approx(4/10-1)
    b[1]["requests"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        d.contrast(a, b, 100)


def test_cannot_pass_on_one_panel_or_unfinished_training():
    reports = {k:dict(missing=[], points=[dict(stable=True)],
                      timing=dict(status="supported_on_grid")) for k in d.PANELS}
    assert d.decision(reports, {"summary": None}) == "incomplete"
    reports[24]["missing"] = [24]
    assert d.decision(reports, {"summary": {}}) == "incomplete"
    reports[24]["missing"] = []
    reports[36]["points"][0]["stable"] = False
    assert d.decision(reports, {"summary": {}}) == "unstable_long_final"
    reports[36]["points"][0]["stable"] = True
    assert d.decision(reports, {"summary": {}}) == "supported_on_registered_grid_only"


def fixture(tmp_path, monkeypatch):
    # Match the exact validate file layout. Only two checkpoints are available.
    monkeypatch.setattr(d, "folder", lambda name: tmp_path/name)
    hashes = {k:"sha" for k in ("catalog192.py", "world192.py", "management192.py",
              "engine.cpp", "flow.hpp", "processor.hpp", "activation.hpp", "feasible.hpp",
              "legal.cpp", "agent192.py", "forecast192.py", "noise192.py", "decision.cpp", "learn192.py")}
    meta = dict(hashes=hashes, dll="synthetic", revision="test")
    train = tmp_path/d.SOURCE
    train.mkdir()
    for u in (0, 8):
        name = f"run_{u}"
        path = tmp_path/name
        path.mkdir()
        label = f"{d.SOURCE}-{u}-base"
        data = str(u).encode()
        (train/f"w{u:05d}.pt").write_bytes(data)
        argv = ["deployment", "study192", "validate", "--run", name, "--groups", label.replace("-", ":"),
                "--first", "0", "--systems", "12", "--steps", "12", "--snapshot"]
        (path/"run.json").write_text(json.dumps(dict(meta, argv=argv)))
        (path/"sources.json").write_text(json.dumps({label:d.digest(data)}))
        summary = dict(cases=12, requests=12, severe=0, peak=0, delay=1., median=1.)
        (path/"summary.json").write_text(json.dumps(dict(wall=1., results={label:summary})))
        hist = np.zeros(32768, dtype=np.uint64)
        hist[24*512] = 1
        history = np.zeros((96, 32, 8), dtype=np.int32)
        history[0, 0, 0] = 1
        frames = np.zeros((96, 24))
        frames[0, :4] = 1.
        frames[0, 17] = 1.
        frames[-1, 19:21] = [86400, 1.]
        for i in range(12):
            row = dict(index=i, arm=0, steps=12, nodes=30, update=None, split="dev",
                       requests=1, total=1., delay=1., elapsed_physical=86400., backlog=0,
                       seed=i, hash=100+i, maximum=1., **{k:d.percentile(hist,p) for k,p in d.TAIL.items()})
            (path/f"{i}.json").write_text(json.dumps({label:[row]}))
            np.savez_compressed(path/f"{i}_{label}_0.npz", frames=frames, history=history, hist=hist)
    return meta


def test_validate_integrity_across_directories(tmp_path, monkeypatch):
    meta = fixture(tmp_path, monkeypatch)
    names = ["run_8", "run_0"]
    panels, _, _ = d.collect(names, meta, ACTUAL)
    assert sorted(panels[0]) == [0, 8]
    with pytest.raises(ValueError, match="repeated dev"):
        d.collect(names+["run_0"], meta, ACTUAL)
    path = tmp_path/"run_8"/"0.json"
    doc = json.loads(path.read_text())
    doc["h3_duration-8-base"][0]["hash"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="unmatched external"):
        d.collect(names, meta, ACTUAL)
    (tmp_path/d.SOURCE/"w00008.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checkpoint SHA"):
        d.collect(names, meta, ACTUAL)


def test_partial_cli_and_figure_in_temporary_directory(tmp_path, monkeypatch):
    meta = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(d, "training", lambda:(meta, {"summary":None}, ACTUAL[:9]))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path/"matplotlib"))
    monkeypatch.setattr(sys, "argv", ["duration", "--dev", "run_0", "run_8", "--out", "stats"])
    d.main()
    root = tmp_path/"stats"
    assert json.loads((root/"report.json").read_text())["status"] == "incomplete"
    assert len((root/"checkpoints.csv").read_text().splitlines()) == 3
    assert len((root/"systems.jsonl").read_text().splitlines()) == 24
    assert (root/"checkpoints.png").read_bytes().startswith(b"\x89PNG")
