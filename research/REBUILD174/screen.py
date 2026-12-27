"""Supervise one pre-registered two-hour screen. All experiments use the project entry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "runs/results/REBUILD174"
SCENARIOS = (174801, 174802, 174803)


def read(p):
    return json.loads(p.read_text("utf8"))


def end(run):
    return next(run.glob("end_*.json"), None)


def utc():
    return datetime.now(timezone.utc)


def screen(run, control, output):
    record = read(run / "run.json")
    if (record["variant"], record["command"]) != ("F", "joint174"):
        raise ValueError("screen requires a fresh F")
    start = datetime.fromisoformat(record["start"])
    seed = record["seed"]
    output.mkdir(exist_ok=False)

    def log(stage, **data):
        with (output/"events.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(utc=utc().isoformat(), stage=stage, **data))+"\n")

    def remaining():
        return 7200-(utc()-start).total_seconds()

    def allowed(reserve):
        if any((d/"pause").exists() for d in (output, run, control)):
            raise RuntimeError("pause requested")
        if remaining() < reserve:
            raise RuntimeError("insufficient time for another full phase")
        for filename, digest in record["source"].items():
            if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() != digest:
                raise RuntimeError("source changed "+filename)

    def invoke(label, *cmd):
        with (output/(label+".out")).open("xb") as out, (output/(label+".err")).open("xb") as err:
            subprocess.run([sys.executable, "-B", "-u", "-m", "training.deployment", *cmd],
                           cwd=ROOT, stdout=out, stderr=err, check=True)

    def evaluation(target, label, initial=False):
        cmd = ["evaluate174", "--run", target.name, "--seeds", *map(str, SCENARIOS),
               "--label", label]
        if initial:
            cmd.append("--initial")
        invoke(label, *cmd)
        summary = read(target/label/"summary.json")
        if summary["total_arrived"] <= 0 or len(summary["results"]) != len(SCENARIOS):
            raise ValueError("incomplete evaluation")
        return summary

    log("watch-F", seed=seed, commit=record["commit"], scenarios=SCENARIOS)
    try:
        while end(run) is None:
            allowed(4000)
            if (utc()-start).total_seconds() > 2520:
                raise RuntimeError("F did not end on time")
            time.sleep(5.)
        completed = read(end(run))
        if completed["status"] != "complete" or completed["step"] != record["settings"]["updates"]:
            raise RuntimeError("F interrupted or fewer than planned updates")
        n = completed["step"]
        allowed(4300)
        log("train-L", updates=n)
        invoke("train_L", "joint174", "--seed", str(seed), "--run", control.name,
               "--variant", "L", "--updates", str(n), "--seconds", "2400")
        if read(end(control))["step"] != n:
            raise RuntimeError("unequal training budgets")
        allowed(1860)
        log("evaluate-F0-F")
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(evaluation, run, "dev_initial", True),
                    pool.submit(evaluation, run, "dev_final")]
            initial, full = [j.result() for j in jobs]
        allowed(930)
        log("evaluate-L")
        low = evaluation(control, "dev_low")
        values = dict(F0=initial, F=full, L=low)
        arrivals = [[(r["seed"], r["arrived"]) for r in v["results"]] for v in values.values()]
        if not arrivals[0] == arrivals[1] == arrivals[2]:
            raise RuntimeError("unmatched cohorts")
        delays = {k: v["mean_delay_s"] for k, v in values.items()}
        result = dict(steps=n, scenes=SCENARIOS, elapsed_s=7200-remaining(),
                      mean_delay_s=delays, per_scene_s={
                          k: [r["cost"]/r["arrived"] for r in v["results"]]
                          for k, v in values.items()},
                      gain_vs_initial=1-delays["F"]/delays["F0"],
                      gain_vs_L=1-delays["F"]/delays["L"])
        (output/"comparison.json").write_text(json.dumps(result, indent=2), "utf8")
        log("complete", **result)
    except BaseException as exc:
        log("stopped", reason=repr(exc), remaining_s=remaining())
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("control")
    p.add_argument("output")
    args = p.parse_args()
    names = list(vars(args).values())
    if any(not n.replace("_", "").isalnum() for n in names):
        raise ValueError("invalid run name")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    screen(*(RESULTS/n for n in names))
