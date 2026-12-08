from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path("runs/results")
RECORDS = ROOT / "DST_cold_v2_validation_4400"
TRAIN = ROOT / "DST_cold_v2_4400"
HOLDOUT = ROOT / "DST_cold_v2_eval_4400"
REPORT = ROOT / "DST_cold_v2_report_4400"
SOURCE = "2d86f127effbe9536f611ed1dc4d9065115ccd0e"
SEEDS = [str(seed) for seed in range(20261113, 20261118)]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def status(phase, result, **details):
    path = RECORDS / "status.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(phase=phase, status=result, updated=now(), **details), indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def main():
    commands = [
        ("training", ["research.DST_ZERO_FRONTIER.fleet", "--arm", "direct-matrix", "--scheduler",
                      "cold-outcome-ranker", "--windows", "4400", "--seeds", *SEEDS,
                      "--jobs", "5", "--root", str(TRAIN)]),
        ("holdout", ["research.COLD_START.endpoint_eval", "--study", str(TRAIN), "--output", str(HOLDOUT),
                      "--points", "0", "4400", "--jobs", "2"]),
        ("report", ["research.COLD_START.report", "--study", str(TRAIN), "--holdout", str(HOLDOUT),
                     "--endpoint", "4400", "--output", str(REPORT)]),
    ]
    paths = (TRAIN, HOLDOUT, REPORT)
    if any(path.exists() for path in paths):
        raise FileExistsError("One or more registered output directories already exists")
    with (RECORDS / "registration.json").open("x", encoding="utf-8") as file:
        json.dump(dict(source=SOURCE, started=now(), seeds=SEEDS, from_zero=True, windows_per_seed=4400,
                       training_GS=22000, independent_eval_GS=320, phases=dict(commands)), file, indent=2)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for phase, args in commands:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True)
        if head != SOURCE or tracked:
            status(phase, "blocked_workspace_changed", head=head)
            raise RuntimeError("Restore the registered checkout before running this phase")
        status(phase, "running", pid=os.getpid())
        with (RECORDS / f"{phase}.log").open("x", encoding="utf-8") as log:
            code = subprocess.call([sys.executable, "-u", "-m", *args], stdout=log, stderr=subprocess.STDOUT, env=env)
        if code:
            status(phase, "failed", exit_code=code)
            return code
    status("report", "complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
