"""Bounded, offline REBUILD173 checks as the resumed run produces complete tasks."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from . import gradient_review, milestones


def latest(path):
    count = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["event"] == "aborted":
                raise RuntimeError(row["error"])
            if row["event"] == "updated":
                count = row["task"]
    return count


def follow(run):
    events = run / "events.jsonl"
    for n in range(3, 21):
        while latest(events) < n:
            if time.time() - events.stat().st_mtime > 3600:
                raise TimeoutError("no training progress for one hour")
            time.sleep(15)
        print("Review", n, datetime.now(timezone.utc), flush=True)
        gradient_review.compare(run, n)
        # Cache earlier replays so the three milestone reports are available promptly.
        if n in (4, 5, 9, 10, 14, 18, 19, 20):
            milestones.run(run, n)
        print("Reviewed", n, datetime.now(timezone.utc), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    follow(parser.parse_args().run)
