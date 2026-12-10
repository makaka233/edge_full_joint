"""Reconstruct the physical training clock from settled D/S and T episodes."""
import argparse
import csv
import json
from pathlib import Path


def timeline(root, seed, *continuations):
    rows = {}

    def add(gs, phase, row, physical_trajectory_id):
        if gs in rows:
            raise ValueError(f"Overlapping factual training clocks at {gs}")
        measurements = {k: v for k, v in row.items() if k != "training_gs"}
        rows[gs] = dict(gs=gs, phase=phase, physical_trajectory_id=physical_trajectory_id,
                        physical_period=int(row["period"]), **measurements)

    for source_index, folder in enumerate((root, *continuations)):
        path = Path("episodes") / "paired" / str(seed) / "training"
        for episode in sorted((folder / "training" / path).glob("*.json")):
            for row in json.loads(episode.read_bytes())["rows"]:
                add(row["training_gs"], "DS", row,
                    f"DS:{seed}:{source_index}:{episode.stem}")
        timing = folder / "training" / "continuous" / path
        for episode in sorted(timing.glob("t_*.json")):
            cycle = int(episode.stem[2:])
            for row in json.loads(episode.read_bytes())["rows"]:
                p = row["period"]
                # Cycle 0 starts after 64 D/S windows. Its first 32 T windows
                # only collect observations. Later, D/S runs eight windows
                # after each eight-window factual T block.
                if cycle == 0:
                    gs = 64 + p + 8 * max(0, (p - 33) // 8)
                else:
                    gs = 368 + (cycle - 1) * 336 + p + 8 * ((p - 1) // 8)
                add(gs, "T", row, f"T:{seed}:{source_index}:{cycle}")

    keys = sorted(rows)
    if not keys or keys != list(range(keys[0], keys[-1] + 1)):
        raise ValueError("Missing factual training windows")
    return [rows[k] for k in keys]


def contiguous_physical_segments(rows):
    """Split an indexed training series at ANY real physical trajectory boundary.

    T windows separated by independent D/S episodes retain the same physical
    trajectory ID, but must not be joined by a line along training-GS time.
    The original raw observations and exact GS ordering are never modified.
    """
    ordered = sorted(rows, key=lambda r: r["gs"])
    segments = []
    previous = None
    for row in ordered:
        if (previous is None
                or row["physical_trajectory_id"] != previous["physical_trajectory_id"]
                or row["physical_period"] != previous["physical_period"] + 1
                or row["gs"] != previous["gs"] + 1):
            segments.append([])
        segments[-1].append(row)
        previous = row
    return segments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--continuation", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = timeline(args.root, args.seed, *args.continuation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
