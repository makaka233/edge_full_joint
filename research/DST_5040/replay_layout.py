"""Evaluate an initial placement on the historical test.2 trace with a fixed scheduler."""

import argparse
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import exp088_run as timing
from scripts.joint_compare_frozen import main as evaluate
from scripts.prepare_joint_inputs import prepare


def run(checkpoint, historical_path, layout, output):
    reference = json.loads(historical_path.read_text(encoding="utf-8"))
    case = reference["case"]
    old_layouts = {row["active_matrix"] for row in reference["rows"]}
    if case["id"] != "EXP115.20261117.test.2" or len(old_layouts) != 1 or len(reference["rows"]) != 168:
        raise ValueError("Expected the complete fixed-placement EXP115 test.2.mid trajectory")
    packed = old_layouts.pop()
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype=np.uint8)).reshape(28, 32).astype(bool)
    if matrix.sum(axis=1).tolist() != reference["rows"][0]["stage_replicas"]:
        raise ValueError("Stage counts did not match the recorded packed matrix")

    args = SimpleNamespace(checkpoint=[checkpoint], initial=[], prior_initial=[], policy="keep",
                           periods=168, demand_seed=case["seed"], case_index=case["index"],
                           check_only=False, output=output)
    prepare()
    # Both arms install once. The normal observation path checks coverage and RAM/SSD.
    override = patch.object(timing, "decode_placement", return_value=SimpleNamespace(matrix=matrix)) \
        if layout == "historical" else nullcontext()
    with override:
        evaluate(args)

    folder = output / "policy_01"
    hashes = json.loads((folder / "flow_hashes.json").read_text())
    if hashes != reference["external_step_hashes"]:
        raise RuntimeError("Historical and current period-by-period arrivals differ")
    with gzip.open(folder / "settled_periods.jsonl.gz", "rt", encoding="utf-8") as stream:
        observed = {json.loads(line)["active_matrix"] for line in stream}
    if len(observed) != 1 or (layout == "historical" and observed != {packed}):
        raise RuntimeError("Physical simulation did not retain the intended deployment")
    actual = bytes.fromhex(observed.pop())
    info = {"layout": layout, "replicas": sum(byte.bit_count() for byte in actual),
            "historical_arrival_hashes_matched": len(hashes)}
    (output / "layout_check.json").write_text(json.dumps(info) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--historical-compact", type=Path, required=True)
    parser.add_argument("--layout", choices=("current", "historical"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.historical_compact, args.layout, args.output)
