"""Bound the feasible improvement over the zero-training rule on new full traces."""
import argparse
import json
from pathlib import Path

from edge_joint import matched_service as native
from research.FACTUAL_DST.headroom import bound
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES, FRESH, frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prepare()
    root, out = a.frozen.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    native.ROOT = out / "plans"
    native.install("multi")
    results = {}
    for case in FRESH:
        directory = root / f"cap10.5_20261113_0_{case}"
        reference = json.loads((directory / "summary.json").read_bytes())
        if frozen.checksum(directory / "windows.csv") != reference["windows_sha256"]:
            raise ValueError(f"Feasible trajectory changed for case {case}")
        relaxation = bound(case, root, out, cases=CASES)
        delay = [relaxation["mean_ms_lower"], reference["mean_ms"]]
        reward = [reference["reward"], relaxation["reward_upper"]]
        if (reference["requests"] != relaxation["requests"] or delay[0] > delay[1] + 1e-7
                or reward[0] > reward[1] + 1e-8):
            raise ValueError(f"Optimistic relaxation exceeded the feasible rule for case {case}")
        results[case] = dict(requests=reference["requests"], external=reference["external"], trace=reference["trace"],
                             minimum_mean_ms_interval=delay, maximum_raw_reward_interval=reward,
                             maximum_improvement_over_rule_ms=delay[1]-delay[0],
                             maximum_improvement_over_rule_reward=reward[1]-reward[0],
                             next_ceiling_below_previous_rule=relaxation["adjacent_next_ceiling_below_previous_rule"],
                             feasible_windows_sha256=reference["windows_sha256"],
                             bounded_windows_sha256=frozen.checksum(out / f"{case}.csv"))
    (out/"bounds.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print("Verified both full matched bounds", flush=True)


if __name__ == "__main__":
    main()
