"""Check timing input aliases, decision frequencies and holding-horizon labels without training."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import TextIOWrapper
from itertools import groupby
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn

from edge_joint.constrained_timing import Network
from edge_joint.paired_layout_timing import enable
from edge_joint.system_timing import SystemTimingNetwork

SEEDS = tuple(range(20261113, 20261118))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


@torch.no_grad()
def alias_audit(path, seed):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if (checkpoint["seed"], checkpoint["checkpoint_gs"]) != (seed, 2048):
        raise ValueError("Expected the registered post-resume checkpoint")
    state = checkpoint["state"]["t"]
    spec, weights = state["system_credit"], state["online"]
    source = Network()
    source.encoder[0] = nn.Linear(74, 32)
    net = SystemTimingNetwork(source, spec["reward_scale"], spec["delay_weight"], "bounded_queue" in weights)
    enable(net, weights["paired_layout_scales"])
    net.load_state_dict(weights, strict=True)
    net.eval()
    transitions = sorted(
        (r for r in state["replay"] if r["source"] == "factual" and r["world"].endswith(".T.5")),
        key=lambda r: r["period"],
    )
    if [r["period"] for r in transitions] != list(range(2, 169)):
        raise ValueError("Expected all 167 autonomous factual decisions of the last training cycle")
    earlier = torch.tensor([r["obs"] for r in transitions], dtype=torch.float32)
    later = earlier.clone()
    earlier[:, -1], later[:, -1] = 1., 1. / 167
    assert torch.equal(earlier[:, :-1], later[:, :-1])
    early_gap, late_gap = net.action_gap(earlier), net.action_gap(later)
    early_q, late_q = net(earlier), net(later)
    early_v = net.value(net.encoder(earlier))
    late_v = net.value(net.encoder(later))
    return dict(seed=seed, training_gs=2048, observations=len(transitions), changed_coordinate=73,
                early_value=1., late_value=1./167, action_gap_equal=int((early_gap == late_gap).sum()),
                max_absolute_action_gap_change=(early_gap-late_gap).abs().max().item(),
                greedy_action_equal=int((early_q.argmax(-1)==late_q.argmax(-1)).sum()),
                shared_value_changed=int((early_v != late_v).sum()),
                max_absolute_shared_value_change=(early_v-late_v).abs().max().item(),
                example=dict(period=transitions[0]["period"], early_gap=early_gap[0].item(),
                             late_gap=late_gap[0].item(), early_Q=early_q[0].tolist(), late_Q=late_q[0].tolist()))


def occupancy(worker):
    result = {}
    for kind, filename in (("native", "native.jsonl"), ("continuous_training", "timing.5.jsonl"),
                           ("frozen_holdout", "last_holdout.jsonl")):
        rows = lines(worker / filename)
        if len(rows) != 168:
            raise ValueError(f"Incomplete physical trace in {worker / filename}")
        runs = [len(list(group)) for _, group in groupby(rows, key=lambda r: r["active_matrix"])]
        result[kind] = dict(actions=dict(Counter(r["action"] for r in rows)), windows=len(rows),
                            nonempty_opening_queue=sum(r["backlog_in"] > 0 for r in rows),
                            max_windows_same_layout=max(runs), requests=sum(r["requests"] for r in rows))
    result["continuous_training_stages_admitted"] = sum(r["real_stage_samples"] for r in lines(worker / "updates.jsonl"))
    return result


def reversal_audit(root):
    archive = root / "improvement-inputs/DST_1712_frozen_controls.zip"
    with ZipFile(archive) as zipped, zipped.open("horizon/candidate_outcomes.csv") as f:
        rows = [r for r in csv.DictReader(TextIOWrapper(f, encoding="utf-8")) if r["delta_raw_reward_8"]]
    examples = []
    for row in rows:
        r2, r8 = float(row["delta_raw_reward_2"]), float(row["delta_raw_reward_8"])
        if (r2 > 0) == (r8 > 0):
            continue
        seed, cycle, period = [int(row[k]) for k in ("seed", "cycle", "period")]
        records = lines(root / "improvement-inputs/inputs" / str(seed) / f"pairs.{cycle}.jsonl")
        pair, = [p for p in records if p["period"] == period]
        layout_hash = lambda token: sha256(bytes.fromhex(pair[token])).hexdigest()
        examples.append(dict(seed=seed, cycle=cycle, period=period, fingerprint=row["opening_state"],
                             old_sha256=layout_hash("old_matrix"), proposed_sha256=layout_hash("proposed_matrix"),
                             old_replicas=int(row["replicas_old"]), proposed_replicas=int(row["replicas_proposed"]),
                             reward_keep2=float(row["keep_raw_reward_2"]), reward_deploy2=float(row["redeploy_raw_reward_2"]),
                             reward_keep8=float(row["keep_raw_reward_8"]), reward_deploy8=float(row["redeploy_raw_reward_8"]),
                             reward_gain2=r2, reward_gain8=r8, delta_ms2=float(row["delta_penalized_ms_2"]),
                             delta_ms8=float(row["delta_penalized_ms_8"]),
                             first_two_inside_eight_gain=float(row["continuous_prefix_delta_reward_2"]),
                             final_six_gain=float(row["delta_reward_final_six"])))
    return dict(openings=len(rows), heldout=sum(int(r["cycle"]) == 5 for r in rows), reversals=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    workers = args.inputs / "resume-s-study/learn/workers/paired"
    results = dict(alias=[], occupancy={}, holding_horizon=reversal_audit(args.inputs))
    for seed in SEEDS:
        worker = workers / str(seed)
        results["alias"].append(alias_audit(worker / "last.pt", seed))
        results["occupancy"][str(seed)] = occupancy(worker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
