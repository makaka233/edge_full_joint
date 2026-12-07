"""Find exact aliases in the naturally paired frozen-S and learning-S continuation logs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def records(home):
    t = torch.load(home/"last.pt", map_location="cpu", mmap=True, weights_only=False)["state"]["t"]
    pairs = [json.loads(line) for line in (home/"pairs.5.jsonl").read_text().splitlines()]
    history = {r["period"]: r for r in t["paired_fit_history"]["rows"] if r["block"][0] == 5}
    replay = {(r["ds_version"], r["period"]): r for r in t["replay"]}
    rows = {}
    for pair in pairs:
        period = pair["period"]
        arrays = [a["rows"] for a in pair["arms"]]
        physical = [[(r["trace_sha256"], r["requests"]) for r in ar] for ar in arrays]
        assert physical[0] == physical[1]
        hist = history[period]
        assert abs((pair["arms"][1]["reward_sum"]-pair["arms"][0]["reward_sum"])/2 - hist["measured"]) < 1e-8
        rows[(period, pair["old_matrix"], pair["proposed_matrix"])] = dict(
            score_input=np.r_[hist["features"], hist["fee_gain"]],
            all_input=np.array(replay[pair["ds_version"], period]["obs"]), outcome=hist["measured"],
            trace=physical[0], version=pair["ds_version"], backlog=arrays[0][0]["backlog_in"])
    return rows


def run(args):
    matched = []
    for seed in range(20261113, 20261118):
        live, fixed = [records(args.studies/arm/"workers/paired"/str(seed)) for arm in ("learn", "frozen")]
        for key in sorted(live.keys() & fixed.keys()):
            a,b=live[key],fixed[key]
            assert a["trace"] == b["trace"]
            assert a["score_input"].tobytes() == b["score_input"].tobytes()
            # Deterministic two-window fee offsets also enter the network through the raw observation.
            assert a["all_input"][8:11].tobytes() == b["all_input"][8:11].tobytes()
            x, y = a["outcome"], b["outcome"]
            diff = np.flatnonzero(a["all_input"] != b["all_input"])
            matched.append(dict(seed=seed, period=key[0], old_matrix=key[1], proposed_matrix=key[2],
                different_ds_version=a["version"] != b["version"], nine_and_fee_bitwise_equal=True,
                differing_74_columns=" ".join(map(str,diff.tolist())), backlog_learning=a["backlog"],
                backlog_frozen=b["backlog"], gain_learning=x, gain_frozen=y, opposite_signs=(x>0)!=(y>0),
                pair_min_regret_sum=max(0.,x)+max(0.,y)-max(0.,x+y)))
    with args.output.open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=matched[0])
        w.writeheader()
        w.writerows(matched)
    print("matched",len(matched),"different utility",sum(abs(r["gain_frozen"]-r["gain_learning"])>1e-8 for r in matched),
          "opposite",sum(r["opposite_signs"] for r in matched),
          "fixed-score irreducible mean regret",sum(r["pair_min_regret_sum"] for r in matched)/(2*len(matched)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    run(parser.parse_args())
