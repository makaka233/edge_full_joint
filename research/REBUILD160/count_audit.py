"""All first-decision evidence, grouped by actual count and singletons."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def summarize(items):
    counts = np.array([step["copies"] for step in items])
    arrival = np.array([step["report"]["arrived"] for step in items])
    area = np.array([step["risk"]["area"] for step in items])
    stop = np.array([step["risk"]["reason"] != 0 for step in items])
    return dict(n=len(items), mean_copies=counts.sum(1).mean(),
                single_frequency=(counts == 1).mean(0).tolist(),
                per_stage_counts=counts.mean(0).tolist(),
                stop=int(stop.sum()), severe=int((stop | (area >= 10*arrival)).sum()),
                good=int((~stop & (area < arrival)).sum()), residence=area.sum()/arrival.sum(),
                median_per_scene=float(np.median(area/arrival)),
                decisions_with_options=float(np.mean([step["policy"]["free_placements"] for step in items])))


def count_audit(folder):
    status = json.loads((folder/"status.json").read_bytes())
    out = {}
    for seed in status["config"]["seeds"]:
        groups = defaultdict(list)
        pairs = []
        for path in sorted(folder.glob(f"{seed}-train-*.json")):
            update = int(path.stem.rsplit("-", 1)[1])
            sample = json.loads(path.read_bytes())["rows"]
            for r in sample:
                s = r["steps"][0]
                singles = s["copies"].count(1)
                groups["all"].append(s)
                groups[f"singles={singles}"].append(s)
                groups[f"updates{(update-1)//8*8+1:02d}-{(update-1)//8*8+8:02d}"].append(s)
                groups[f"total{sum(s['copies'])//10*10:03d}s"].append(s)
                if r["draw"] % 2:
                    continue
                other = next(x["steps"][0] for x in sample if x["seed"] == r["seed"]
                             and x["draw"] == r["draw"]+1)
                assert s["policy"]["plan"] == other["policy"]["plan"]
                assert s["copies"] == other["copies"] and s["stamp"] == other["stamp"]
                def severity(v):
                    return v["risk"]["reason"] != 0 or v["risk"]["area"] >= 10*v["report"]["arrived"]
                pairs.append((s["packed"] != other["packed"], severity(s) != severity(other),
                              bool(s["risk"]["reason"]) != bool(other["risk"]["reason"])))
        if pairs:
            out[seed] = dict(groups={k:summarize(v) for k,v in sorted(groups.items())},
                             pairs=len(pairs), changed=sum(p[0] for p in pairs),
                             severe_discordance=sum(p[1] for p in pairs), risk_discordance=sum(p[2] for p in pairs))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = count_audit(args.run)
    (args.run/"count-audit.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf8")
    for seed, data in result.items():
        print(seed, "different severity at matched quantities:", data["severe_discordance"], "/", data["pairs"])
        for group, g in data["groups"].items():
            if not group.startswith("total"):
                print(group, g["n"], "K", round(g["mean_copies"], 2), "good", g["good"], "severe",
                      g["severe"], "risk", g["stop"], "observed", round(g["residence"], 3))
