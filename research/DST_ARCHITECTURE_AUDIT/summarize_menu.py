"""Aggregate the three frozen demand panels, keeping the decision opening as the unit."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def write(p, rows):
    with p.open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menus",required=True,type=Path)
    root=parser.parse_args().menus
    choices=list(csv.DictReader((root/"menu_choices.csv").open()))
    summary=[]
    for scope in ("all","A","B","Z","2","26"):
        sub=[r for r in choices if scope=="all" or scope in (r["case"],r["period"])]
        for rule in sorted({r["rule"] for r in sub}):
            r=[x for x in sub if x["rule"]==rule]
            summary.append(dict(scope=scope, rule=rule, n=len(r),
                **{s:mean(float(x[s]) for x in r) for s in ("reward_gain","ms_delta","fee_delta","regret")},
                severe=sum(int(v["severe"]) for v in r),censored=sum(int(v["censored"]) for v in r),
                dropped=sum(int(v["dropped"]) for v in r),terminal=sum(int(v["terminal"]) for v in r)))
    write(root/"menu_summary.csv",summary)
    rows=[]
    for path in sorted(root.glob("*_p*/matrix_search.json")):
        p=json.loads((path.parent/"menu.json").read_bytes())
        mx=json.loads(path.read_bytes())
        native=p["actions"][1]
        two=max(p["actions"][:2],key=lambda r:r["reward"])
        ten=max(p["actions"],key=lambda r:r["reward"])
        elev=max([ten,mx],key=lambda r:r["reward"])
        keys=dict(seed=p["seed"],case=p["case_name"],period=p["period"],
                  native_mandatory=mx["native_certificate"]["minimum_mandatory"],structured_mandatory=mx["certificate"]["minimum_mandatory"],
                  max_basic=mx["certificate"]["basic_transport_limit"],same_replica_count=native["replicas"]==mx["replicas"],
                  reward_structure_minus_native=mx["reward"]-native["reward"],
                  ms_structure_minus_native=mx["ms"]-native["ms"],fee_structure_minus_native=mx["fee"]-native["fee"],
                  reward_structure_minus_10best=mx["reward"]-ten["reward"],ms_structure_minus_10best=mx["ms"]-ten["ms"],
                  fee_structure_minus_10best=mx["fee"]-ten["fee"],reward_11best_minus_10best=elev["reward"]-ten["reward"],
                  ms_11best_minus_10best=elev["ms"]-ten["ms"],fee_11best_minus_10best=elev["fee"]-ten["fee"],
                  reward_10best_minus_2best=ten["reward"]-two["reward"],ms_10best_minus_2best=ten["ms"]-two["ms"],
                  picked_oracle=elev["arm"]=="matrix_search")
        rows.append(keys)
    if rows:write(root/"structure_pairs.csv",rows)


if __name__=="__main__":
    main()
