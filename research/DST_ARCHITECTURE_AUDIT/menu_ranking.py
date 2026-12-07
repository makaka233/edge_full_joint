"""Fit action scores to actual historical D branches and evaluate on held-out menus.

Train an independent nine-variable or nine-plus-ten chain model per seed, with
the same fixed ridge penalty and same 160 labeled perturbations from 20 openings.
"""
import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path

import numpy as np

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from research.DST_5040.evaluate_policy_ablation import CASES
from research.DST_5040.timing_calibration import matrix, geometry
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare


def geometry_inputs(env, demand, old, new):
    def base(layout):
        pressure, paths, count = geometry(env, demand, layout)
        return np.r_[pressure, paths.mean(), -count]
    nine = base(old) - base(new)
    floor_delta = solo_delay_bounds(env.w, old) - solo_delay_bounds(env.w, new)
    service = (floor_delta * demand).sum(0) / demand.sum()
    return nine, service


def exogenous(case, period, spec):
    env = native._world(case, spec)
    for t in range(1, period):
        env.w.t = (t-1)*24
        env.w.advance()
    env.w.t = (period-1)*24
    return env, env.w.node_demand()


def raw_training(root, spec):
    data = []
    for seed in range(20261113, 20261118):
        files = [root/"improvement-run/D"/str(seed)/"raw_physical_pairs.jsonl"]
        files += sorted((root/"resume-s-study/learn/workers/paired"/str(seed)/"deployment_pairs").glob("*.jsonl"))
        points=[]
        for f in files: points.extend(json.loads(l) for l in f.read_text().splitlines())
        assert len(points)==20
        for point in points:
            case, period = point["case"],point["period"]
            assert case["split"] == "train"
            env, demand = exogenous(case, period, spec)
            keep = point["keep"]
            old = matrix(keep["matrix"])
            def fees(arm):
                return np.mean([row["switch_cost"] + row["holding_cost"] for row in arm["rows"]])
            for name, pair in point["pairs"].items():
                for sign in ("plus","minus"):
                    arm = pair[sign]
                    assert [(r["requests"],r["trace_sha256"]) for r in arm["rows"]] == [
                        (r["requests"],r["trace_sha256"]) for r in keep["rows"]]
                    nine, service = geometry_inputs(env, demand, old, matrix(arm["matrix"]))
                    data.append(dict(seed=seed,name=f"{name}_{sign}",case=case["id"],period=period,
                        update=point["update"],sample=point["sample"],nine=nine.tolist(),service=service.tolist(),
                        y=arm["reward"]-keep["reward"],fee=fees(keep)-fees(arm)))
    return data


def fit(rows, richer):
    X=np.array([row["nine"]+(row["service"] if richer else []) for row in rows])
    y=np.array([row["y"]-row["fee"] for row in rows])
    scale=np.sqrt(np.mean(X**2,axis=0))
    scale[scale<=np.finfo(float).eps]=1
    X=X/scale
    coef=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@y)
    return coef/scale


def score(args):
    prepare()
    native.ROOT=args.menus/"private-fitting"
    native.install("multi")
    exp115_parallel.plan_guard=lambda _: nullcontext()
    spec=native.read("runs/results/EXP112/protocol.json")["candidate"]
    fitpath=args.menus/"historical_800_branches.json"
    if not fitpath.exists():
        rows=raw_training(args.studies,spec)
        fitpath.write_text(json.dumps(rows, allow_nan=False,separators=(",",":")))
    rows=json.loads(fitpath.read_bytes())
    assert len(rows)==800
    summaries, actions=[],[]
    for path in sorted(args.menus.glob("*_p*/menu.json")):
        point=json.loads(path.read_bytes())
        seed,case,period=point["seed"],point["case_name"],point["period"]
        case_args=CASES[case]
        env,demand=exogenous(exp115_train.make_case(case_args[0],"test",case_args[1],h=168), period,spec)
        old=matrix(point["old_matrix"])
        fits=[fit([r for r in rows if r["seed"]==seed],i) for i in (False,True)]
        table=point["actions"]
        full_table=table.copy()
        structured=path.with_name("matrix_search.json")
        if structured.is_file():
            full_table.append(json.loads(structured.read_bytes()))
        ref=table[0]
        for arm in full_table:
            nine,sv=geometry_inputs(env,demand,old,matrix(arm["matrix"]))
            np.testing.assert_allclose(nine,arm["nine"],atol=1e-5,rtol=1e-5)
            assert abs(arm["chain_score"] - (sv.sum()*env.cost["delay_weight"]+arm["observed_fee_gain"]))<1e-6
            arm["historical9"]=float(nine@fits[0]+arm["observed_fee_gain"])
            arm["historical9plusChain"]=float(np.r_[nine,sv]@fits[1]+arm["observed_fee_gain"])
            actions.append(dict(seed=seed,case=case,period=period,arm=arm["arm"],reward_gain=arm["reward"]-ref["reward"],
                ms_delta=arm["ms"]-ref["ms"],denominator=sum(point["requests_per_window"]),fee_gain=ref["fee"]-arm["fee"],
                nine_score=arm["t_score"],chain_score=arm["chain_score"],historical9=arm["historical9"],
                historical9plusChain=arm["historical9plusChain"]))
        best=lambda menu,key:max(menu,key=lambda r:r[key])
        choices=dict(native=table[int(point["native_redeploy"])],binary_oracle=best(table[:2],"reward"),
                     native9_menu=best(table,"t_score"),chain_menu=best(table,"chain_score"),
                     historical9=best(table,"historical9"),historical9plusChain=best(table,"historical9plusChain"),
                     expanded_oracle=best(table,"reward"))
        if len(full_table)>len(table):
            choices.update(matrix_always=full_table[-1],
                matrix_binary_oracle=best([*table[:2],full_table[-1]],"reward"),
                matrix_11_oracle=best(full_table,"reward"),matrix_native9=best(full_table,"t_score"),
                matrix_chain=best(full_table,"chain_score"),matrix_hist9=best(full_table,"historical9"),
                matrix_hist9plusChain=best(full_table,"historical9plusChain"))
        for key,arm in choices.items():
            summaries.append(dict(seed=seed,case=case,period=period,rule=key,action=arm["arm"],
               distinct_matrices=point["distinct"],requests=sum(point["requests_per_window"]),
               reward_gain=arm["reward"]-ref["reward"],ms_delta=arm["ms"]-ref["ms"],
               fee_delta=arm["fee"]-ref["fee"],regret=(choices["matrix_11_oracle"] if key.startswith("matrix_") else choices["expanded_oracle"])["reward"]-arm["reward"],
               severe=arm["severe"],censored=arm["censored"],dropped=arm["dropped"],terminal=arm["terminal"]))
    for name,out in (("menu_choices.csv",summaries),("menu_all_actions.csv",actions)):
        with (args.menus/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies",type=Path,required=True)
    p.add_argument("--menus",type=Path,required=True)
    args=p.parse_args()
    score(args)
