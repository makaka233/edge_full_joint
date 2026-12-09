"""Read-only secondary analysis of the existing 33e4063 physical experiment CSVs.
No new training or physical simulation is performed by this script.
Usage: python -m research.ENV_REBUILD_NEXT.reanalysis --repo . --output /tmp/next.json
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def sign(x, tol=1e-8):
    return (x>tol)-(x< -tol)

def analyze(repo):
    base=repo/"research"/"ENV_REBUILD_AUDIT"
    t=rows(base/"R2_AGENT_CONTRIBUTIONS"/"timing_counterfactual.csv")
    d=rows(base/"R2_AGENT_CONTRIBUTIONS"/"d_policy_decoding_audit.csv")
    s=rows(base/"R2_AGENT_CONTRIBUTIONS"/"scheduler_effect_decomposition.csv")
    v=rows(base/"R1_PLACEMENT_VALUE"/"paired_differences.csv")
    groups={}
    horizons=(2,8,16,32)
    for r in t:
        key=(r["seed"],r["index"],r["period"])
        h=int(r["horizon"])
        if h in groups.setdefault(key,{}):raise ValueError("Duplicate T horizon")
        groups[key][h]=r
    if len(groups)==0 or any(set(g)!=set(horizons) for g in groups.values()):
        raise ValueError("Incomplete T states/horizon sweep")
    out={"provenance":{"base":"33e406355638a50b787c9523c8ed84a10ee8d32b",
        "type":"REANALYSIS_OF_PRIOR_PHYSICAL_DATA","new_physical_windows":0,
        "new_training_gs":0,"rows":{"T":len(t),"D":len(d),"S":len(s),"R1":len(v)}}}
    unchanged=sum(next(iter(g.values()))["old"]==next(iter(g.values()))["candidate"] for g in groups.values())
    tt={"distinct_states":len(groups),"unchanged_candidates":unchanged,
        "changed_candidates":len(groups)-unchanged,"horizons":{},"sign_flips":[]}
    for key,g in groups.items():
        signs=[sign(float(g[h]["causal_delta"])) for h in horizons]
        if len(set(signs))>1:
            tt["sign_flips"].append({"state":list(key),
                "reward_delta":{str(h):float(g[h]["causal_delta"]) for h in horizons}})
    for h in horizons:
        data=[g[h] for g in groups.values()]
        wrong=[r for r in data if (int(r["action"])==1 and sign(float(r["causal_delta"]))==-1) or
            (int(r["action"])==0 and sign(float(r["causal_delta"]))==1)]
        tt["horizons"][str(h)]={"n":len(data),
            "actual_redeploy":sum(int(r["action"]) for r in data),
            "positive":sum(sign(float(r["causal_delta"]))==1 for r in data),
            "negative":sum(sign(float(r["causal_delta"]))==-1 for r in data),
            "ties":sum(sign(float(r["causal_delta"]))==0 for r in data),
            "missed":sum(int(r["action"])==0 and sign(float(r["causal_delta"]))==1 for r in data),
            "wrong_redeploy":sum(int(r["action"])==1 and sign(float(r["causal_delta"]))==-1 for r in data),
            "sum_conditional_abs_regret":sum(abs(float(r["causal_delta"])) for r in wrong)}
    out["T"]=tt
    dyn=[{"seed":r["seed"],"demand":r["index"],
        "delta_reward":float(r["delta_reward_sum"]),
        "delta_e2e_ms":float(r["delta_e2e_ms"])}
        for r in v if r["arm"].endswith("_online_current")]
    out["dynamic_vs_in_sample_static"]={"n":len(dyn),"wins":sum(r["delta_reward"]>0 for r in dyn),
        "pairs":dyn,"caveat":"Static A chosen using evaluation demand; offline finite search is not an optimum bound"}
    by={}
    for r in d:by.setdefault((r["seed"],r["index"]),{})[r["arm"]]=r
    out["D"]=[]
    for (seed,index),g in sorted(by.items()):
        a,b=g["D0_mean"],g["D704_mean"]
        out["D"].append({"seed":seed,"demand":index,
            "initial_replicas":int(a["replicas"]),"mature_replicas":int(b["replicas"]),
            "initial_ms":float(a["ms"]),"mature_ms":float(b["ms"]),
            "gain_ms":float(a["ms"])-float(b["ms"])})
    ss=[r for r in s if r["checkpoint"]=="704" and r["metric"]=="task_penalized"]
    out["S_decomposition"]={"n":len(ss),
        "prior_ms_mean":mean(float(r["prior_gain"]) for r in ss),
        "weights_ms_mean":mean(float(r["weight_gain_at_matched_temperature"]) for r in ss),
        "temperature_ms_mean":mean(float(r["temperature_exit_gain"]) for r in ss),
        "caveat":"Path-dependent additive contrast, not universal independent causal proportions"}
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    content=json.dumps(analyze(a.repo),ensure_ascii=False,indent=2)+"\n"
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(content,encoding="utf-8")
    else:print(content)

if __name__=="__main__":main()
