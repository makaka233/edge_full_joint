"""Audit matched demand and publish raw physical outcomes for deployment training."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.S_LEARNED.paired_report import load_arm, read, write
from research.D_LEARNED.evaluate import HOLDOUTS, PRIMARY_GS, PRIMARY_PERIODS
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import PROJECT

SEEDS = (20261113, 20261117)
SUPPORTED_ENDPOINTS = (PRIMARY_GS, 368, 4400, 5040)
PRICE = read(PROJECT / "configs" / "experiment.json")["cost_model"]["delay_weight"]


def check_reward(reward, e2e_seconds, holding, switching):
    np.testing.assert_allclose(reward, -(PRICE * e2e_seconds + holding + switching), atol=1e-9, rtol=0)


def training_windows(study, seed, until):
    worker = study / "training" / "workers" / "paired" / str(seed)
    episodes = study / "training" / "episodes" / "paired" / str(seed) / "training"
    rows = []
    for source in sorted(episodes.glob("*.json")):
        data = read(source)
        for r in data["rows"]:
            gs = r["training_gs"]
            if gs > until:
                continue
            rows.append(dict(seed=seed, training_gs=gs,
                phase="D/S warmup" if gs <= 64 else "D/S autonomous block",
                case=data["meta"]["case_id"], period=r["period"], action=r["action"], requests=r["requests"],
                completed_by_deadline=r["completed_by_deadline"], censored=r["censored"], drops=r["dropped"],
                backlog_out=r["backlog_out"], mean_ms=r["penalized_e2e_ms"], reward=r["raw_reward"],
                holding=r["holding_cost"], switching=r["switch_or_initial_cost"]))
    for path in sorted(worker.glob("timing.*.jsonl")):
        cycle = int(path.stem.split(".")[1])
        for line in path.read_bytes().splitlines():
            r = json.loads(line)
            p = r["period"]
            if cycle == 0 and p <= 32:
                gs, phase = 64+p, "T shadow"
            elif cycle == 0:
                gs, phase = 64+p+8*((p-33)//8), "T autonomous"
            else:
                gs, phase = 368+(cycle-1)*336+p+8*((p-1)//8), "T autonomous"
            if gs > until:
                continue
            rows.append(dict(seed=seed, training_gs=gs, phase=phase,
                case=f"EXP115.20261113.T.{cycle}", period=p, action=r["action"], requests=r["requests"],
                completed_by_deadline=r["requests"]-r["censored"], censored=r["censored"], drops=r["drops"],
                backlog_out=r["backlog_out"], mean_ms=1000*r["e2e_penalized"], reward=r["reward_raw"],
                holding=r["holding_cost"], switching=r["switch_cost"]))
    rows.sort(key=lambda r:r["training_gs"])
    if [r["training_gs"] for r in rows] != list(range(1, until+1)):
        raise ValueError(f"{seed}: training receipts do not cover every primary physical window once")
    for r in rows:
        check_reward(r["reward"], r["mean_ms"]/1000, r["holding"], r["switching"])
    return rows


def paired(case, seed, left, right, left_arm, right_arm, fixed):
    lm, lr, lp = left_arm
    rm, rr, rp = right_arm
    identical_t = sum(x["action"]==y["action"] for x,y in zip(lr,rr,strict=True))
    if fixed:
        if [r["action"] for r in lr] != ["BOOTSTRAP"]+["REDEPLOY"]*(len(lr)-1):
            raise ValueError("Fixed command sequence differs")
        if identical_t != len(lr) or any(lp["hashes"][k]!=rp["hashes"][k] for k in lp["hashes"] if k!="D"):
            raise ValueError("D ablation altered timing commands or another module")
    return dict(case=case, seed=seed, measured=left, reference=right, periods=len(lr), same_commands=identical_t,
                different_candidates=sum(x['candidate_matrix']!=y['candidate_matrix'] for x,y in zip(lr,rr,strict=True)),
                different_active=sum(x['active_matrix']!=y['active_matrix'] for x,y in zip(lr,rr,strict=True)),
                mean_delta_ms=1000*(lm["task_penalized"]-rm["task_penalized"]),
                p99_delta_ms=1000*(lm["p99"]-rm["p99"]), reward_delta=lm["reward"]-rm["reward"],
                fees_delta=lm["total"]-rm["total"], censored_delta=lm["censored"]-rm["censored"],
                winning_latency_windows=sum(x["e2e_penalized"] < y["e2e_penalized"] for x,y in zip(lr,rr,strict=True)))


def available_legacy(legacy, seeds, endpoint):
    if legacy is None:
        return {seed: [] for seed in seeds}
    snapshot_dir = legacy / "snapshots"
    matches = {seed: [gs for gs in sorted({PRIMARY_GS, endpoint})
                      if (snapshot_dir / str(seed) / f"{gs}.pt").is_file()] for seed in seeds}
    if not any(matches.values()):
        raise ValueError("Legacy path has no matched 176 GS or endpoint snapshot for these seeds")
    return matches


def valid_seeds(seeds):
    values = tuple(seeds)
    if not values or len(values) != len(set(values)) or any(seed not in range(20261113,20261118) for seed in values):
        raise ValueError("Choose distinct registered network seeds in the range 20261113..20261117")
    return values


def charts(root, summaries, training, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ("#0072b2", "#009e73", "#cc79a7", "#555555", "#d55e00")
    color = {seed: colors[seed-20261113] for seed in seeds}
    groups = (("mean_ms", "Mean penalized E2E (ms, log scale)"),
              ("reward", "Mean raw reward (symmetric-log scale)"))
    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for col, (demand,index) in enumerate(HOLDOUTS):
        case = f"{demand}.test.{index}"
        for seed in seeds:
            run = sorted((r for r in summaries if r["arm"] == f'joint{r["gs"]}'
                          and r["case"] == case and r["seed"] == seed), key=lambda r: r["gs"])
            for axis, (key,title) in zip(axes[:,col],groups,strict=True):
                axis.plot([r["gs"] for r in run], [r[key] for r in run], color=color[seed], marker="o", label=str(seed))
                axis.set_ylabel(title)
                axis.set_xlabel("Factual training GS")
                axis.grid(alpha=.22)
        axes[0,col].set_title(f"Demand {demand}, index {index}")
        axes[0,col].set_yscale("log")
        axes[1,col].set_yscale("symlog",linthresh=4)
    axes[0,0].legend()
    fig.savefig(root/"heldout_curves.png",dpi=155)
    plt.close(fig)
    fig,axes = plt.subplots(2,1,figsize=(11,6),sharex=True,layout="constrained")
    for seed in seeds:
        rows = [r for r in training if r["seed"]==seed]
        for ax, (key,label) in zip(axes,groups,strict=True):
            ax.plot([r["training_gs"] for r in rows],[r[key] for r in rows],
                    lw=.85,alpha=.8,color=color[seed],label=str(seed))
            ax.set_ylabel(label.replace("Mean raw", "Raw window"))
            ax.grid(alpha=.22)
    for ax in axes:
        for step in (64,96):
            ax.axvline(step,color=".4",ls=":",lw=1)
    axes[0].set_yscale("log")
    axes[1].set_yscale("symlog",linthresh=4)
    axes[0].legend()
    axes[1].set_xlabel("Factual training GS (phase boundaries at 64 and 96)")
    fig.savefig(root/"training_curves.png",dpi=155)
    for ax,label in zip(axes,("Mean penalized E2E (ms, linear scale)", "Raw window reward (linear scale)"),strict=True):
        ax.set_yscale("linear")
        ax.set_ylabel(label)
    fig.savefig(root/"training_curves_linear.png",dpi=155)
    plt.close(fig)


def report(study, holdout, output, endpoint, legacy=None, historical=False, seeds=SEEDS):
    seeds = valid_seeds(seeds)
    legacy_points = available_legacy(legacy,seeds,endpoint)
    output.mkdir(parents=True,exist_ok=False)
    training,summaries,windows,comparisons=[],[],[],[]
    for seed in seeds:
        training.extend(training_windows(study,seed,endpoint))
    if legacy is not None:
        former = [r for seed in seeds if legacy_points[seed]
                  for r in training_windows(legacy,seed,max(legacy_points[seed]))]
        write(output/"legacy_training_windows.csv",former)
    for demand,index in HOLDOUTS:
        case=f"{demand}.test.{index}"
        flow_ref=None
        for seed in seeds:
            names=[f"joint{x}" for x in sorted({0,96,PRIMARY_GS,endpoint})]
            endpoints=sorted({PRIMARY_GS,endpoint})
            for gs in endpoints:
                names.extend([f"fixed{gs}",f"initialD_final{gs}"])
                if historical:
                    names.append(f"historical192_final{gs}")
            for gs in legacy_points[seed]:
                names.extend([f"matchedLegacyD{gs}",f"legacy_joint{gs}"])
            arms={}
            for name in names:
                folder=holdout/str(seed)/case/name
                m,flow,periods,_=load_arm(folder)
                reg=read(folder/"registration.json")
                if (reg["case"]["id"],reg["periods"],reg["base"]["seed"]) != (f'EXP115.{case}',PRIMARY_PERIODS,seed):
                    raise ValueError(f"{folder}: protocol identity differs")
                if flow_ref is None:
                    flow_ref=flow
                if flow_ref!=flow:
                    raise ValueError("Holdout demand or request identities differ by arm or seed")
                arms[name]=(m,periods,reg)
                summaries.append(dict(case=case,seed=seed,arm=name,gs=reg["base"]["training_gs"],
                    donor_gs=reg["deployment"]["training_gs"],timing=reg["timing"],
                    requests=m["requests"],mean_ms=1000*m["task_penalized"],p99_ms=1000*m["p99"],
                    reward=m["reward"],fees=m["total"],completed=m["completed"],censored=m["censored"],
                    dropped=m["dropped"],terminal=m["terminal"],severe=m["severe"],
                    changes=m["changes"],mean_active_replicas=float(np.mean([sum(r["active_replicas"]) for r in periods])),
                    request_sha256=flow["request_identity_sha256"],
                    D_sha256=reg["hashes"]["D"],D_head_sha256=reg["deployment"]["head_sha256"],
                    S_sha256=reg["hashes"]["S_online"],T_sha256=reg["hashes"]["T"]))
                for row in periods:
                    check_reward(row["reward_raw"],row["e2e_penalized"],row["holding_cost"],row["switch_cost"])
                    windows.append(dict(case=case,seed=seed,arm=name,**row))
            for gs in endpoints:
                for ref in ("joint0","joint96"):
                    comparisons.append(paired(case,seed,f"joint{gs}",ref,arms[f"joint{gs}"],arms[ref],False))
                refs = [f"initialD_final{gs}"]
                if historical:
                    refs.append(f"historical192_final{gs}")
                for ref in refs:
                    comparisons.append(paired(case,seed,f"fixed{gs}",ref,arms[f"fixed{gs}"],arms[ref],True))
            for gs in legacy_points[seed]:
                measured, ref = f"fixed{gs}", f"matchedLegacyD{gs}"
                comparisons.append(paired(case,seed,measured,ref,arms[measured],arms[ref],True))
                measured, ref = f"joint{gs}", f"legacy_joint{gs}"
                comparisons.append(paired(case,seed,measured,ref,arms[measured],arms[ref],False))
    write(output/"training_windows.csv",training)
    write(output/"evaluation_windows.csv",windows)
    write(output/"evaluation_summary.csv",summaries)
    write(output/"paired_differences.csv",comparisons)
    save(output/"summary.json",dict(endpoint=endpoint,primary_gs=PRIMARY_GS,holdout_windows=PRIMARY_PERIODS,
         seeds=seeds,legacy_matched_gs_by_seed=legacy_points,summaries=summaries,paired_differences=comparisons))
    charts(output,summaries,training,seeds)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",type=Path,required=True)
    cli.add_argument("--holdout",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--endpoint",type=int,default=PRIMARY_GS,choices=SUPPORTED_ENDPOINTS)
    cli.add_argument("--legacy",type=Path,help="Equal-budget old location + outcome scheduler training root")
    cli.add_argument("--historical",action="store_true",help="Include separately trained 192 GS location references")
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=cli.parse_args()
    report(args.study,args.holdout,args.output,args.endpoint,args.legacy,args.historical,args.seeds)
