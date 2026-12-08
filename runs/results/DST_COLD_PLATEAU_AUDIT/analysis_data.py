"""Read-only accounting of saved cold-start training/evaluation records. No physical GS."""
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path("runs/results/DST_cold_v2_4400")
CONTROL = Path("runs/results/DST_cold_v2_validation_4400")
OUT = Path("runs/results/DST_COLD_PLATEAU_AUDIT")
SEEDS = list(range(20261113, 20261118))


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]


def avg(seq):
    return st.mean(seq) if seq else None


def stat(rows):
    n = sum(r["requests"] for r in rows)
    return dict(windows=len(rows), requests=n,
        request_weighted_ms=sum(r["ms"]*r["requests"] for r in rows)/n,
        window_mean_ms=avg([r["ms"] for r in rows]),
        reward=avg([r["reward"] for r in rows]),
        holding=avg([r["holding"] for r in rows]),
        switching=avg([r["switching"] for r in rows]),
        average_requests=n/len(rows),
        worst_reward=min(r["reward"] for r in rows),
        censored=sum(r["censored"] for r in rows), drops=sum(r["drops"] for r in rows),
        phases=dict(Counter(r["phase"] for r in rows)))


def get_training(seed):
    rows = []
    for path in (ROOT/"training/episodes/paired"/str(seed)/"training").glob("*.json"):
        for r in read(path)["rows"]:
            rows.append(dict(gs=r["training_gs"], phase="DS", period=r["period"],
                reward=r["raw_reward"], ms=r["penalized_e2e_ms"], requests=r["requests"],
                holding=r["holding_cost"], switching=r["switch_or_initial_cost"],
                censored=r["censored"], drops=r["dropped"]))
    for path in (ROOT/"training/workers/paired"/str(seed)).glob("timing.*.jsonl"):
        cycle = int(path.stem.split(".")[1])
        for r in lines(path):
            p = r["period"]
            if cycle == 0 and p <= 32:
                gs, phase = 64+p, "T shadow"
            elif cycle == 0:
                gs, phase = 64+p+8*((p-33)//8), "T autonomous"
            else:
                gs, phase = 368+(cycle-1)*336+p+8*((p-1)//8), "T autonomous"
            rows.append(dict(gs=gs, phase=phase, period=p, reward=r["reward_raw"],
                ms=r["e2e_penalized"]*1000, requests=r["requests"],
                holding=r["holding_cost"], switching=r["switch_cost"],
                censored=r["censored"], drops=r["drops"]))
    rows.sort(key=lambda r:r["gs"])
    # Audit the recoverable common endpoint; the post-checkpoint tail may be partial.
    settled = [r for r in rows if r["gs"] <= 2384]
    assert [r["gs"] for r in settled] == list(range(1,2385)), seed
    error = max(abs(r["reward"] + .01*r["ms"] + r["holding"] + r["switching"]) for r in settled)
    assert error < 1e-9, (seed, error)
    return settled, error


def main():
    all_rows, errors, updates, matrices = [], {}, [], []
    bins = [(1,32),(33,64),(65,96),(97,368),(369,704),(705,1040),(1041,1376),(1377,1712),(1713,2048),(2049,2384)]
    training_bins = []
    for seed in SEEDS:
        rows,error = get_training(seed)
        errors[str(seed)] = error
        all_rows.extend(dict(seed=seed,**r) for r in rows)
        for a,b in bins:
            for phase in [None,"DS","T shadow","T autonomous"]:
                subset=[r for r in rows if a<=r["gs"]<=b and (phase is None or r["phase"]==phase)]
                if subset:
                    training_bins.append(dict(seed=seed,start=a,end=b,selected_phase=phase,**stat(subset)))
        worker=ROOT/"training/workers/paired"/str(seed)
        records=[r for r in lines(worker/"updates.jsonl")
                 if r["counts"]["steps"]+r["cycle"]*168+r["period"] <= 2384]
        for segment in (records[:20],records[-20:]):
            native=[r["native_update"] for r in segment if r.get("native_update")]
            timing=[r["t_paired_log"] for r in segment if r.get("t_paired_log")]
            updates.append(dict(seed=seed,segment="first20" if segment==records[:20] else "last20",
                native_updates=len(native),
                d_gradient_mean=avg([r["d_gradient"] for r in native]),
                d_parameter_change_mean=avg([r["d_change"] for r in native]),
                s_parameter_change_mean=avg([r["s_change"] for r in native]),
                s_loss_mean=avg([r["s_loss"] for r in native]),
                d_advantage_mean=avg([r["d_actor_advantage_mae"] for r in native]),
                s_updates_per_native_episode=dict(Counter(r["s_updates_this_episode"] for r in native)),
                t_recorded_updates=sum(r["t_updates"] for r in segment),
                t_eligible_unique=dict(Counter(r.get("eligible_unique_transitions") for r in timing)),
                t_gradient_mean=avg([r["gradient"] for r in timing]),
                t_target_gap_abs_mean=avg([abs(r["paired_target_gap"]) for r in timing]),
                t_predicted_gap_abs_mean=avg([abs(r["paired_predicted_gap"]) for r in timing])))
        for path in sorted(worker.glob("timing.*.jsonl")):
            if int(path.stem.split(".")[1]) > 6:
                continue
            rr=lines(path)
            noninitial=[r for r in rr if r["period"]>1]
            matrices.append(dict(seed=seed,cycle=int(path.stem.split(".")[1]),windows=len(rr),
                commands=dict(Counter(r["action"] for r in noninitial)),
                changed=sum(r["old_matrix"]!=r["active_matrix"] for r in noninitial),
                candidate_equals_old=sum(r["candidate_matrix"]==r["old_matrix"] for r in noninitial),
                unique_candidates=len({r["candidate_matrix"] for r in rr}),
                unique_active=len({r["active_matrix"] for r in rr})))
    interim=read(CONTROL/"interim_evaluation/summary.json")
    matched=read(CONTROL/"matched_previous_1712/summary.json")
    frozen=[dict(r) for r in interim["paired_seed_means"]]
    for r in matched["case_means"]:
        if r["arm"]=="current_1712":
            frozen.append(dict(gs=1712,case=r["case"],seeds=5,penalized_ms=r["penalized_ms"],
                p99_ms=r["p99_ms"],reward=r["reward"],total_cost=r["cost"]))
    frozen.sort(key=lambda r:(r["case"],r["gs"]))
    changes=[]
    for case in sorted({r["case"] for r in frozen}):
        dd={r["gs"]:r for r in frozen if r["case"]==case}
        for a,b in [(0,32),(32,704),(704,1712)]:
            x,y=dd[a],dd[b]
            changes.append(dict(case=case,start=a,end=b,
                latency_improvement_ms=x["penalized_ms"]-y["penalized_ms"],
                latency_improvement_percent=100*(x["penalized_ms"]-y["penalized_ms"])/x["penalized_ms"],
                reward_improvement=y["reward"]-x["reward"],cost_change=y["total_cost"]-x["total_cost"]))
    means=[]
    for a,b in bins:
        for phase in (None,"DS","T shadow","T autonomous"):
            rr=[r for r in training_bins if (r["start"],r["end"],r["selected_phase"])==(a,b,phase)]
            if rr:
                means.append(dict(start=a,end=b,phase=phase,
                    **{k:avg([r[k] for r in rr]) for k in ("reward","request_weighted_ms","window_mean_ms","holding","switching","average_requests","windows")}))
    hashes={}
    for case in sorted({r["case"] for r in interim["per_seed"]}):
        hashes[case]=sorted({r["request_sha256"] for r in interim["per_seed"] if r["case"]==case}|
            {r["request_sha256"] for r in matched["per_seed"] if r["case"]==case and r["arm"]=="current_1712"})
        assert len(hashes[case])==1
    result=dict(source="2d86f127effbe9536f611ed1dc4d9065115ccd0e",physical_GS_added=0,
        audited_training_endpoint=2384,training_windows=len(all_rows),reward_max_abs_errors=errors,
        frozen_request_hashes=hashes,frozen_means=frozen,frozen_changes=changes,
        training_bin_means=means,training_per_seed=training_bins,update_segments=updates,timing_matrices=matrices,
        limitations=["Frozen tests here are two 16-period historical streams, not 168-period generalization.",
            "Training bins contain different request streams, so between-bin differences are descriptive, not causal.",
            "Only first T update in each batch has detailed gradient fields in saved update receipt.",
            "No checkpoint load, new simulation, model mutation, or new training in this audit."])
    OUT.mkdir(exist_ok=True)
    (OUT/"analysis_data.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(training_windows=len(all_rows), max_reward_error=max(errors.values()),
                          frozen_points=len(frozen), physical_GS_added=0)))


if __name__=="__main__":
    main()
