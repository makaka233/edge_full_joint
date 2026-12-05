"""EXP122 read-only S replay census. Zero simulation GS; no optimizer updates.

Run from the existing project root: python -m scripts.exp122_s_audit
Outputs only runs/results/EXP122/s_audit/. Does not construct an environment.
P3 values here are reconstructed float32-observation proxies, not causal labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from edge_s.agent import SchedulingAgent, resource_advantage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/results/EXP122/s_audit"
SOURCE = ["edge_s/agent.py", "edge_d/_engine/edge_rl/agents.py",
          "edge_d/_engine/edge_rl/replay.py", "edge_d/_engine/edge_rl/physics.py",
          "edge_joint/adaptive_training.py", "edge_joint/matched_service.py",
          "configs/world.json", "configs/experiment.json"]
P3REF = "comparison/deterministic-scheduling:comparison/deterministic_scheduling/method.py"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def tensor_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def obs_estimates(obs):
    """P3 algebra over sufficient aggregates; float32 source loses raw precision."""
    x = np.asarray(obs, dtype=np.float64)
    transfer = x[..., 5] + np.expm1(x[..., 18])
    available = np.expm1(x[..., 16]) + np.expm1(x[..., 17])
    compute = 2 * x[..., 8] / (20 * x[..., 0])
    return np.maximum(transfer, available) + compute, transfer, available, compute


@torch.no_grad()
def live_decision_record(sim, request, agent, obs, mask):
    """Read-only diagnostic hook at scheduler entry, BEFORE action reservation.

    Caller must snapshot/restore the complete simulator graph + RNG externally.
    This function neither advances time nor selects an action for the simulator.
    The raw estimator matches P3REF; it is only a comparison, never a label.
    """
    stage=int(sim.c.services[request.arrival.service][request.index])
    raw=dict(cpu_capacity=[float(r.capacity) for r in sim.cpu],
             cpu_remaining=[float(r.outstanding()) for r in sim.cpu],
             cpu_committed_inflight=np.asarray(sim.inflight_cpu,dtype=float).tolist(),
             link_capacity=[float(r.capacity) for r in sim.wired],
             link_remaining=[float(r.outstanding()) for r in sim.wired],
             routes=[list(map(int,r)) for r in sim.w.routes[request.source]],
             task_work=float(sim.w.stages[stage,0]),input_mbit=float(sim.w.stages[stage,1]))
    scores=[]
    for node in range(len(mask)):
        transfer=sum((raw["link_remaining"][k]+raw["input_mbit"])/raw["link_capacity"][k]
                     for k in raw["routes"][node])
        available=(raw["cpu_remaining"][node]+raw["cpu_committed_inflight"][node])/raw["cpu_capacity"][node]
        compute=raw["task_work"]/raw["cpu_capacity"][node]
        scores.append(max(transfer,available)+compute)
    mask=np.asarray(mask,bool);x=torch.as_tensor(np.asarray(obs)[None])
    q=agent.team_q(x)[0].numpy();t=agent.team_q(x,True)[0].numpy()
    prior=resource_advantage(x,agent.c.latency_ref_seconds)[0].numpy()
    proxy,transfer,available,_=obs_estimates(np.asarray(obs))
    legal=np.flatnonzero(mask);node=int(legal[np.argmax(q[legal])]);p3=int(min(legal,key=lambda i:(scores[i],i)))
    return dict(request_id=int(request.id),user=int(request.arrival.user),time=float(sim.now),
        stage=stage,source=int(request.source),service=int(request.arrival.service),legal=legal.tolist(),
        s_node=node,p3_node=p3,prior_node=int(legal[np.argmax(prior[legal])]),
        target_node=int(legal[np.argmax(t[legal])]),q=q.tolist(),target_q=t.tolist(),prior_q=prior.tolist(),
        raw_current_work=raw,raw_p3_scores=scores,p3_obs_proxy=proxy.tolist(),
        p3_proxy_max_abs_error=float(abs(np.asarray(scores)-proxy).max()),
        p3_proxy_same_action=bool(p3==legal[np.argmin(proxy[legal])]),
        cpu_available_chosen=float(available[node]),transfer_chosen=float(transfer[node]),
        cpu_available_max_legal=float(available[legal].max()),transfer_max_legal=float(transfer[legal].max()),
        observation_sha256=hashlib.sha256(np.asarray(obs).tobytes()).hexdigest())


def mechanism_checks():
    # Not physical evidence: verify our algebra against raw-current-work formula.
    rng = np.random.default_rng(122001)
    cap = rng.uniform(1, 20, (100, 32))
    cpu = rng.uniform(0, 5, (100, 32)); inflight = rng.uniform(0, 4, (100, 32))
    linkcap = rng.uniform(1, 50, (100, 104)); linkwork = rng.uniform(0, 20, (100, 104))
    work = rng.uniform(.1, 3, (100, 1)); size = rng.uniform(.1, 3, (100, 1))
    incidence = rng.random((100, 32, 104)) < .04
    raw_transfer = (incidence * ((linkwork + size) / linkcap)[:, None, :]).sum(-1)
    raw_available = (cpu + inflight) / cap
    expected = np.maximum(raw_transfer, raw_available) + work / cap
    obs = np.zeros((100, 32, 24), np.float32)
    obs[..., 0] = cap / 20; obs[..., 8] = work / 2
    obs[..., 5] = (incidence * (size / linkcap)[:, None, :]).sum(-1)
    obs[..., 16] = np.log1p(cpu / cap); obs[..., 17] = np.log1p(inflight / cap)
    obs[..., 18] = np.log1p((incidence * (linkwork / linkcap)[:, None, :]).sum(-1))
    actual = obs_estimates(obs)[0]
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-6)
    # Ranking counterexample: same CPU own service .1, legal nodes A and B.
    # A transfer=.2, available=.2 => sum=.5,max=.3; B=.3,0=>sum=.4,max=.4.
    a = np.zeros((1, 2, 24), np.float32)
    a[..., 0] = .5; a[..., 8] = .5; a[..., 7] = 1
    a[0, :, 5] = [.2, .3]; a[0, :, 16] = np.log1p([.2, 0])
    prior = resource_advantage(torch.from_numpy(a), 1).numpy()
    assert prior.argmax(-1).item() == 1 and obs_estimates(a)[0].argmin(-1).item() == 0
    return dict(synthetic_algebra_cases=3200, max_abs_error=float(abs(actual-expected).max()),
                prior_P3_ranking_counterexample=dict(transfer=[.2, .3], available=[.2, 0],
                compute=[.1, .1], sum=[.5, .4], max=[.3, .4]), physical_gs=0)


def stats(a):
    a = np.asarray(a)
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), mean=float(a.mean()), min=float(a.min()), max=float(a.max()),
                p01=float(np.quantile(a, .01)), p10=float(np.quantile(a, .1)),
                median=float(np.median(a)), p90=float(np.quantile(a, .9)),
                p99=float(np.quantile(a, .99)))


def top(values, mask):
    return np.where(mask, values, -np.inf).argmax(-1)


def summary(a, select=None):
    select = np.ones(len(a["s_action"]), bool) if select is None else select
    if not select.any():
        return dict(n=0)
    take = lambda k: a[k][select]
    disagree = take("s_action") != take("p3_proxy_action")
    return dict(n=int(select.sum()),
        legal_count=stats(take("legal_count")),
        S_vs_P3_proxy_rate=float(disagree.mean()),
        prior_vs_P3_proxy_rate=float((take("prior_action") != take("p3_proxy_action")).mean()),
        S_vs_prior_rate=float((take("s_action") != take("prior_action")).mean()),
        combined_vs_neural_rate=float((take("s_action") != take("neural_action")).mean()),
        online_vs_target_rate=float((take("s_action") != take("target_action")).mean()),
        behavior_vs_current_greedy_rate=float((take("behavior_action") != take("s_action")).mean()),
        neural_vs_P3_proxy_rate=float((take("neural_action") != take("p3_proxy_action")).mean()),
        q_margin=stats(take("q_margin")),
        q_margin_lt_1e_3=float((take("q_margin") < .001).mean()),
        q_margin_lt_1e_2=float((take("q_margin") < .01).mean()),
        disagree_q_gap_S_P3=stats(take("q_gap_S_P3")[disagree]),
        proxy_excess_S_seconds=stats(take("proxy_excess_S_seconds")),
        proxy_excess_on_disagreement=stats(take("proxy_excess_S_seconds")[disagree]),
        td_abs=stats(abs(take("td"))), td_signed=stats(take("td")),
        reward=stats(take("reward")), cpu_available_chosen=stats(take("cpu_available_chosen")),
        transfer_chosen=stats(take("transfer_chosen")))


@torch.no_grad()
def census(path, seed, checkpoint):
    started = time.perf_counter()
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = saved["state"]; cols = state["sreplay"]["columns"]
    agent = SchedulingAgent(seed, resource_q_prior=True)
    agent.load_state_dict(state["s"])
    agent.online.eval(); agent.target.eval()
    before = [tensor_digest(agent.online.state_dict()), tensor_digest(agent.target.state_dict())]
    data = {k: v.numpy() for k, v in cols.items() if k not in ("obs", "next_obs")}
    n = len(cols["action"]); chunks = []
    for start in range(0, n, 256):
        sl = slice(start, start + 256); x = cols["obs"][sl]; nx = cols["next_obs"][sl]
        neural = agent.online(x); prior = resource_advantage(x, agent.c.latency_ref_seconds)
        q = agent.team_q(x); target = agent.team_q(x, True)
        mask = cols["mask"][sl]; nm = cols["next_mask"][sl]
        next_a = agent.team_q(nx).masked_fill(~nm, -1e9).argmax(-1)
        next_v = agent.team_q(nx, True).gather(1, next_a[:, None]).squeeze(1)
        y = cols["reward"][sl].float() + agent.c.gamma_s * (~cols["terminated"][sl]).float() * next_v
        chosen = q.gather(1, cols["action"][sl, None]).squeeze(1)
        p3, transfer, available, compute = obs_estimates(x.numpy())
        chunks.append(dict(q=q.numpy(), target=target.numpy(), neural=neural.numpy(), prior=prior.numpy(),
                          p3_proxy=p3.astype(np.float32), transfer=transfer, available=available,
                          td=(y-chosen).numpy(), td_target=y.numpy(),
                          global_stage=np.rint(x[:, 0, 11].numpy()*27).astype(np.int64)))
    a = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    mask = data["mask"]; rows = np.arange(n)
    a.update(behavior_action=data["action"], reward=data["reward"], legal_count=mask.sum(-1),
             s_action=top(a["q"], mask), target_action=top(a["target"], mask),
             neural_action=top(a["neural"], mask), prior_action=top(a["prior"], mask),
             p3_proxy_action=top(-a["p3_proxy"], mask),
             age_ds_gs=state["steps"]-data["collection_step"],
             policy_version_lag=agent.version-data["version"])
    order = np.sort(np.where(mask, a["q"], -np.inf), axis=-1)
    # Single-action margin is structurally uninformative; mark zero and report count.
    a["q_margin"] = np.where(a["legal_count"] > 1, order[:, -1]-order[:, -2], 0)
    a["q_gap_S_P3"] = a["q"][rows,a["s_action"]]-a["q"][rows,a["p3_proxy_action"]]
    a["proxy_excess_S_seconds"] = a["p3_proxy"][rows,a["s_action"]]-a["p3_proxy"][rows,a["p3_proxy_action"]]
    a["cpu_available_chosen"] = a["available"][rows, a["s_action"]]
    a["transfer_chosen"] = a["transfer"][rows, a["s_action"]]
    a["cpu_available_max_legal"] = np.where(mask, a["available"], 0).max(-1)
    a["transfer_max_legal"] = np.where(mask, a["transfer"], 0).max(-1)
    result = summary(a)
    result.update(seed=seed, checkpoint=checkpoint, path=path.relative_to(ROOT).as_posix(),
        checkpoint_sha256=sha(path), identity=saved["identity"], training_gs=saved.get("training_gs"),
        steps_ds=state["steps"], S_updates=agent.updates, S_version=agent.version,
        S_actions=state["s_actions"], parameter_count=sum(t.numel() for t in agent.online.parameters()),
        online_tensor_sha256=before[0], target_tensor_sha256=before[1],
        replay_ring_position=state["sreplay"]["position"],
        replay_age_ds_gs=stats(a["age_ds_gs"]), version_lag=stats(a["policy_version_lag"]),
        unique_versions=int(len(np.unique(data["version"]))),
        terminated_fraction=float(data["terminated"].mean()), truncated_fraction=float(data["truncated"].mean()),
        observation_mask_matches=bool(torch.equal(cols["obs"][:, :, 7]>.5, cols["mask"])),
        illegal_behavior_count=int((~mask[rows,data["action"]]).sum()),
        replay_unique_requests=int(len(np.unique(np.column_stack((data["collection_step"]-data["window_index"],data["request_id"])),axis=0))),
        config=dict(gamma=agent.c.gamma_s, tau=agent.c.tau, lr=agent.c.learning_rate,
                    latency_ref_seconds=agent.c.latency_ref_seconds,resource_q_prior=True),
        limitations=["Training replay, not held-out formal evaluation decisions",
          "All entries censused; bounded FIFO retains only latest 25000 completed stage transitions",
          "P3 proxy reconstructed from float32 observations; no raw resource queues retained here",
          "Proxy excess and TD residual are not physical regret or true optimal action values",
          "Stored action includes epsilon exploration and older policy versions",
          "Replay entries share requests and periods; no independent-sample significance claims"])
    result["by_global_stage"] = {str(k):summary(a,a["global_stage"]==k) for k in np.unique(a["global_stage"])}
    stage_service = {stage: service for service, chain in enumerate(agent.c.services) for stage in chain}
    a["service"] = np.array([stage_service[int(stage)] for stage in a["global_stage"]])
    result["by_service"] = {str(k):summary(a,a["service"]==k) for k in np.unique(a["service"])}
    result["by_pressure"] = {}
    for key in ("cpu_available_chosen", "transfer_chosen", "cpu_available_max_legal", "transfer_max_legal"):
        values=a[key]
        # Fixed seconds thresholds; descriptive strata registered before any census results.
        for label, include in (("lt_0.05", values<.05), ("0.05_to_0.5",(values>=.05)&(values<.5)),
                               ("ge_0.5", values>=.5)):
            result["by_pressure"][f"{key}:{label}"] = summary(a,include)
    result["by_age_ds_gs"] = {str(k):summary(a,a["age_ds_gs"]==k) for k in np.unique(a["age_ds_gs"])}
    after = [tensor_digest(agent.online.state_dict()), tensor_digest(agent.target.state_dict())]
    assert before == after and agent.updates == state["s"]["updates"]
    assert agent.version == state["s"]["version"] and agent.actions == 0
    assert not any(t.grad is not None for t in agent.online.parameters())
    result.update(read_only_parameters_verified=True, elapsed_seconds=time.perf_counter()-started, physical_gs=0)
    a.update({k: v for k,v in data.items() if k not in a})
    np.savez_compressed(OUT/f"seed{seed}_{checkpoint}_census.npz", **a)
    write(OUT/f"seed{seed}_{checkpoint}_summary.json", result)
    return result


def historical():
    results=[]
    for seed in (20261113,20261117):
        path=ROOT/f"runs/results/EXP117/counterfactual.{seed}/result.json"
        x=json.loads(path.read_text(encoding="utf8")); b=x["branches"]; s=b["q_node"]; p=b["work_node"]
        assert s["focal"]==p["focal"] and s["request_identity"]==p["request_identity"]
        results.append(dict(seed=seed,source=str(path.relative_to(ROOT)),sha256=sha(path),
            matching_focal_state=True,matching_exogenous_identity=True,
            P3_minus_S_focal_ms=1000*(p["focus_seconds"]-s["focus_seconds"]),
            P3_minus_S_peer_total_penalized_seconds=p["peer_penalty_seconds"]-s["peer_penalty_seconds"],
            P3_minus_S_cohort_penalized_e2e_ms=1000*(p["settled_penalized_e2e"]-s["settled_penalized_e2e"]),
            P3_minus_S_reward=p["settled_reward"]-s["settled_reward"],
            requests=s["settled_requests"],focal=s["focal"],horizon=x["horizon"],selection=x["selected"],
            original_physical_gs=x["physical_gs"],new_physical_gs=0))
    return results


def plots(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=[f'{x["seed"]}\n{x["checkpoint"]}' for x in results]
    fig,ax=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    keys=("S_vs_P3_proxy_rate","S_vs_prior_rate","online_vs_target_rate")
    for panel,key in zip(ax,keys):
        panel.bar(labels,[100*x[key] for x in results]);panel.set_ylabel("% decisions")
        panel.set_title(key.replace("_"," "));panel.tick_params(axis="x",labelsize=8)
    fig.suptitle("EXP122: full saved training Replay census; zero new physical GS")
    fig.savefig(OUT/"ranking_disagreements.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for x in results:
        label=f'{x["seed"]}/{x["checkpoint"]}'
        with np.load(OUT/f'seed{x["seed"]}_{x["checkpoint"]}_census.npz') as data:
            for panel,key in zip(ax,("q_margin","td")):
                values=np.sort(data[key] if key=="q_margin" else abs(data[key]))
                panel.plot(values,np.arange(1,len(values)+1)/len(values),label=label)
    for panel,title in zip(ax,("Combined Q top-two legal margin","Absolute one-step TD residual")):
        panel.set_xscale("symlog",linthresh=1e-4);panel.set_title(title);panel.set_ylabel("Empirical CDF, all entries")
        panel.legend(fontsize=7)
    fig.savefig(OUT/"q_margin_td_cdf.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    hist=historical(); labels=[str(x["seed"]) for x in hist]
    ax[0].bar(labels,[x["P3_minus_S_focal_ms"] for x in hist]);ax[0].set_ylabel("Focal E2E: P3 minus S (ms)")
    ax[1].bar(labels,[x["P3_minus_S_peer_total_penalized_seconds"] for x in hist]);ax[1].set_ylabel("Peer total penalty: P3 minus S (s)")
    for panel in ax:panel.axhline(0,color="black",lw=.8)
    fig.suptitle("EXP117 historical same-state actions: two selected disagreements, not win-rate evidence")
    fig.savefig(OUT/"historical_same_state_S.png",dpi=160);plt.close(fig)


def supplement():
    """Post-census descriptive partition and algebra checks; no raw census changes."""
    from edge_d._engine.edge_rl.cpu_allocation import cpu_rates
    evidence=[]
    for seed in (20261113,20261117):
        for checkpoint in ("best","last"):
            path=OUT/f"seed{seed}_{checkpoint}_census.npz"
            with np.load(path) as a:
                s,p,h=a["s_action"],a["p3_proxy_action"],a["prior_action"]
                evidence.append(dict(seed=seed,checkpoint=checkpoint,n=len(s),source_sha256=sha(path),
                    all_agree=int(((s==p)&(p==h)).sum()),
                    S_leaves_prior_P3_agreement=int(((p==h)&(s!=p)).sum()),
                    S_matches_P3_when_prior_differs=int(((p!=h)&(s==p)).sum()),
                    S_follows_prior_when_P3_differs=int(((p!=h)&(s==h)).sum()),
                    all_three_different=int(((p!=h)&(s!=p)&(s!=h)).sum())))
    reference=json.loads((ROOT/"runs/results/EXP114/resource_tables.json").read_text(encoding="utf8"))["cpu_reference_work"]
    rates=[cpu_rates(w,10.,"finish_pf",reference).tolist() for w in ([.2,.8,.1],[.5,.5,.1])]
    assert rates[0][-1]!=rates[1][-1]
    with np.load(OUT/"seed20261117_best_census.npz") as a,np.load(OUT/"seed20261117_last_census.npz") as b:
        duplicate=all(np.array_equal(a[k],b[k]) for k in a.files)
    best_metadata={}
    for seed in (20261113,20261117):
        path=ROOT/f"runs/results/EXP115/multi/seed{seed}/models/best.pt"
        x=torch.load(path,map_location="cpu",weights_only=False)
        best_metadata[str(seed)]=dict(validation=x["validation"],checkpoint_sha256=sha(path),
            note="Best checkpoints store training_gs under validation, not at outer top level; census field was null")
    out=dict(script_sha256=sha(Path(__file__)),census_protocol_sha256=sha(OUT/"protocol.json"),
        additional_physical_gs=0,additional_gradients=0,descriptive_post_census=True,
        proxy_ranking_partitions=evidence,seed17_best_last_all_census_arrays_equal=duplicate,
        best_checkpoint_metadata=best_metadata,
        finish_pf_aggregate_alias=dict(reference_work=reference,cpu_capacity=10,
            original_job_remaining_A=[.2,.8],original_job_remaining_B=[.5,.5],
            both_job_counts=2,both_outstanding_work=1.,incoming_task_remaining=.1,
            rates_A=rates[0],rates_B=rates[1],
            caveat="Algebraic information-loss witness, not a saved reachable full physical state or causal performance trial"),
        stage_discount_ranking_counterexample=dict(gamma=.99,stage_times_A=[1.,0.],stage_times_B=[0.,1.005],
            undiscounted_A=1.,undiscounted_B=1.005,discounted_A=1.,discounted_B=.99495,
            caveat="Analytical objective counterexample; no claim these two trajectories occurred in benchmark"))
    write(OUT/"post_census_mechanisms.json",out)
    histories=[]
    for seed in (20261113,20261117):
        rows=[];manifest={}
        for path in sorted((ROOT/f"runs/results/EXP115/multi/seed{seed}/compact").glob("DS.*.json")):
            x=json.loads(path.read_text(encoding="utf8"));manifest[path.name]=sha(path)
            rows.append(dict(run=x["run"],excluded=x["changes"]["s_unfinished_expiry_excluded"],
                admitted=x["changes"]["admitted_to_replay"],
                residual=x["rows"][-1].get("residual_requests"),censored=x["metrics"].get("censored"),
                S_updates=x["changes"]["s_updates_this_episode"]))
        assert len(rows)==672
        histories.append(dict(seed=seed,episodes=len(rows),
            excluded_total=sum(r["excluded"] for r in rows),
            episodes_with_excluded=sum(r["excluded"]>0 for r in rows),
            censored_total=sum(r["censored"] or 0 for r in rows),
            S_updates=sum(r["S_updates"] for r in rows),
            excluded_rows=[r for r in rows if r["excluded"] or r["censored"]],input_sha256=manifest))
    write(OUT/"historical_failure_credit.json",dict(physical_gs=0,gradient_updates=0,results=histories))


def formal_log_census():
    import gzip
    inputs={}
    for seed in (20261113,20261117):
        folder=ROOT/f"runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.proposed.{seed}"
        inputs[str(seed)]={name:sha(folder/name) for name in ("decisions.jsonl.gz","summary.json")}
    write(OUT/"formal_log_protocol.json",dict(physical_gs=0,gradients=0,input_sha256=inputs,
        scope="Every formal P1 recorded S decision, both historical benchmark seeds; no outcome filtering",
        pressure="Historical high/low request-volume grouping, not actual CPU/link backlog",
        script_sha256=sha(Path(__file__))))
    results=[]
    for seed in (20261113,20261117):
        folder=ROOT/f"runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.proposed.{seed}"
        benchmark=json.loads((folder/"summary.json").read_text(encoding="utf8"))
        demand=[r['requests'] for r in benchmark['rows']];median=float(np.median(demand));items=[]
        with gzip.open(folder/"decisions.jsonl.gz","rt",encoding="utf8") as stream:
            for line in stream:
                r=json.loads(line);q=dict(r['legal_Q']);values=sorted(q.values())
                assert set(q)==set(r['legal']) and q[r['node']]==max(values)
                period=min(int(r['time']//24),167)
                items.append([r['request'],r['stage'],r['service'],period+1,r['node'],r['estimated_best'],
                    len(q),values[-1]-values[-2] if len(q)>1 else 0.,
                    q[r['node']]-q[r['estimated_best']],r['chosen_estimate']-r['minimum_estimate'],
                    int(demand[period]>median)])
        a=np.asarray(items);different=a[:,4]!=a[:,5]
        result=dict(seed=seed,decisions=len(a),disagree=int(different.sum()),rate=float(different.mean()),
                    legal_count=stats(a[:,6]),margin=stats(a[:,7]),disagree_q_gap=stats(a[different,8]),
                    disagree_proxy_excess_seconds=stats(a[different,9]),
                    by_service={str(int(k)):dict(n=int((a[:,2]==k).sum()),
                        disagree=int((different&(a[:,2]==k)).sum())) for k in np.unique(a[:,2])},
                    by_global_stage={str(int(k)):dict(n=int((a[:,1]==k).sum()),
                        disagree=int((different&(a[:,1]==k)).sum())) for k in np.unique(a[:,1])},
                    by_request_volume={name:dict(n=int((a[:,10]==k).sum()),
                        disagree=int((different&(a[:,10]==k)).sum())) for name,k in [('low',0),('high',1)]},
                    raw_current_work_available=False,full_observation_available=False,
                    limitations="Logged legal online Q and P3 chosen/minimum estimates only; no target Q/raw queue/job graph")
        np.savez_compressed(OUT/f"formal_seed{seed}_decision_census.npz",values=a,
            columns=np.array(['request','stage','service','period','S_node','P3_node','legal_count','Q_margin','Q_gap_S_P3','P3_proxy_excess_seconds','high_request_volume']))
        assert inputs[str(seed)]=={name:sha(folder/name) for name in inputs[str(seed)]}
        results.append(result)
    write(OUT/"formal_decision_census.json",dict(results=results,physical_gs=0,gradients=0,source_unchanged=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--plots-only",action="store_true")
    parser.add_argument("--supplement-only",action="store_true")
    parser.add_argument("--formal-only",action="store_true")
    args=parser.parse_args();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    if args.supplement_only:
        supplement();return
    if args.formal_only:
        formal_log_census();return
    paths=[(ROOT/f"runs/results/EXP115/multi/seed{seed}/models/{name}.pt",seed,name)
           for seed in (20261113,20261117) for name in ("best","last")]
    if args.plots_only:
        results=[json.loads((OUT/f"seed{seed}_{name}_summary.json").read_text(encoding="utf8")) for _,seed,name in paths]
        plots(results);return
    if (OUT/"protocol.json").exists():
        raise FileExistsError("Existing census is immutable; use --plots-only or preregister a separate rerun path")
    protected={str(path.relative_to(ROOT)):sha(path) for path,_,_ in paths}
    source={p:sha(ROOT/p) for p in SOURCE}
    p3bytes=subprocess.check_output(["git","show",P3REF],cwd=ROOT)
    protocol=dict(experiment="EXP122-S-zero-GS",created_unix=time.time(),
        source_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        scope="Census every row of all four mature best/last S Replay snapshots; no outcome-based selection",
        input_checkpoints=protected,source_files=source,script_sha256=sha(Path(__file__)),
        p3_git_reference=P3REF,p3_source_sha256=hashlib.sha256(p3bytes).hexdigest(),
        pressure_bins_seconds=[0,.05,.5],physical_gs=0,gradient_updates=0,
        score_semantics="P3 float32-observation reconstruction; raw CPU/link state not stored in Replay",
        posthoc_tests=False,mechanism_checks=mechanism_checks())
    write(OUT/"protocol.json",protocol)
    results=[]
    for path,seed,name in paths:
        result=census(path,seed,name);results.append(result)
        print(json.dumps({k:result[k] for k in ("seed","checkpoint","n","S_vs_P3_proxy_rate",
              "S_vs_prior_rate","online_vs_target_rate","elapsed_seconds")}),flush=True)
    write(OUT/"historical_counterfactuals.json",historical())
    # Compare tensor identity separately from .pt container identity.
    duplicates=[dict(a=f'{a["seed"]}/{a["checkpoint"]}',b=f'{b["seed"]}/{b["checkpoint"]}')
        for i,a in enumerate(results) for b in results[i+1:]
        if a["online_tensor_sha256"]==b["online_tensor_sha256"] and a["target_tensor_sha256"]==b["target_tensor_sha256"]]
    after={p:sha(ROOT/p) for p in protected};source_after={p:sha(ROOT/p) for p in source}
    assert protected==after and source==source_after
    write(OUT/"protection_after.json",dict(input_checkpoints=after,source_files=source_after,
        all_unchanged=True,duplicate_S_tensor_pairs=duplicates,physical_gs=0,gradient_updates=0))
    plots(results)


if __name__ == "__main__":
    main()
