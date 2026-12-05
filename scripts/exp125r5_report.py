"""Read-only smoke validation and postprocessing for the sealed R4 joint run."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts import exp124_train as engine
from scripts import exp125_train as driver
from scripts.exp125r4_joint import ROOT, POLICY_SEEDS

DOC = Path("research/EXP125R5")
BASE = "09cc8a1e6f4a1d3b5bf06ffd7ed8c761ef6ccda2"


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def physical_rows(job):
    latest = {}
    raw = lines(ROOT/"raw_steps"/f"{job}.jsonl")
    for record in raw:
        for row in (record["previous_scored"],record["row"]):
            if row is not None:
                latest[row["period"]] = row
    return [latest[p] for p in sorted(latest)]


def pressure(row, resource):
    return sum(r["work_pending"] for r in row[resource])


def decoded(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value),dtype=np.uint8)).reshape(28,32)


def scheduling(job):
    path=ROOT/"stage_decisions"/f"{job}.jsonl.gz"
    actions=Counter()
    total=multi=0
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for record in map(json.loads,stream):
            if record["action"] not in record["legal"]:
                raise RuntimeError("Illegal S action")
            total+=1
            multi+=len(record["legal"])>1
            actions[(str(record["stage"]),str(record["action"]))]+=1
    return dict(total=total,multi_legal=multi,stage_node_counts=[[*key,n] for key,n in sorted(actions.items())])


def smoke():
    engine.ROOT=driver.ROOT=ROOT
    driver.EXPERIMENT="EXP125R4"
    torch.set_num_threads(1)
    job="train.20350111"
    budget=engine.read(ROOT/"physical_budget.json")
    assert budget["attempted"]==budget["completed"]==8
    rows=physical_rows(job)
    assert [r["period"] for r in rows]==list(range(1,9))
    assert all(r["conservation_error"]<1e-6 and r["capacity_error"]<1e-6 for r in rows)
    for r in rows:
        for field in ("active_matrix","D_candidate_matrix"):
            assert decoded(r[field]).any(axis=1).all()
    scored=[r for r in rows if "reward_raw" in r]
    assert len(scored)==7
    factor=engine.GAMMA ** np.arange(8)
    reward=np.asarray([r["reward_raw"] for r in scored])
    rho=np.asarray([r["rho"] for r in rows])
    error=float(factor @ rho+factor[-1]*(rows[-1]["holding_cost"]+rows[-1]["switch_cost"])-factor[:7] @ reward)
    assert abs(error)<1e-7
    agent=driver.Learners(POLICY_SEEDS[0])
    restored=driver.restore_recovery(job,agent)
    updates=lines(ROOT/"updates"/f"{job}.jsonl")
    assert len(updates)==agent.d_updates==agent.value.updates==1 and updates[0]["D_parameter_delta"]>0
    assert agent.s.update_due or agent.s.updates>0
    assert restored["period"]==9 and restored["sim"].now==192
    e=restored["e"]
    for r in rows:
        for field in ("active_matrix","D_candidate_matrix"):
            assert np.all(decoded(r[field]).T@e.spec <= e.capacity+1e-8)
    result=engine.read(ROOT/"smoke.json")
    delays=[d for r in scored for d in r["completed_delays"]]
    result.update(scored_periods=7,settled_mean_reward=float(reward.mean()),
        mean_completed_ms=float(1000*np.mean(delays)), reward_identity_error=error,
        requests=sum(r["requests"] for r in scored),active_copies=[r["active_replicas"] for r in rows],
        actions=[r["action"] for r in rows],rho_max=max(r["D_capacity_audit"]["rho_with_committed"] for r in rows),
        peak_cpu_work=max(pressure(r,"cpu") for r in rows),peak_wired_work=max(pressure(r,"wired") for r in rows),
        schedule=scheduling(job),D_parameter_delta=updates[0]["D_parameter_delta"],
        D_gradient=updates[0]["D_gradient"],restored_from_gs=agent.gs,next_period=restored["period"])
    engine.write(ROOT/"smoke_verified.json",result)
    print({k:v for k,v in result.items() if k!="schedule"})


def summarize(job):
    rows=physical_rows(job)
    scored=[r for r in rows if "reward_raw" in r]
    updates_path=ROOT/"updates"/f"{job}.jsonl"
    updates=lines(updates_path) if updates_path.exists() else []
    s_path=ROOT/"s_updates"/f"{job}.jsonl"
    sched=scheduling(job)
    actions=[r["action"] for r in rows]
    longest=run=0
    for action in actions:
        run=run+1 if action=="KEEP" else 0
        longest=max(longest,run)
    series=[]
    for r in rows:
        q=r["q_macro"]
        candidate=decoded(r["D_candidate_matrix"])
        series.append(dict(period=r["period"],reward=r.get("reward_raw"),e2e=r.get("e2e_completed"),
            penalty_e2e=r.get("e2e_penalized"),p95=r.get("p95"),p99=r.get("p99"),
            requests=r.get("requests"),completed=r.get("completed"),censored=r.get("censored"),
            cpu_pending=pressure(r,"cpu"),wired_pending=pressure(r,"wired"),backlog=r["backlog_out"],
            holding=r["holding_cost"],switch=r["switch_cost"],replicas=r["active_replicas"],
            candidate_copies=int(candidate.sum()),candidate_per_stage=candidate.sum(1).tolist(),
            active_matrix=r["active_matrix"],candidate_matrix=r["D_candidate_matrix"],
            rho_cpu=r["D_capacity_audit"]["rho_with_committed"],action=r["action"],
            q_delta=float(q[1]-q[0]),rho=r["rho"],D_version=r["D_version"],T_version=r["T_version"],S_version=r["S_version"]))
    return dict(series=series,scored=len(scored),actions=Counter(actions),longest_KEEP=longest,
        T_actual_changes=sum(r["action"]!="BOOTSTRAP" and r["old_matrix"]!=r["active_matrix"] for r in rows),
        D_T_updates=updates, S_updates=lines(s_path) if s_path.exists() else [],
        scheduling=sched, worst_reward=min((r["reward_raw"] for r in scored),default=None))


def plots(by_job):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    directory=DOC/"figures"
    directory.mkdir(parents=True,exist_ok=True)
    for name,job in by_job.items():
        if not job["series"]:
            continue
        fig,axes=plt.subplots(4,2,figsize=(12,11),sharex=True)
        data=job["series"]
        for ax,keys in zip(axes.flat,(("reward",),("e2e","penalty_e2e","p99"),
                ("cpu_pending",),("wired_pending",),("backlog","censored"),
                ("holding","switch"),("replicas","candidate_copies"),("q_delta",))):
            for key in keys:
                x=[r["period"] for r in data]
                y=[float("nan") if r[key] is None else r[key] for r in data]
                ax.plot(x,y,lw=.8,label=key)
            ax.legend(loc="best")
        fig.suptitle(name+" | raw decision-period observations")
        fig.supxlabel("Decision period")
        fig.tight_layout()
        fig.savefig(directory/f"{name}.png",dpi=125)
        plt.close(fig)


def finish():
    engine.ROOT=ROOT
    budget=engine.read(ROOT/"physical_budget.json")
    summaries={}
    for path in sorted((ROOT/"raw_steps").glob("*.jsonl")):
        summaries[path.stem]=summarize(path.stem)
    jobs={}
    for path in sorted((ROOT/"jobs").glob("*.json")):
        row=engine.read(path)
        jobs[path.stem]={k:row[k] for k in ("metrics","counts","hashes","train","true_terminal","request_identity")}
    complete=budget["attempted"]==budget["completed"]==436 and len(jobs)==6 and (ROOT/"paired_evaluation.json").exists()
    evidence=DOC/"evidence"
    evidence.mkdir(parents=True,exist_ok=True)
    report=dict(base=BASE,complete=complete,budget=budget,jobs=jobs,
        pairs=engine.read(ROOT/"paired_evaluation.json") if complete else {},
        model_and_raw_files={p.as_posix():dict(bytes=p.stat().st_size,sha256=engine.sha(p))
            for name in ("models","recovery","jobs","stage_decisions","stage_experience","raw_steps","updates","s_updates",
                         "macro_experience","credit_audit","credit_prefix","credit_publications","initialization","training_progress")
            for p in (ROOT/name).glob("*") if p.is_file()})
    (evidence/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    with gzip.open(evidence/"raw_analysis.json.gz","wt",encoding="utf8") as stream:
        json.dump(summaries,stream,allow_nan=False)
    plots(summaries)
    handoff(report,summaries)


def handoff(report, summaries):
    b=report["budget"]
    text=["# EXP125R5 双种子从零联合训练", "",
          f"基准 `{BASE}`。物理预算实耗 {b['attempted']}/436，确认完成 {b['completed']} GS。",
          "训练从随机初始化开始，烟测计入原 168 GS，每 8 GS 连续更新，评价使用封存的独立需求。",
          "原始逐周期曲线见 figures，请求、信用、完整部署及检查点 SHA 见 evidence。"]
    if not report["complete"]:
        text+=["","**未完成全部训练和评价。** 执行异常见后台状态与日志。保留已计费的物理周期。"]
    else:
        text+=["","| 种子 | 评价 Reward GS0→GS168 | 完成 E2E ms | P99 ms | 截尾 GS0→GS168 | D/S/T 更新 |",
               "|---|---:|---:|---:|---:|---:|"]
        for seed in POLICY_SEEDS:
            a=report["jobs"][f"eval.{seed}.gs0"]["metrics"]
            z=report["jobs"][f"eval.{seed}.gs168"]["metrics"]
            count=report["jobs"][f"train.{seed}"]["counts"]
            text.append(f"| {seed} | {a['reward_sum']:.3f} → {z['reward_sum']:.3f} | {1000*a['task_e2e']:.1f} → {1000*z['task_e2e']:.1f} | {1000*a['p99']:.1f} → {1000*z['p99']:.1f} | {a['censored']} → {z['censored']} | {count['D']}/{count['S']}/{count['T']} |")
        positive=all(p["reward_sum"]>0 and p["task_e2e"]<0 and p.get("censored",1)<=0 for p in report["pairs"].values())
        text+=["",f"双种子 Reward、完成 E2E 和截尾初步联合门槛 {'满足' if positive else '未满足'}。",
               "168 GS 的两点评价只用于可训练性和初步收益判断。"]
    for name,job in summaries.items():
        if not name.startswith("train"):
            continue
        data=job["series"]; gradients=job["D_T_updates"]; s=job["scheduling"]
        text+=["",f"{name} 的最差单期 Reward 为 {job['worst_reward']}。候选理想 CPU 负载率最大 {max(r['rho_cpu'] for r in data):.3f}。"
            f"实际运行副本 {min(r['replicas'] for r in data)}–{max(r['replicas'] for r in data)}。"
            f"最长 KEEP {job['longest_KEEP']} 周期，实际切换 {job['T_actual_changes']} 次，S 多合法节点 {s['multi_legal']}/{s['total']}，"
            f"D 裁剪 {sum(r['D_clipped'] for r in gradients)}/{len(gradients)} 次。"]
    text+=["","版本变化、候选承载率和真实压力用于定位可疑环节。每个状态只执行一种 T 动作，事实后继收益无法分辨未执行动作的效果。",
            "原始 E2E、尾部时延、积压和成本必须与平均 Reward 一并审查，尤其是独立评价跨种子结果。"]
    (DOC/"AI_RESEARCH_REVIEW.md").write_text("\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("smoke","finish"))
    args=parser.parse_args()
    smoke() if args.phase=="smoke" else finish()
