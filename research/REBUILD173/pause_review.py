"""Low-priority, read-only diagnostics on two completed REBUILD173 tasks.

No policy rolls, backward passes, simulator calls or writes to the training run.
Run from the checkout with python -B -m research.REBUILD173.pause_review RUN_DIR.
Output is a JSON summary on stdout.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
if os.name == "nt":
    import ctypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x40)

import numpy as np
import torch

from agents.deployment.policy import Action, AgentD
from agents.deployment.learner import Learner, contrast_score


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_stats(path, task, records):
    rows = [r for r in records if r["event"] == "period" and r["task"] == task]
    check(len(rows) == 168 and rows[-1]["done"] and not rows[-1]["pending"], "missing settlement")
    costs = np.array([r["cost"] for r in rows])
    pending = np.array([r["boundary_pending"] for r in rows])
    counts = np.array([r["copies"] for r in rows])
    gt = np.cumsum(costs[::-1])[::-1] / 1.e8
    grad = [r for r in records if r["event"] == "gradient"][task-1]
    check(math.isclose(gt.mean(), grad["mean_mc"]), "MC differs")
    observed = 0.
    ps, layouts, loads, busy, saved, traces = [], [], [], [], [], []
    for j, r in enumerate(rows, 1):
        fname = path / f"task{task:03}_period{j:03}.npz"
        traces.append(digest(fname))
        with np.load(fname) as f:
            a, order, mask, y = f["layout"], f["order"], f["masks"], f["feedback"]
            check(j == r["period"] and f["t"] == j-1 and f["cost"] == r["cost"], "trace")
            check(hashlib.sha256(a.tobytes()).hexdigest() == r["action_sha256"], "layout hash")
            check(np.array_equal(np.sort(order), np.arange(704)), "order")
            check(np.isin(a, (0, 1)).all() and np.array_equal(a.sum(1), r["copies"])
                  and a.any(1).all() and (a.T @ f["stages"][:, -2:] <= f["nodes"][:, 1:]).all(),
                  "illegal layout")
            check(np.isin(mask, (1, 2, 3)).all() and ((mask >> a.ravel()[order]) & 1).all(), "mask")
            check(np.isfinite(y).all() and y.shape == (3296,) and not y[:704][a.ravel()==0].any(),
                  "current assignments")
            if layouts:
                check(np.array_equal(f["previous"], layouts[-1]), "previous layout")
                check(np.array_equal(f["prior_feedback"], prior), "previous measurements")
                check(np.allclose(f["residual"], prior[-168:], atol=1.e-7, rtol=0.), "residual")
            check(r["arrived"] == r["completed"] + r["pending"], "request count")
            observed += r["cost"]
            check(math.isclose(observed, r["delay"]+r["age"], rel_tol=1.e-7), "physical clock")
            prior = y
            layouts.append(a)
            ell = f["logits"][mask == 3]
            p = 1/(1+np.exp(-ell))
            check(len(p)==r["free"], "free count")
            ps.append(p)
            loads.append(y[-168:].reshape(-1))
            busy.append(y[2992:3128]/7200)
            saved.append(r["conditional_entropy"])
    p = np.concatenate(ps)
    loads, busy = np.stack(loads), np.stack(busy)
    groups = [loads[:,:32], loads[:,32:64], loads[:,64:]]
    ranks = np.argsort(-costs)
    peak = int(pending.argmax())
    streak = best = 0
    for n in pending:
        streak = streak+1 if n >= 100000 else 0
        best = max(streak,best)
    return dict(task=task, seed=next(r["physical_seed"] for r in records
                                     if r["event"]=="task_start" and r["task"]==task),
                delay=observed/rows[-1]["arrived"], area=observed, count=rows[-1]["arrived"],
                pending_quantiles=np.quantile(pending,[.5,.9,.95,1]).tolist(), peak_t=peak+1,
                large=int(sum(pending>=100000)), large_streak=best,
                top10_share=costs[ranks[:10]].sum()/observed, top_periods=(ranks[:5]+1).tolist(),
                end_pending=int(pending[-1]), settle_seconds=rows[-1]["time"]-1209600,
                tail_share=rows[-1]["tail"]/observed,
                mean_residual_s=[float(g.sum(1).mean()) for g in groups],
                resources_busy_99=[float((b>=.99).sum(1).mean()) for b in (busy[:,:32],busy[:,32:])],
                busiest_backlog_node=int(groups[0].mean(0).argmax()),
                busiest_backlog_link=int(groups[2].mean(0).argmax()),
                mc_early_mid_late=gt.reshape(3,-1).mean(1).tolist(),
                ratio_avg_V_to_G=grad["mean_value"]/grad["mean_mc"],
                zero_mse=np.mean(gt**2),conditional_mse_vs_zero=grad["conditional_mse"]/np.mean(gt**2),
                free=int(p.size), mean_p=p.mean(), extreme_fraction=np.mean((p<.05)|(p>.95)),
                rel_entropy=sum(saved)/(p.size*math.log(2)), total_copies=counts.sum(1).mean(),
                hamming=np.count_nonzero(np.diff(np.array(layouts),axis=0),axis=(1,2)).mean(),
                gradient=grad,sha256_of_trace_hashes=hashlib.sha256("".join(traces).encode()).hexdigest())


def check_snapshots(path, meta):
    models, hashes, changes, steps = [], {}, [], []
    for i, file in enumerate(("init.pt", "task001.pt", "task002.pt")):
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            rec = torch.load(path/file, map_location="cpu", weights_only=True)
        check(rec["task"] == i and rec["meta"]["revision"] == meta["revision"], "version mismatch")
        model = AgentD()
        model.load_state_dict(rec["model"], strict=True)
        learner = Learner(model)
        step_counts = {}
        for key in ("actor_opt", "physics_opt", "value_opt"):
            opt = getattr(learner, key)
            opt.load_state_dict(rec[key])
            step_counts[key] = sorted(set(int(v["step"]) for v in opt.state.values()))
            check(not i or step_counts[key]==[i], "optimizer step")
            check(all(torch.isfinite(v).all() for state in opt.state.values()
                      for v in state.values() if torch.is_tensor(v)), "invalid moments")
        steps.append(step_counts)
        check(all(torch.isfinite(p).all() for p in model.parameters()), "invalid weights")
        hashes[file] = digest(path/file)
        models.append(model.eval())
    for name in ("actor", "physics", "critic"):
        vec = [torch.nn.utils.parameters_to_vector(getattr(m,name).parameters()).double() for m in models]
        d1, d2 = vec[1]-vec[0], vec[2]-vec[1]
        changes.append(dict(module=name, l2=[d1.norm().item(),d2.norm().item()],
                            relative=[(d1.norm()/vec[0].norm()).item(),(d2.norm()/vec[1].norm()).item()],
                            cosine=torch.nn.functional.cosine_similarity(d1,d2,dim=0).item()))
    return models,hashes,steps,changes


def probes(path, task, models):
    # Fixed positions across the task. No selection on loss or backlog.
    samples = (1,25,49,73,97,121,145,168)
    routes = np.load(path/f"task{task:03d}_routes.npy")
    rows = []
    for t in samples:
        with np.load(path/f"task{task:03d}_period{t:03d}.npz") as z:
            data = dict(z)
        action = Action(**{k:data.pop(k) for k in ("layout","masks","order","logits")})
        data.pop("cost")
        y = torch.from_numpy(data.pop("feedback")).float()/models[0].physics.encoder.units
        data.update(routes=routes, t=t-1)
        _, bits, ids = action.unpack()
        p = torch.from_numpy(action.logits)[ids].sigmoid()
        a = bits[ids].double()-p
        results = [net.replay(data,action,values=True) for net in models]
        base = results[task-1]
        check((base[0].double()-torch.from_numpy(action.logits)[ids]).abs().max()<2e-5,"old logits")
        out=[]
        for ell,v,dc,m,d in results:
            score = contrast_score(base[3],d,y,a,p*(1.-p))
            mse = (m+a[:,None]*d-y).square().mean()
            q=ell.double().sigmoid()
            out.append([float(v.mean()),float(mse),float((q-p).abs().mean()),
                        float((q-p).mean()),float(dc.abs().mean()), *score.tolist()])
        rows.append(out)
    return dict(periods=samples,columns=["V","physical_mse","abs_dp","signed_dp","abs_dG",
                                         "dispatch","links","busy","residual"],
                mean_by_snapshot=np.mean(rows,axis=0).tolist())


@torch.no_grad()
def review(path):
    torch.set_num_threads(1)
    meta=json.loads((path/"manifest.json").read_text(encoding="utf8"))
    events=[json.loads(line) for line in (path/"events.jsonl").read_text().splitlines()]
    check(events[-1]["event"]=="finished" and events[-1]["tasks"]==2, "run incomplete")
    models,hashes,steps,changes=check_snapshots(path,meta)
    tasks=[task_stats(path,i,events) for i in [1,2]]
    candidates=[e for e in events if e["event"]=="candidate"]
    result=dict(revision=meta["revision"],run=meta["run"],last_task=2,paused=True,
                next_task_seed_if_continued=meta["seed"]+2,sha256=hashes,
                events_hash=digest(path/"events.jsonl"),steps=steps,delta=changes,
                pooled_delay=sum(t["area"] for t in tasks)/sum(t["count"] for t in tasks),
                tasks=tasks,candidates=candidates,finished=events[-1],
                probes=[probes(path,i,models) for i in [1,2]])
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    review(parser.parse_args().run)
