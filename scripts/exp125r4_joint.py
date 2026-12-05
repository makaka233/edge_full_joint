"""Prepare and explicitly authorize a fixed, two-seed continuous smoke study."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from scripts import exp125_train as joint
from scripts import exp124_train as engine
from scripts.exp125r4_calibrate import ROOT as CALIBRATION
from edge_d.world import stable_seed

ROOT = CALIBRATION / "joint"
DOC = Path("research/EXP125R4/JOINT_PROTOCOL.md")
POLICY_SEEDS = (20350111, 20350112)
DEMAND_SEEDS = (20350211, 20350212)


def world_case(seed, train):
    label = "train" if train else "test"
    identity = lambda field: stable_seed("EXP125R4", seed, label, field)
    return dict(id=f"EXP125R4.{label}.{seed}",seed=seed,part=label,index=0,slots=168,
        training_start=0,split="train" if train else "holdout",
        population=identity("population"),scene=identity("scene"),decoder=identity("decoder"),
        traffic=identity("traffic"),lifecycle=dict(plan_seed=identity("plan"),mode="stable",offset=0))


def registration(calibration, calibration_sha, candidate):
    jobs = {}
    for seed, demand in zip(POLICY_SEEDS,DEMAND_SEEDS,strict=True):
        jobs[f"train.{seed}"] = dict(seed=seed,train=True,steps=168,case=world_case(seed,True))
        for checkpoint in (0,168):
            jobs[f"eval.{seed}.gs{checkpoint}"] = dict(seed=seed, train=False, steps=25,
                checkpoint=checkpoint,case=world_case(demand,False))
    return dict(experiment="EXP125R4",stage="bounded_joint",jobs=jobs,
        job_caps={job:cfg["steps"] for job,cfg in jobs.items()},hard_cap_gs=436,
        candidate=candidate,calibration_sha256=calibration_sha,
        calibration_passed=calibration.get("passed") is True,doc_sha256=engine.sha(DOC))


def seal():
    dest = ROOT/"protocol.json"
    if dest.exists():
        raise FileExistsError("Preserve the existing training preregistration")
    calibration = CALIBRATION/"calibration.json"
    source = Path("runs/results/EXP115/protocol.json")
    protocol = registration(engine.read(calibration),engine.sha(calibration),engine.read(source)["candidate"])
    protocol["world_source_sha256"] = engine.sha(source)
    engine.write(dest,protocol)
    paths = [Path(__file__),DOC,Path(joint.__file__),Path(engine.__file__),source]
    paths += list(Path("edge_d/_engine").rglob("*.py")) + list(Path("edge_joint").glob("*.py"))
    engine.write(ROOT/"execution_seal.json",dict(protocol_sha256=engine.sha(dest),
        files={p.as_posix():engine.sha(p) for p in paths}))


def authorize_step(root, protocol, job, train):
    if Path(root) != ROOT:
        raise PermissionError("Bounded study must use its own output directory")
    if not (ROOT/"authorization.json").is_file():
        raise PermissionError("The two-seed physical training budget has not been authorized")
    authorization = engine.read(ROOT/"authorization.json")
    assert authorization["physical_GS_authorized"] == protocol["hard_cap_gs"] == 436
    assert protocol["calibration_passed"] is True
    assert protocol["calibration_sha256"] == engine.sha(CALIBRATION/"calibration.json")
    assert authorization["execution_seal_sha256"] == engine.verify_execution()
    assert bool(train) == protocol["jobs"][job]["train"]
    assert sum(protocol["job_caps"].values()) == 436


def checkpoint_path(seed, gs):
    return ROOT/"models"/f"{seed}.gs{gs}.pt"


def save_model(learner, seed, gs):
    path = checkpoint_path(seed,gs)
    if not path.exists():
        engine.io.publish(path, dict(gs=gs, seed=seed, state=learner.state(), hashes=learner.hashes()))
    else:
        saved = torch.load(path,map_location="cpu",weights_only=False)
        assert saved["hashes"] == learner.hashes()
    return path


def execute(job, cfg, protocol, smoke=False):
    train = cfg["train"]
    authorize_step(ROOT,protocol,job,train)
    target = ROOT/"jobs"/f"{job}.json"
    if target.exists():
        return engine.read(target)
    seed = cfg["seed"]
    learner = joint.Learners(seed)
    recovery = ROOT/"recovery"/f"{job}.pt"
    if recovery.exists():
        s = joint.restore_recovery(job,learner)
    else:
        budget_path = ROOT/"physical_budget.json"
        if budget_path.exists() and engine.read(budget_path)["jobs"].get(job,0):
            raise RuntimeError("A charged attempt without a valid recovery point cannot restart")
        if train:
            checkpoint = save_model(learner,seed,0)
            assert learner.gs == learner.d_updates == learner.value.updates == learner.s.updates == 0
        else:
            checkpoint = checkpoint_path(seed,cfg["checkpoint"])
            stored = torch.load(checkpoint,map_location="cpu",weights_only=False)
            assert stored["seed"] == seed and stored["gs"] == cfg["checkpoint"]
            learner.restore(stored["state"])
            learner.value.reset_prediction_history()
            learner.drng = np.random.default_rng(stable_seed("EXP125R4",seed,"eval-D"))
        s = engine.new_world(cfg["case"],protocol)
        learner.begin_world(s)
        engine.write(ROOT/"initialization"/f"{job}.json",dict(seed=seed,case=cfg["case"],
            parameter_hashes=learner.hashes(),checkpoint_sha256=engine.sha(checkpoint),
            trained_checkpoint=bool(not train and cfg["checkpoint"])))
    params = learner.hashes()
    tick = time.perf_counter()
    if smoke and not train:
        raise ValueError("Smoke uses the first eight periods of a registered training job")
    stop = 8 if smoke else cfg["steps"]
    while s["period"] <= stop:
        prepared = joint.prepare(s,learner,train)
        joint.physical_step(s,learner,prepared,job,train)
        terminal = s["period"] == 169
        if train and (len(learner.pending)==8 or terminal):
            joint.update_macro(s,learner,job,terminal)
        if (s["period"]-1)%8==0 or s["period"]==cfg["steps"]+1:
            joint.save_recovery(job,s,learner)
            engine.write(ROOT/"training_progress"/f"{job}.json",dict(periods=s["period"]-1,counts=learner.counts(),
                seconds_since_resume=time.perf_counter()-tick))
    if smoke:
        assert learner.d_updates>=1 and learner.value.updates>=1
        verdict = dict(job=job,completed_periods=s["period"]-1,counts=learner.counts(),
            second_per_gs=(time.perf_counter()-tick)/max(1,s["period"]-1),
            S_update_pending=bool(learner.s.update_due),
            seconds_this_invocation=time.perf_counter()-tick)
        engine.write(ROOT/"smoke.json",verdict)
        print(verdict,flush=True)
        return verdict
    out = engine.result(s)
    if train:
        assert learner.gs==168 and not learner.pending
        assert learner.d_updates==learner.value.updates==21 and learner.s.updates>0
        weight = engine.GAMMA ** np.arange(168)
        original = float(weight @ [row["reward_raw"] for row in s["rows"]])
        causal = float(weight @ [row["rho"] for row in s["rows"]])
        assert abs(original-causal) < 1e-7 * max(1.,abs(original))
        credit = learner.s.assert_credit_identity()
        assert np.isclose(original,credit["discounted_publications"],rtol=1e-7,atol=1e-7)
        path = save_model(learner,seed,168)
        engine.io.publish(ROOT/"models"/f"{seed}.last.pt",dict(gs=168,seed=seed,
            state=learner.state(),hashes=learner.hashes()))
        out.update(credit_error=causal-original,S_credit=credit,checkpoint_sha256=engine.sha(path))
    else:
        assert learner.hashes()==params and len(out["rows"])==24 and not out["true_terminal"]
    out.update(job=job,train=train,counts=learner.counts(),hashes=learner.hashes())
    engine.write(target,out)
    return out


def run(job=None, smoke=False):
    protocol = engine.read(ROOT/"protocol.json")
    selected = [job] if job else list(protocol["jobs"])
    for name in selected:
        execute(name,protocol["jobs"][name],protocol,smoke)
    if job is None:
        comparisons = {}
        for seed in POLICY_SEEDS:
            left = engine.read(ROOT/"jobs"/f"eval.{seed}.gs0.json")
            right = engine.read(ROOT/"jobs"/f"eval.{seed}.gs168.json")
            assert left["request_identity"]==right["request_identity"]
            metrics = ("reward_sum","task_e2e","task_penalized","p99","holding","switch","censored")
            comparisons[str(seed)] = {key:right["metrics"][key]-left["metrics"][key] for key in metrics
                                      if left["metrics"].get(key) is not None and right["metrics"].get(key) is not None}
        engine.write(ROOT/"paired_evaluation.json",comparisons)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("seal","run"))
    parser.add_argument("--job")
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.smoke and (args.phase!="run" or not args.job):
        parser.error("--smoke requires run and a single --job")
    joint.ROOT = ROOT
    joint.EXPERIMENT = "EXP125R4"
    joint.configure()
    with engine.worker_lock():
        engine.write_guard()
        seal() if args.phase=="seal" else run(args.job,args.smoke)
