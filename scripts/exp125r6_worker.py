"""Private-root worker for the R5 algorithm. Imported only inside a spawn child."""
import os
from pathlib import Path
import random
import time
import warnings


def limit_threads():
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[key]="1"
    import scipy.optimize as opt
    milp, linprog = opt.milp, opt.linprog
    def limited_milp(*args, **kwargs):
        kwargs["options"] = dict(kwargs.get("options") or {},threads=1,parallel=False)
        return milp(*args,**kwargs)
    def limited_lp(*args, **kwargs):
        if kwargs.get("method","highs").startswith("highs"):
            kwargs["options"] = dict(kwargs.get("options") or {},threads=1,parallel=False)
        return linprog(*args,**kwargs)
    warnings.filterwarnings("ignore",message=r"Unrecognized options detected:.*threads")
    opt.milp, opt.linprog = limited_milp, limited_lp
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def authorize_step(root, protocol, job, train):
    from scripts import exp124_train as engine
    from scripts.exp125r6_parallel import ROOT, SEEDS, HARD_CAP
    root=Path(root)
    seed=protocol["seed"]
    if seed not in SEEDS or root.resolve()!=(ROOT/f"seed{seed}").resolve():
        raise PermissionError("Physical writes require the registered private seed root")
    auth=engine.read(ROOT/"authorization.json")
    manifest=engine.read(ROOT/"manifest.json")
    if (auth["physical_GS_authorized"]!=HARD_CAP or auth["manifest_sha256"]!=engine.sha(ROOT/"manifest.json")
        or auth["execution_seal_sha256_by_seed"][str(seed)]!=engine.sha(root/"execution_seal.json")
        or auth["execution_seal_sha256_by_seed"][str(seed)]!=manifest["execution_seal_sha256_by_seed"][str(seed)]
        or engine.read(root/"execution_seal.json")["protocol_sha256"]!=engine.sha(root/"protocol.json")
        or protocol["hard_cap_gs"]!=5390 or sum(protocol["job_caps"].values())!=5390
        or protocol["jobs"][job]["train"]!=bool(train)):
        raise PermissionError("Authorization, per-seed seal or budget differs from registration")
    if os.environ.get("EXP125R6_PHASE")=="smoke":
        if job!="train" or not train:
            raise PermissionError("Smoke only allows the first eight training decisions")
        budget=root/"physical_budget.json"
        if budget.exists() and engine.read(budget)["jobs"].get(job,0)>=8:
            raise PermissionError("Smoke budget exhausted")
    elif os.environ.get("EXP125R6_PHASE")!="formal":
        raise PermissionError("Missing worker invocation phase")


def expected_segment(gs):
    """Return the physical segment containing the next training decision."""
    if not 0<=gs<5040:
        raise ValueError("Invalid global GS")
    return gs//168


def rss():
    import ctypes
    from ctypes import wintypes
    if os.name!="nt":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    class Counters(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")]
    m=Counters()
    m.cb=ctypes.sizeof(m)
    kernel=ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    memory_info=ctypes.WinDLL("psapi").GetProcessMemoryInfo
    memory_info.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    memory_info.restype=wintypes.BOOL
    ok=memory_info(kernel.GetCurrentProcess(),ctypes.byref(m),m.cb)
    return int(m.PeakWorkingSetSize) if ok else None


def worker(root, seed, label):
    os.environ["EXP125R6_PHASE"]=label
    limit_threads()
    import torch
    from scripts import exp124_train as engine
    from scripts import exp125_train as joint
    root=Path(root)
    joint.ROOT=root
    joint.EXPERIMENT="EXP125R6"
    joint.configure()
    protocol=engine.read(root/"protocol.json")
    if protocol["seed"]!=seed:
        raise ValueError("Seed does not match root")
    from edge_d.world import stable_seed
    import numpy as np
    starter=stable_seed("EXP125R6-RNG",seed)
    random.seed(starter)
    np.random.seed(starter)
    torch.manual_seed(starter)
    with engine.worker_lock():
        engine.write_guard()
        engine.verify_execution()
        if label.startswith("probe_"):
            initial=joint.Learners(seed)
            s=engine.new_world(protocol["worlds"][0],protocol)
            initial.begin_world(s)
            first=joint.prepare(s,initial,True)
            engine.write(root/(label+".json"),dict(weights=initial.hashes(),candidate=first["candidate"],
                logp=first["logp"],latent=first["latent"],pressure=first["cpu_audit"]["rho_with_committed"]))
            return
        authorize_step(root,protocol,"train",True) if label=="smoke" else None
        started=time.perf_counter()
        started_cpu=time.process_time()
        learner=joint.Learners(seed)
        budget=root/"physical_budget.json"
        prior=engine.read(budget)["jobs"].get("train",0) if budget.exists() else 0
        recovery=root/"recovery/train.pt"
        if recovery.exists():
            s=joint.restore_recovery("train",learner)
            assert prior==learner.gs
        else:
            assert prior==0
            s=None
            save(engine,root,learner,0)
        if label=="smoke" and prior not in (0,8):
            raise RuntimeError("Smoke may only verify an intact registered prefix")
        if label=="smoke" and (root/"smoke.json").exists():
            raise FileExistsError("The verified smoke receipt already exists")
        if label=="formal":
            authorize_step(root,protocol,"train",True)
            assert prior>=8 and (root/"smoke.json").exists()
            evaluate(engine,joint,root,protocol,learner,0)
        limit=8 if label=="smoke" else 5040
        if label=="formal" and learner.gs in protocol["checkpoints"] and learner.gs>0:
            # A pause between training checkpoint and evaluation is recoverable.
            assert (root/"models"/f"gs{learner.gs}.pt").exists()
            evaluate(engine,joint,root,protocol,learner,learner.gs)
        while learner.gs<limit:
            if s is None or s["period"]==169:
                s=engine.new_world(protocol["worlds"][expected_segment(learner.gs)],protocol)
                learner.begin_world(s)
            if (root/"PAUSE_REQUESTED").exists():
                return
            p=s["period"]
            assert p==(learner.gs%168)+1
            prepared=joint.prepare(s,learner,True)
            joint.physical_step(s,learner,prepared,"train",True)
            end=s["period"]==169
            if learner.gs%8==0:
                joint.update_macro(s,learner,"train",end)
            if end:
                validate_terminal(engine,s,learner)
            if learner.gs in protocol["checkpoints"]:
                save(engine,root,learner,learner.gs)
            if learner.gs%8==0 or (root/"PAUSE_REQUESTED").exists():
                joint.save_recovery("train",s,learner)
                engine.write(root/"training_progress.json",dict(gs=learner.gs,counts=learner.counts(),
                    seconds=time.perf_counter()-started,invocation_start=prior,rss_peak=rss()))
            if label=="formal" and learner.gs in protocol["checkpoints"]:
                evaluate(engine,joint,root,protocol,learner,learner.gs)
        if label=="smoke":
            assert learner.d_updates==learner.value.updates==1
            loaded=joint.Learners(seed)
            restored=joint.restore_recovery("train",loaded)
            assert restored["period"]==9 and loaded.gs==8 and loaded.hashes()==learner.hashes()
            assert loaded.s.updates or loaded.s.update_due
            engine.write(root/"smoke.json",dict(gs=8,counts=learner.counts(),seconds=time.perf_counter()-started,
                cpu_seconds=time.process_time()-started_cpu,rss_peak=rss(),next_period=restored["period"],
                resumable=True,weights=loaded.hashes()))
        else:
            assert learner.gs==5040 and learner.d_updates==learner.value.updates==630 and learner.s.updates>0
            evaluate(engine,joint,root,protocol,learner,5040,final=True)
            scores={gs:engine.read(root/"evaluation"/f"gs{gs}.json")["metrics"]["reward_sum"]
                    for gs in protocol["checkpoints"]}
            best=max(scores,key=scores.get)
            engine.io.publish(root/"models/best.pt",torch.load(root/"models"/f"gs{best}.pt",weights_only=False))
            engine.io.publish(root/"models/last.pt",torch.load(root/"models/gs5040.pt",weights_only=False))
            engine.write(root/"done.json",dict(seed=seed,counts=learner.counts(),best_fixed_evaluation_gs=best,
                budget=engine.read(budget),seconds=time.perf_counter()-started))


def save(engine,root,learner,gs):
    import torch
    path=root/"models"/f"gs{gs}.pt"
    if path.exists():
        assert torch.load(path,weights_only=False)["hashes"]==learner.hashes()
    else:
        engine.io.publish(path,dict(gs=gs,state=learner.state(),hashes=learner.hashes()))


def validate_terminal(engine,s,learner):
    import numpy as np
    factor=engine.GAMMA**np.arange(168)
    reward=float(factor@[row["reward_raw"] for row in s["rows"]])
    rho=float(factor@[row["rho"] for row in s["rows"]])
    credit=learner.s.assert_credit_identity()
    assert np.isclose(reward,rho,rtol=1e-7,atol=1e-7)
    assert np.isclose(reward,credit["discounted_publications"],rtol=1e-7,atol=1e-7)
    engine.write(engine.ROOT/"train_segments"/f"gs{learner.gs}.json",
        dict(world=s["case"],counts=learner.counts(),reward=reward,rho=rho,S_credit=credit))


def evaluate(engine,joint,root,protocol,learner,gs,final=False):
    import numpy as np
    import torch
    from edge_d.world import stable_seed
    name="test" if final else f"gs{gs}"
    job="test" if final else f"eval.{gs}"
    target=root/"evaluation"/f"{name}.json"
    if target.exists():
        return
    # Evaluation restores process RNG and never mutates the training object.
    rng=engine.random_state()
    try:
        clone=joint.Learners(protocol["seed"])
        path=root/"models"/f"gs{gs}.pt"
        clone.restore(torch.load(path,weights_only=False)["state"])
        clone.value.reset_prediction_history()
        clone.drng=np.random.default_rng(stable_seed("EXP125R6-eval-D",protocol["seed"],final))
        cfg=protocol["jobs"][job]
        budget=root/"physical_budget.json"
        if budget.exists() and engine.read(budget)["jobs"].get(job,0):
            s=joint.restore_recovery(job,clone)
        else:
            s=engine.new_world(cfg["case"],protocol)
            clone.begin_world(s)
        weights=clone.hashes()
        while s["period"]<=cfg["steps"]:
            if (root/"PAUSE_REQUESTED").exists():
                raise InterruptedError("Evaluation paused at a physical checkpoint")
            joint.physical_step(s,clone,joint.prepare(s,clone,False),job,False)
            joint.save_recovery(job,s,clone)
        result=engine.result(s)
        assert clone.hashes()==weights and len(result["rows"])==cfg["steps"]-1
        if not final and gs!=0:
            assert result["request_identity"]==engine.read(root/"evaluation/gs0.json")["request_identity"]
        engine.write(target,dict(gs=gs,metrics=result["metrics"],request_identity=result["request_identity"],
            checkpoint_sha256=engine.sha(path),rows=result["rows"]))
    finally:
        engine.restore_random(rng)
