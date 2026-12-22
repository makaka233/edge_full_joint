"""REBUILD146 Windows experiment. All launches go through training.deployment."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime
import hashlib
import csv
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import torch

from agents.deployment.integrated import Frame, JointAgent, packed
from training.placement_pairs import unpack
from agents.deployment.hierarchy import NEED
from training.agent_d_run import advance, layout_digest, sha, version
from training.deployment_feedback import outcome, PERIODS
from training.environment import Environment, load_library, read_catalog, read_routes

ROOT = Path("runs/results/REBUILD146")
ENGINE = ROOT/"inputs/engine.dll"
TRANSFER = ROOT/"inputs/transfer.npz"
CFG = Path("configs/rebuild146.json")
C = json.loads(CFG.read_bytes())
ARMS = tuple(C["arms"])
MANIFEST = ROOT/"manifest.json"


def write(file,obj):
    tmp = file.with_suffix(file.suffix+".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False),encoding="utf8")
    for i in range(10):
        try:
            tmp.replace(file)
            return
        except PermissionError:
            if i==9:
                raise
            time.sleep(.1)


def read(file):
    return json.loads(file.read_bytes())


def files_size():
    return sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())


def identify():
    paths = [CFG,*sorted(Path("agents").rglob("*.py")),*sorted(Path("training").rglob("*.py"))]
    return dict(commit=version(),code=hashlib.sha256("".join(
        p.as_posix()+sha(p) for p in paths).encode()).hexdigest(),
        config=sha(CFG),engine=sha(ENGINE),transfer=sha(TRANSFER),
        python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__)


def setup():
    if not __debug__ or sys.platform!="win32" or sys.maxsize<2**32:
        raise RuntimeError("64-bit Windows and Python with assertions required")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    if sha(ENGINE)!=C["engine_sha256"] or sha(TRANSFER)!=C["comparison_sha256"]:
        raise ValueError("wrong engine or transfer input")
    dll = load_library(ENGINE)
    for fn in ("rebuild130_tail","rebuild110_validate","rebuild58_risk","rebuild10_observe"):
        assert hasattr(dll,fn)
    catalog,routes = read_catalog(dll),read_routes(dll)
    np.testing.assert_array_equal(catalog.stages[:,6:],NEED)
    np.testing.assert_array_equal(np.sort(catalog.links[:,2]),np.repeat([2000,4000,8000],[64,32,8]))
    return dll,catalog,routes


def build(cat,routes,arm,*,initial=False):
    model = JointAgent(cat,routes,C["arms"][arm])
    if initial and arm=="transfer":
        model.inherit(TRANSFER)
    opt = torch.optim.Adam([dict(params=model.initial.parameters(),lr=C["lr_initial"]),
                            dict(params=model.flow.parameters(),lr=C["lr_graph"]),
                            dict(params=model.history.parameters(),lr=C["lr_graph"]),
                            dict(params=[model.readout],lr=C["lr_readout"])])
    return model,opt


def checkpoint(path,model,opt,arm,batch):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),arm=arm,batch=batch,
                    digest=layout_digest(model)),tmp)
    tmp.replace(path)
    return sha(path)


def restore(cat,routes,path,expected,arm,batch):
    if sha(path)!=expected:
        raise ValueError("checkpoint checksum mismatch")
    v = torch.load(path,map_location="cpu",weights_only=True)
    model,opt = build(cat,routes,arm)
    model.load_state_dict(v["model"])
    opt.load_state_dict(v["optimizer"])
    assert (v["arm"],v["batch"],v["digest"])==(arm,batch,layout_digest(model))
    return model,opt


def groups(model):
    return dict(generator=list(model.initial.parameters()),attention=list(model.flow.edge.parameters())+
                list(model.flow.attn.parameters()),history=list(model.history.parameters()),
                flow=[model.flow.entry,*model.flow.share.parameters(),*model.flow.head.parameters()],
                scoring=[model.readout])


def magnitude(parameters,field):
    return math.sqrt(sum(float(field(v).double().square().sum()) for v in parameters if field(v) is not None))


def advantage(rewards):
    # Leave-one-out baseline. Limit the influence of a single anomalous scene.
    r = np.asarray(rewards).reshape(4,4)
    a = (r-r.mean(1,keepdims=True))*4/3
    rms = np.sqrt(np.mean(a**2,axis=1))
    scale = C["scene_rms_cap"]/np.maximum(C["scene_rms_cap"],rms)
    return torch.from_numpy((a*scale[:,None]).ravel()/16).double(),rms.tolist(),scale.tolist()


def update(model,opt,records,rows):
    reward = [0. if r["failed"] else 1/(1+r["area"]/r["arrivals"]) for r in rows]
    a,rms,scale = advantage(reward)
    total = sum(len(ids) for ids,tape in records)
    result = dict(reward=reward,rms=rms,scale=scale,accepted=False,total=total)
    opt.zero_grad(set_to_none=True)
    replay_error = 0.
    for ids,tape in records:
        _,_,err = model.replay(tape,a[ids])
        replay_error = max(err,replay_error)
    parts = groups(model)
    grad = {k:magnitude(p,lambda v:v.grad) for k,p in parts.items()}
    result.update(grad=grad,replay_error=replay_error)
    params = list(model.parameters())
    norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if not norm:
        result["reason"] = "no_signal"
        return result
    before = {v:v.detach().clone() for v in params}
    old_opt = deepcopy(opt.state_dict())
    opt.step()
    with torch.no_grad():
        delta = {p:p-before[p] for p in params}
        for i in range(8):
            ratio = 2.**(-i)
            for p in params:
                p.copy_(before[p]+delta[p]*ratio)
            kl = initial = 0.
            for _,tape in records:
                d,s,_ = model.replay(tape)
                kl += d
                initial += s
            kl /= total
            rms_change = math.sqrt(initial/total)
            if kl<=C["kl_limit"] and rms_change<=.5:
                result.update(accepted=True,ratio=ratio,kl=kl,initial_log_change=rms_change,
                              movement={k:magnitude(p,lambda v:v-before[v]) for k,p in parts.items()})
                return result
        for p in params:
            p.copy_(before[p])
    opt.load_state_dict(old_opt)
    result["reason"] = "step_rejected"
    return result


def stamp(obs,valid,frame):
    return hashlib.sha256(frame.tobytes()+obs[:valid*256].tobytes()).hexdigest()


def pairing(steps):
    # Compare every same endpoint, including when the first lane failed earlier.
    frames,requests = {},{}
    for seed,trace in steps:
        for j,v in enumerate(trace):
            assert frames.setdefault((seed,j),v["stamp"])==v["stamp"]
            r = v["report"]
            evidence = (v["fingerprint"],r["arrived"])
            assert requests.setdefault((seed,r["time"]),evidence)==evidence


def summarize(seed,rep,steps,horizon):
    z = outcome(steps,horizon)
    return dict(seed=seed,rep=rep,status=z.status,failed=z.failure,arrivals=z.arrivals,
                area=z.area,delay=z.delay,pending=z.pending,reason=z.reason,
                peak_pending=max(s["report"]["pending"] for s in steps),
                seconds=steps[-1]["report"]["time"],
                sum_s=z.area/z.arrivals if z.arrivals else None,
                severe=bool(z.failure or z.area>=10*z.arrivals),steps=steps)


def active(step):
    return not (step["report"]["done"] or step["risk"]["reason"])


def rollout(dll,pool,model,seeds,n,horizon,stream,reserve,deadline,record=False,progress=None):
    """A fixed caller outside the policy. Never re-query after risk or during clearance."""
    keys = [(s,i) for s in seeds for i in range(n)]
    logs = [[] for _ in keys]
    records = []
    generated = 0.
    limit = horizon+(C["max_tail_steps"] if horizon==PERIODS else 0)
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll,s,PERIODS,occupancy=True)) for s,_ in keys]
        ids = list(range(len(keys)))
        for j in range(limit):
            if not ids:
                break
            deadline()
            stamps = {}
            if j<PERIODS:
                states,rng = [],[]
                for i in ids:
                    obs,valid = envs[i].observe()
                    frame = envs[i].resources()
                    assert valid==min(j*8,24)
                    stamps[i] = stamp(obs,valid,frame)
                    states.append(Frame.read(obs,valid,frame))
                    rng.append([stream,*keys[i],j])
                start = time.monotonic()
                actions,tape = model.draw(states,rng,record)
                generated += time.monotonic()-start
                if record:
                    records.append((ids,tape))
            else:
                actions = [SimpleNamespace(action=unpack(logs[i][PERIODS-1]["packed"]),logp=None)
                           for i in ids]
                stamps = dict.fromkeys(ids,"tail")
            deadline()
            reserve(len(ids))
            jobs = []
            for i,a in zip(ids,actions,strict=True):
                last = logs[i][-1] if j else None
                previous = (last["report"]["arrived"],last["risk"]["area"]) if j else (0,0.)
                jobs.append(pool.submit(advance,envs[i],a,j,previous))
            for i,a,job in zip(ids,actions,jobs,strict=True):
                v = job.result()
                v["stamp"] = stamps[i]
                if j<PERIODS:
                    v["action_trace"] = a.trace
                    assert packed(a.action)==v["packed"]
                logs[i].append(v)
                outcome(logs[i],horizon)
            pairing([(keys[i][0],[logs[i][-1]]) for i in ids])
            ids = [i for i in ids if active(logs[i][-1])]
            if progress:
                progress(j+1,logs)
    rows = [summarize(*k,t,horizon) for k,t in zip(keys,logs)]
    assert all(r["failed"] is not None for r in rows) or horizon==PERIODS
    return rows,records,generated


def assess(initial,final):
    if [r["seed"] for r in initial]!=C["test_seeds"] or [r["seed"] for r in final]!=C["test_seeds"]:
        raise ValueError("incorrect acceptance seeds")
    pairing([(r["seed"],r["steps"]) for r in initial+final])
    def summary(rows):
        completed = [r for r in rows if r["status"]=="settled"]
        return dict(settled=len(completed),risk=sum(r["status"]=="risk" for r in rows),
                    interrupted=sum(r["status"]=="interrupted" for r in rows),
                    delay=sum(r["area"] for r in completed)/sum(r["arrivals"] for r in completed)
                    if len(completed)==8 else None)
    a,b = summary(initial),summary(final)
    pairs = [(x["delay"],y["delay"]) for x,y in zip(initial,final)
             if x["status"]==y["status"]=="settled"]
    wins = sum(y<x for x,y in pairs)
    worse = sum(y>1.1*x for x,y in pairs)
    gain = 1-b["delay"]/a["delay"] if len(pairs)==8 else None
    capacity = b["settled"]==8 and b["delay"]<1
    verdict = "interrupted" if b["interrupted"] else "failed" if not capacity else ("incomplete_pairs" if gain is None else
               ("passed" if gain>=.05 and wins>=6 and worse<=1 else "failed"))
    return dict(initial=a,final=b,pairs=len(pairs),faster=wins,worse10=worse,
                gain=gain,capacity=capacity,verdict=verdict)

def points(total):
    return sorted({0,1,2,4,min(8,total),max(1,total//4),max(1,total//2),total}&set(range(total+1)))


def plan(probes,remaining):
    # Scale censored pilot durations by periods reached. Eight-lane dev and test match.
    train = [r["seconds"]*3/max(1,r["periods"]) for r in probes if r["kind"]=="train"]
    frozen = [r["seconds"]*3/max(1,r["periods"]) for r in probes if r["kind"]=="dev"]
    assert len(train)==6 and len(frozen)==3
    t = float(max(np.mean(train)*1.18,max(train)))
    e = float(max(np.mean(frozen)*1.23,max(frozen)))
    # Dev is two groups of eight, 3 periods each. Reserve for six full 8-lane trajectories.
    reserve = e*(PERIODS+C["max_tail_steps"])+900
    for n in range(C["max_batches"],1,-1):
        extra = 3*((n-2)*t+(len(points(n))-1)*e)
        if reserve+extra<=remaining or n==2:
            return dict(batches=n,points=points(n),train_s=t,dev_s=e,reserve_s=reserve,
                        projected_s=reserve+extra,short=reserve+extra>remaining)


class Limit(RuntimeError):
    pass


@contextmanager
def lock():
    import msvcrt
    with (ROOT/"experiment.lock").open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("another REBUILD146 process holds the run lock") from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def load_model(meta,cat,routes,arm,k):
    name = f"{arm}-{k:03}.pt"
    return restore(cat,routes,ROOT/"models"/name,meta["models"][name],arm,k)


def same_test(a,b):
    pairing([(r["seed"],r["steps"]) for r in a+b])


def screen(rows):
    full = [r for r in rows if r["status"] in ("window","settled")]
    n = sum(r["arrivals"] for r in full)
    ordinary = [r for r in full if r["sum_s"]<1]
    return dict(episodes=len(rows),risk=sum(r["status"]=="risk" for r in rows),
                severe=sum(r["severe"] for r in rows),finished=len(full),
                weighted_s=sum(r["area"] for r in full)/n if n else None,
                under_one=len(ordinary),conditional_s=sum(r["area"] for r in ordinary)/
                sum(r["arrivals"] for r in ordinary) if ordinary else None,
                peak_pending=max(r["peak_pending"] for r in rows))


class Experiment:
    def __init__(self,devices,pool,resume):
        self.dll,self.cat,self.routes = devices
        self.pool = pool
        signature = identify()
        if resume:
            self.meta = read(MANIFEST)
            if signature!=self.meta["identity"] or self.meta["state"] in ("done","audit_failed","limit"):
                raise RuntimeError("changed code, software, inputs, or terminal experiment")
            for name,expected in self.meta["results"].items():
                if sha(ROOT/name)!=expected:
                    raise ValueError(f"damaged record {name}")
            for name,expected in self.meta["models"].items():
                if sha(ROOT/"models"/name)!=expected:
                    raise ValueError(f"damaged weights {name}")
        else:
            if MANIFEST.exists() or any((ROOT/k).exists() for k in ("train","dev","eval","models")):
                raise FileExistsError("existing run, inspect status before resume")
            now = time.time()
            self.meta = dict(identity=signature,started=now,deadline=now+C["wall_seconds"],state="new",
                             calls=0,attempts=0,accepted=0,models={},results={},records=[],plan=None)
            for folder in ("train","dev","eval","models"):
                (ROOT/folder).mkdir()
        self.meta.update(pid=os.getpid(),state="running")
        self.flush()

    def flush(self):
        self.meta["last_write"] = time.time()
        write(MANIFEST,self.meta)

    def deadline(self):
        if time.time()>=self.meta["deadline"]:
            raise Limit("wall time")

    def reserve(self,n):
        self.deadline()
        if self.meta["calls"]+n>C["max_calls"]:
            raise Limit("simulation budget")
        self.meta["calls"] += n
        self.flush()

    def save_model(self,model,opt,arm,k):
        name = f"{arm}-{k:03}.pt"
        self.meta["models"][name] = checkpoint(ROOT/"models"/name,model,opt,arm,k)
        if k in (0,1) or (self.meta["plan"] and k==self.meta["plan"]["batches"]):
            obj,_ = load_model(self.meta,self.cat,self.routes,arm,k)
            assert layout_digest(obj)==layout_digest(model)

    def start_weights(self):
        for arm in ARMS:
            if f"{arm}-000.pt" in self.meta["models"]:
                continue
            model,opt = build(self.cat,self.routes,arm,initial=True)
            self.save_model(model,opt,arm,0)
            self.flush()

    def commit(self,key,data,summary):
        file = ROOT/key
        write(file,data)
        m = self.meta
        m["results"][key] = sha(file)
        m["records"].append(summary)
        m["current"] = None
        if files_size()>C["max_bytes"]-40_000_000:
            raise Limit("storage")
        self.flush()
        print(json.dumps(dict(done=key,calls=m["calls"],updates=m["accepted"],
                              remaining=round(m["deadline"]-time.time()),**summary)),flush=True)

    def unit(self,kind,arm,k):
        key = f"{kind}/{arm}-{k:03}.json"
        m = self.meta
        if key in m["results"]:
            return read(ROOT/key)["rows"]
        self.deadline()
        start = time.monotonic()
        m.update(current=key)
        self.flush()
        train = kind=="train"
        model,opt = load_model(m,self.cat,self.routes,arm,k-1 if train else k)
        model.train(train)
        args = (self.dll,self.pool,model)
        kw = dict(reserve=self.reserve,deadline=self.deadline)
        learning = None
        if train:
            first = C["train_start"]+4*(k-1)
            rows,records,secs = rollout(*args,range(first,first+4),4,3,14601,**kw,record=True)
            if m["attempts"]>=C["max_updates"]:
                raise Limit("update budget")
            m["attempts"] += 1
            self.flush()
            learning = update(model,opt,records,rows)
            if learning["accepted"]:
                m["accepted"] += 1
            self.save_model(model,opt,arm,k)
            periods = max(len(r["steps"]) for r in rows)
        elif kind=="dev":
            rows,secs,periods = [],0.,0.
            for j in (0,4):
                s = C["development_start"]+j
                part,_,dt = rollout(*args,range(s,s+4),2,3,14602,**kw)
                rows.extend(part)
                secs += dt
                periods += max(len(r["steps"]) for r in part)/2
        else:
            def log(j,logs):
                v = dict(period=j,active=sum(active(t[-1]) for t in logs),group=key,
                         calls=m["calls"],remaining=round(m["deadline"]-time.time()),
                         pending=[t[-1]["report"]["pending"] for t in logs])
                write(ROOT/"progress.json",v)
                if j%12==0:
                    write(ROOT/"partial.json",dict(group=key,period=j,logs=logs))
                    print(json.dumps(v),flush=True)
            rows,_,secs = rollout(*args,C["test_seeds"],1,PERIODS,14603,**kw,progress=log)
            periods = max(len(r["steps"]) for r in rows)
        if arm!=ARMS[0]:
            same_test(rows,read(ROOT/f"{kind}/{ARMS[0]}-{k:03}.json")["rows"])
        if k>0 and not train:
            same_test(rows,read(ROOT/f"{kind}/{arm}-000.json")["rows"])
        summary = dict(arm=arm,batch=k,kind=kind,seconds=time.monotonic()-start,
                       generating_s=secs,periods=periods,**screen(rows))
        if train:
            summary.update(accepted=learning["accepted"],grad=learning["grad"],
                           kl=learning.get("kl"),mean_reward=float(np.mean(learning["reward"])))
        self.commit(key,dict(rows=rows,learning=learning,summary=summary),summary)
        return rows

    def execute(self):
        m = self.meta
        self.start_weights()
        for a in ARMS:
            self.unit("dev",a,0)
        for k in (1,2):
            for a in ARMS:
                self.unit("train",a,k)
        if not m["plan"]:
            m["plan"] = plan(m["records"],m["deadline"]-time.time())
            self.flush()
            print("locked",json.dumps(m["plan"]),flush=True)
        target = m["plan"]["batches"]
        for k in range(1,target+1):
            if k>2:
                # Keep a common checkpoint if collection slows after the pilot.
                # Never respond to scores or change the selected seed set.
                cost = 3*m["plan"]["train_s"]+m["plan"]["reserve_s"]
                available = m["deadline"]-time.time()
                if f"train/{ARMS[0]}-{k:03}.json" not in m["results"] and available<cost:
                    m["plan"]["original_target"] = target
                    target = m["plan"]["batches"] = k-1
                    observed = [v for v in m["plan"]["points"] if v<=target]
                    m["plan"]["points"] = sorted(set(observed+[target]))
                    self.flush()
                    if target not in observed:
                        for a in ARMS:
                            self.unit("dev",a,target)
                    break
                for a in ARMS:
                    self.unit("train",a,k)
            if k in m["plan"]["points"]:
                for a in ARMS:
                    self.unit("dev",a,k)
        # Finish both cold comparisons before the transfer control.
        for a in ARMS[:2]:
            self.unit("eval",a,0)
            self.unit("eval",a,target)
        for k in (0,target):
            self.unit("eval","transfer",k)
        result = {}
        for a in ARMS:
            result[a] = assess(self.unit("eval",a,0),self.unit("eval",a,target))
        write(ROOT/"assessment.json",result)
        m["results"]["assessment.json"] = sha(ROOT/"assessment.json")
        m.update(state="done",assessment=result)
        self.flush()
        print(json.dumps(result),flush=True)


def run(resume):
    with lock():
        devices = setup()
        with ThreadPoolExecutor(max_workers=C["max_workers"]) as pool:
            e = Experiment(devices,pool,resume)
            guard = threading.Timer(max(.1,e.meta["deadline"]-time.time()),lambda:os._exit(124))
            guard.daemon = True
            guard.start()
            try:
                e.execute()
            except BaseException as exc:
                e.meta.update(state=("limit" if isinstance(exc,Limit) else "paused" if
                                    isinstance(exc,(KeyboardInterrupt,OSError)) else "audit_failed"),
                              last_error=repr(exc))
                # Only persist reservations here. Incomplete weights must be redone.
                last = read(MANIFEST)
                last.update(state=e.meta["state"],last_error=repr(exc))
                write(MANIFEST,last)
                raise
            finally:
                guard.cancel()

def check():
    _,cat,routes = setup()
    signature = identify()
    clean = subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],
                                    text=True).strip()
    fingerprints = {}
    for arm in ARMS:
        model,_ = build(cat,routes,arm,initial=True)
        fingerprints[arm] = layout_digest(model)
    assert len(set(fingerprints.values()))==3
    free = shutil.disk_usage(ROOT).free
    print(json.dumps(dict(signature=signature,free_GiB=round(free/2**30,2),logical_cpu=os.cpu_count(),
                          device="CPU",initial=fingerprints,tracked_changes=clean,run=MANIFEST.exists(),
                          lanes=16,max_calls=24000,wall_seconds=C["wall_seconds"]),indent=2))
    if clean or free<C["max_bytes"]:
        raise RuntimeError("tracked modifications or insufficient free space")
    print("Preflight OK")


def status():
    if not MANIFEST.exists():
        print("No REBUILD146 run")
        return
    m = read(MANIFEST)
    if m["state"]=="running" and time.time()>=m["deadline"]:
        m["state"] = "expired"
    print(json.dumps({**{k:m.get(k) for k in ("state","pid","calls","attempts","accepted",
                               "plan","current","assessment","last_error")},
                      "remaining_s":max(0,round(m["deadline"]-time.time())),
                      "last_completed":m["records"][-1:]},indent=2))
    if str(m.get("current")).startswith("eval/") and (ROOT/"progress.json").exists():
        v = read(ROOT/"progress.json")
        if v["group"]==m["current"]:
            print(json.dumps(v))


def export():
    with lock():
        meta = read(MANIFEST)
        name = ROOT/("REBUILD146-"+datetime.now().strftime("%Y%m%d-%H%M%S")+".zip")
        targets = [MANIFEST,*(ROOT/k for k in meta["results"]),
                   *(ROOT/"models"/k for k in meta["models"])]
        if (ROOT/"progress.json").exists():
            targets.append(ROOT/"progress.json")
        if meta["state"]!="done" and (ROOT/"partial.json").exists():
            targets.append(ROOT/"partial.json")
        for k,digest in meta["results"].items():
            assert sha(ROOT/k)==digest
        for k,digest in meta["models"].items():
            assert sha(ROOT/"models"/k)==digest
        if files_size()+sum(p.stat().st_size for p in targets)+2_000_000>C["max_bytes"]:
            raise Limit("not enough room for another export")
        with zipfile.ZipFile(name,"x",zipfile.ZIP_DEFLATED) as z:
            for p in targets:
                z.write(p,p.relative_to(ROOT))
            z.write(CFG,"config.json")
            with io.StringIO(newline="") as stream:
                names = ["arm","kind","batch","episodes","finished","risk","severe","weighted_s",
                         "under_one","conditional_s","peak_pending","mean_reward","accepted",
                         "kl","seconds","generating_s"]
                writer = csv.DictWriter(stream,names,extrasaction="ignore")
                writer.writeheader()
                writer.writerows(meta["records"])
                z.writestr("curves.csv",stream.getvalue())
        with zipfile.ZipFile(name) as z:
            assert z.testzip() is None
        print(name,sha(name))


def main(args):
    if args==["check"]:
        check()
    elif args in (["start"],["resume"]):
        if args==["start"]:
            check()
        run(args[0]=="resume")
    elif args==["status"]:
        status()
    elif args==["export"]:
        export()
    elif len(args)==5 and args[0]=="predict":
        _,cat,routes = setup()
        meta = read(MANIFEST)
        if identify()!=meta["identity"]:
            raise ValueError("inconsistent inference environment")
        _,arm,k,path,seed = args
        if arm not in ARMS:
            raise ValueError("unknown arm")
        model,_ = load_model(meta,cat,routes,arm,int(k))
        with np.load(path,allow_pickle=False) as x:
            action = model.eval().act(x["obs"],int(x["valid"]),x["frame"],[int(seed)])
        print(json.dumps(dict(matrix=action.action.tolist(),path_log_probability=action.logp)))
    else:
        raise SystemExit("rebuild146 check | start | status | resume | export | predict ARM BATCH INPUT.npz SEED")
