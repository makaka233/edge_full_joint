"""Fixed-layout capacity study with paired external arrivals. No actor calls."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
from threading import Lock, Timer, Event
from time import monotonic
from types import SimpleNamespace

import numpy as np

from agents.deployment.hierarchy import NEED, plans, split
from training.agent_d_run import advance, save_json, sha, version
from training.deployment_feedback import outcome
from training.environment import Environment, DoublePtr, checked
from training.load_study import ROOT as PREV, ENGINE, RATES, read, library, validate_step

ROOT = PREV.parent/"REBUILD130"
SEEDS = range(128790301,128790305)
NAMES = ["A","B"]+[f"{k}{i}" for k in "PR" for i in range(1,8)]


def verify_source():
    old = read(PREV/"manifest.json")
    files = sorted(PREV.glob("*.json"))
    data = "".join(f"{p.name} {sha(p)}\n" for p in files)
    digest = sha256(data.encode()).hexdigest()
    proof = Path("research/REBUILD129/EVIDENCE.md").read_text(encoding="utf8")
    assert old["done"] and len(files)==154 and digest in proof
    assert sha(ENGINE)==old["engine"] and old["engine"] in proof
    return digest


def original(seed,name,arm):
    model = dict(A=12401,B=12402)[name]
    return read(PREV/f"{seed}-{model}-{RATES[arm]}.json")["steps"][0]


def unpack(packed):
    return np.unpackbits(np.frombuffer(bytes.fromhex(packed),np.uint8)).reshape(22,32)


def layouts(seed,caps):
    graphs = {k:unpack(original(seed,k,0)["packed"]) for k in "AB"}
    for j in range(1,8):
        rng = np.random.default_rng([130,seed,1,j])
        order = np.arange(32)
        for cap in sorted(set(caps)):
            ix = [i for i,c in enumerate(caps) if c==cap]
            order[ix] = rng.permutation(ix)
        base = graphs["A" if j%2 else "B"]
        x = np.ascontiguousarray(base[:,order])
        np.testing.assert_array_equal(x.sum(1),base.sum(1))
        graphs[f"P{j}"] = x
        rng = np.random.default_rng([130,seed,2,j])
        active = np.ones((22,32),bool)
        for layer in plans(caps):
            active,_ = split(active,layer,np.zeros((22,32)),rng)
        graphs[f"R{j}"] = active.astype(np.uint8)
    assert len({x.tobytes() for x in graphs.values()})==16
    assert all(x.any(1).all() and (x.T@NEED<=caps).all() for x in graphs.values())
    return graphs


def audit(env):
    state = np.empty(277)
    checked(env.dll.rebuild25_audit(env.handle,state.ctypes.data_as(DoublePtr),state.size))
    assert np.isfinite(state).all()
    return dict(parts=state[:4].tolist(),peak=int(state[4]),busy=state[5:141].tolist(),
                shared=state[141:].tolist())


def checks(s,arm,j):
    r = s["report"]
    if j<168:
        validate_step(s,arm)
    assert r["pending"]==r["arrived"]-r["completed"]==s["risk"]["pending"]
    np.testing.assert_allclose(sum(s["parts"]),r["delay"],rtol=1e-7,atol=1e-4)
    np.testing.assert_allclose(r["delay"]+r["age"],s["risk"]["area"],rtol=1e-8,atol=1e-5)
    busy = np.array(s["busy"])
    assert busy.min()>=0 and busy.max()<=r["time"]+.001
    assert (np.array(s["shared"])<=busy+.001).all()


class Study:
    directory = ROOT

    def __init__(self,start):
        self.start = start
        self.lock = Lock()
        self.stop = Event()
        self.frames,self.streams = {},{}
        self.calls,self.finished = 0,0
        self.meta = dict(sha=version(),source=verify_source(),engine=sha(ENGINE),
                         done=False,progress=[],rates=list(RATES))
        self.dll = library()
        self.graphs = {}
        for seed in SEEDS:
            with Environment(self.dll,seed,168,occupancy=True) as env:
                caps = tuple(map(tuple,env.resources()[32:96].reshape(2,32).T.astype(int)))
                self.graphs[seed] = layouts(seed,caps)
                for x in self.graphs[seed].values():
                    env.validate_layout(x)
        save_json(ROOT/"graphs.json",{str(seed):{k:np.packbits(g[k]).tobytes().hex() for k in NAMES}
                                     for seed,g in self.graphs.items()})
        self.record("ready")

    def record(self,tag):
        size = sum(p.stat().st_size for p in ROOT.iterdir() if p.is_file())
        assert size<790000000 and self.calls<=4608
        sec = monotonic()-self.start
        self.meta["progress"].append([tag,self.calls,self.finished,round(sec,3),size])
        self.meta.update(seconds=sec, calls=self.calls, size=size, finished=self.finished)
        save_json(ROOT/"manifest.json",self.meta)
        print(tag,self.calls,self.finished,round(sec,1),size,flush=True)

    def open(self,stack,key):
        seed,name,arm = key
        env = stack.enter_context(Environment(self.dll,seed,168,occupancy=True))
        assert self.dll.rebuild129_select(env.handle,arm)==0
        return env

    def single(self,key,env,rows):
        seed,name,arm = key
        j = len(rows)
        x = self.graphs[seed][name]
        frame = sha256(env.resources().tobytes()).hexdigest() if j<168 else "tail"
        last = (rows[-1]["report"]["arrived"],rows[-1]["risk"]["area"]) if rows else (0,0.)
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("study stopped")
            assert self.calls<4608
            assert self.frames.setdefault((seed,j),frame)==frame
            self.calls += 1
        s = advance(env,SimpleNamespace(action=x,logp=None),j,last)
        s.pop("lp",None)
        data = (ct.c_uint64*6)()
        assert self.dll.rebuild129_streams(env.handle,data,6)==arm
        s.update(frame=frame,streams=list(data),counts=env.audit()["counts"])
        if not j and name in ("A","B"):
            assert s==original(seed,name,arm)
        s.pop("packed",None)
        s.update(audit(env))
        checks(s,arm,j)
        with self.lock:
            if j<168 and not s["risk"]["reason"]:
                assert self.streams.setdefault((seed,j),s["streams"])==s["streams"]
            if j>=168:
                assert s["fingerprint"]==rows[167]["fingerprint"] and s["counts"]==rows[167]["counts"]
            rows.append(s)
            if len(rows) in (3,24,48,72,96,120,144,168):
                save_json(self.directory/f"{seed}-{name}-{arm}.json",rows)
            if self.calls//128>self.meta["progress"][-1][1]//128:
                self.record("progress")

    def branch(self,key,pilot):
        seed,name,arm = key
        long = name in ("A","B")
        try:
            with ExitStack() as stack:
                env,rows = pilot[key] if key in pilot else (self.open(stack,key),[])
                while len(rows)<(171 if long else 3):
                    if rows and (rows[-1]["report"]["done"] or rows[-1]["risk"]["reason"]):
                        break
                    self.single(key,env,rows)
                z = outcome(rows,168 if long else 3)
                assert z.failure is not None or (long and len(rows)==171)
                with self.lock:
                    save_json(self.directory/f"{seed}-{name}-{arm}.json",rows)
                    self.finished += 1
        except BaseException:
            self.stop.set()
            raise


def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("need assertions and a new results directory")
    ROOT.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    guard = Timer(4800,lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    try:
        study = Study(start)
        with ExitStack() as stack:
            pilot = {}
            for arm in range(3):
                for name in ("A","B"):
                    key = SEEDS[0],name,arm
                    env,rows = study.open(stack,key),[]
                    study.single(key,env,rows)
                    pilot[key] = env,rows
            sample = [v[1][0] for v in pilot.values()]
            study.meta["variance"] = float(np.var([s["risk"]["area"]/s["report"]["arrived"] for s in sample]))
            assert study.meta["variance"]>0
            study.record("pilot")
            keys = [(seed,name,arm) for arm in range(3) for seed in SEEDS for name in NAMES[:2]]
            keys.extend((seed,name,arm) for seed in SEEDS for name in NAMES[2:] for arm in range(3))
            # Interleave the shorter branches with the first long trajectories.
            keys = keys[:12]+keys[24:]+keys[12:24]
            with ThreadPoolExecutor(max_workers=16) as pool:
                jobs = [pool.submit(study.branch,key,pilot) for key in keys]
                for job in as_completed(jobs):
                    job.result()
            assert study.finished==192
            study.meta["done"] = True
            study.record("done")
    finally:
        guard.cancel()
