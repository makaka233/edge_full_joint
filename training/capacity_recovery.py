"""REBUILD130 continuation. Keep initial files immutable, including any incomplete runs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes as ct
from contextlib import ExitStack
from hashlib import sha256
import os
from threading import Lock, Timer, Event
from time import monotonic, time

from training.capacity_study import (ROOT, Study, SEEDS, NAMES, verify_source, read, library,
                                     unpack, version, sha, ENGINE, save_json, checks, outcome)

from training.environment import load_library, DoublePtr

REC = ROOT/"recovery"
FIX = REC/"tail.dll"
PROBE = (128790302,"B",1)
FIRST = "a185b6d961a21a3505c22172f194a612c6cbd30bf6cd8e967e770dc72495430f"
# The prior 2176-call log precedes the next 128-call progress update.
# Charge up to and including that update plus 16 calls still in flight.
PRIOR_BOUND = 2320


def filename(key):
    seed,name,arm = key
    return f"{seed}-{name}-{arm}.json"


def initial():
    raw = "".join(f"{p.name} {sha(p)}\n" for p in sorted(ROOT.glob("*.json")))
    assert sha256(raw.encode()).hexdigest()==FIRST
    assert verify_source()==read(ROOT/"manifest.json")["source"]
    graphs = read(ROOT/"graphs.json")
    return {s:{n:unpack(graphs[str(s)][n]) for n in NAMES} for s in SEEDS}


class Replay(Study):
    def __init__(self,directory,dll,limit):
        self.start = monotonic()
        self.graphs = initial()
        self.directory,self.dll,self.limit = directory,dll,limit
        self.lock,self.stop = Lock(),Event()
        self.frames,self.streams = {},{}
        self.calls,self.finished = 0,0
        self.dll.rebuild120_exception.restype = ct.c_char_p
        self.dll.rebuild120_exception.argtypes = []
        self.meta = dict(sha=version(),first=FIRST,started=time(),progress=[],done=False)
        self.directory.mkdir(exist_ok=False,parents=True)
        self.record("ready")

    def record(self,tag):
        seconds = monotonic()-self.start
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        assert self.calls<=self.limit and size<790_000_000
        self.meta.update(calls=self.calls,seconds=seconds,size=size,finished=self.finished)
        self.meta["progress"].append([tag,self.calls,self.finished,round(seconds,3),size])
        save_json(self.directory/"manifest.json",self.meta)
        print(tag,self.calls,self.finished,round(seconds,2),size,flush=True)


def diagnose():
    trial = Replay(REC/"probe",library(),169)
    rows = []
    old = read(ROOT/filename(PROBE))
    assert len(old)==168 and old[-1]["report"]["pending"]>0
    trial.meta.update(engine=sha(ENGINE),branch=PROBE)
    with ExitStack() as stack:
        env = trial.open(stack,PROBE)
        for i,saved in enumerate(old):
            trial.single(PROBE,env,rows)
            assert rows[-1]==saved
            if (i+1)%24==0:
                trial.record("matched")
        try:
            trial.single(PROBE,env,rows)
        except RuntimeError as e:
            message = trial.dll.rebuild120_exception().decode()
            trial.meta.update(error=str(e),native=message,matched=len(rows),at=env.risk())
            trial.record("exception")
            print(message,flush=True)
            assert str(e)=="simulation DLL error -2" and message=="121 wrong request metadata"
            assert len(rows)==168 and trial.meta["at"]["time"]>168*7200
            trial.meta["done"] = True
            trial.record("reproduced")
            return
        raise RuntimeError("not reproduced")


class Continuation(Replay):
    def __init__(self):
        proof = read(REC/"probe/manifest.json")
        assert proof["done"] and proof["matched"]==168 and proof["engine"]==sha(ENGINE)
        assert proof["native"]=="121 wrong request metadata" and proof["calls"]==169
        assert proof["at"]["time"]>168*7200 and proof["at"]["reason"]==0
        dll = load_library(FIX)
        dll.rebuild129_select.argtypes = [ct.c_void_p,ct.c_int]
        dll.rebuild129_streams.argtypes = [ct.c_void_p,ct.POINTER(ct.c_uint64),ct.c_size_t]
        dll.rebuild130_tail.argtypes = [ct.c_void_p,DoublePtr,ct.c_size_t]
        super().__init__(REC/"verified",dll,23*171)
        self.proof = proof
        self.saved,self.todo = {},[]
        for arm in range(3):
            for seed in SEEDS:
                for name in NAMES:
                    key = (seed,name,arm)
                    path = ROOT/filename(key)
                    rows = read(path) if path.exists() else []
                    for i,s in enumerate(rows):
                        checks(s,arm,i)
                        assert self.frames.setdefault((seed,i),s["frame"])==s["frame"]
                        if not s["risk"]["reason"]:
                            assert self.streams.setdefault((seed,i),s["streams"])==s["streams"]
                    if name in ("A","B") and (not rows or outcome(rows,168).status=="interrupted"):
                        self.todo.append(key)
                        self.saved[key] = rows
                    else:
                        z = outcome(rows,168 if name in ("A","B") else 3)
                        assert z.failure is not None
        assert len(self.todo)==23 and sum(map(len,self.saved.values()))==1464
        self.meta.update(engine=sha(FIX),source=verify_source(),probe=sha(REC/"probe/manifest.json"),
                         terminal={},replayed=0)
        self.record("verified-inputs")

    def run_one(self,key):
        rows = []
        try:
            with ExitStack() as stack:
                env = self.open(stack,key)
                saved = self.saved[key]
                for j in range(171):
                    self.single(key,env,rows)
                    s = rows[-1]
                    if j<len(saved):
                        assert s==saved[j],(key,j,"saved prefix mismatch")
                        with self.lock:
                            self.meta["replayed"] += 1
                    if s["report"]["done"] or s["risk"]["reason"]:
                        break
                z = outcome(rows,168)
                assert len(rows)>=len(saved) and (z.failure is not None or len(rows)==171)
                tail = (ct.c_double*6)()
                assert self.dll.rebuild130_tail(env.handle,tail,6)==0
                count,instant,arrival,period,frame,available = list(tail)
                if count:
                    assert instant>=arrival>=168*7200 and period>=168 and frame==167 and available==168
                if key==PROBE:
                    assert count and instant==self.proof["at"]["time"] and z.status=="settled"
                with self.lock:
                    save_json(self.directory/filename(key),rows)
                    self.meta["terminal"][filename(key)] = dict(status=z.status,reason=z.reason,
                        calls=len(rows),prefix=len(saved),tail=list(tail))
                    self.finished += 1
                    self.record(f"{filename(key)}-{z.status}")
        except BaseException as e:
            self.stop.set()
            native = self.dll.rebuild120_exception().decode()
            with self.lock:
                self.meta.setdefault("errors",[]).append([key,len(rows),str(e),native])
                self.record("error")
            raise


def resume():
    probe = read(REC/"probe/manifest.json")
    seconds = 84*60-(time()-probe["started"])
    assert seconds>0
    guard = Timer(seconds,lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    try:
        study = Continuation()
        jobs = sorted(study.todo,key=lambda k:(k!=PROBE,k[2],k[0],k[1]))
        with ThreadPoolExecutor(max_workers=16) as pool:
            tasks = [pool.submit(study.run_one,key) for key in jobs]
            for task in as_completed(tasks):
                task.result()
        assert study.finished==23 and study.meta["replayed"]==1464
        study.meta["charged_upper"] = PRIOR_BOUND+probe["calls"]+study.calls
        assert study.meta["charged_upper"]<=6600
        study.meta["recovery_elapsed"] = time()-probe["started"]
        study.meta["done"] = True
        study.record("done")
    finally:
        guard.cancel()


def main(mode):
    if not __debug__:
        raise RuntimeError("run with assertions")
    if mode=="diagnose":
        guard = Timer(1200,lambda:os._exit(124))
        guard.daemon = True
        guard.start()
        try:
            diagnose()
        finally:
            guard.cancel()
    else:
        resume()
