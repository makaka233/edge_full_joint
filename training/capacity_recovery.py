"""REBUILD130 continuation. Keep initial files immutable, including any incomplete runs."""
import ctypes as ct
from contextlib import ExitStack
from hashlib import sha256
import os
from threading import Lock, Timer, Event
from time import monotonic, time

from training.capacity_study import (ROOT, Study, SEEDS, NAMES, verify_source, read, library,
                                     unpack, version, sha, ENGINE, save_json, checks, outcome)

REC = ROOT/"recovery"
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
        raise RuntimeError("require a verified diagnosis first")
