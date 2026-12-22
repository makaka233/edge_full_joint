"""REBUILD138: controlled demand replay, passive residence and actual hop counts."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np

from training.environment import load_library, DoublePtr
from training.placement_terminal import (ROOT as OLD,TEST as REPLAY, Environment, PERIODS,
    advance, sha, version, software, read, save_json, Simulation, setup, restore, AROOT,
    MODELS, prepare, validate_pair, outcome, match, state, packed, unpack, watchdog, check)

ROOT = OLD.parent/"REBUILD138"
LIB = ROOT/"observed.dll"
PRIOR = "25866a1f3404d5f61361adacf2e1e67995367c4c010287d0a55f241282734e35"
FRESH = list(range(138791001,138791385))
DATA = ROOT/"records"


def digest(root,paths):
    text = "".join(f"{p.relative_to(root).as_posix()} {sha(p)}\n" for p in sorted(paths))
    return sha256(text.encode()).hexdigest()


def archive():
    assert digest(OLD,[*OLD.rglob("*.json"),*OLD.rglob("*.pt")])==PRIOR
    assert read(OLD/"manifest.json")["software"]==software()


def stream(seed,rep):
    assert 0<=rep<4 and (seed in REPLAY or rep==0)
    return seed if not rep else 138000000+rep*100000+100*(seed-REPLAY[0])


class PairedEnvironment(Environment):
    def __init__(self,dll,seed,flow):
        self.periods,self.occupancy,self.dll = PERIODS,True,dll
        self._observe = dll.rebuild10_observe
        self.handle = dll.rebuild138_create(seed,PERIODS,flow)
        if not self.handle:
            raise RuntimeError("paired environment failed")


def configure():
    dll = load_library(LIB)
    dll.rebuild138_create.argtypes = [ct.c_uint64,ct.c_int,ct.c_uint64]
    dll.rebuild138_create.restype = ct.c_void_p
    for name in ("rebuild138_read","rebuild95_read"):
        getattr(dll,name).argtypes = [ct.c_void_p,DoublePtr,ct.c_size_t]
    return dll


def counters(env,x,z):
    def raw(fn,n):
        a = np.empty(n)
        assert fn(env.handle,a.ctypes.data_as(DoublePtr),n)==0
        assert np.isfinite(a).all() and a.min()>=-1e-6
        return a
    a = raw(env.dll.rebuild95_read,976)
    b = raw(env.dll.rebuild138_read,2289)
    c = raw(env.dll.rebuild25_audit,277)
    h = a[:704].reshape(22,32)
    links = b[:-1].reshape(22,104)
    busy,shared = c[5:].reshape(2,136)
    stay = a[840:]
    assert not h[x==0].any() and (h==h.astype(int)).all() and (links==links.astype(int)).all()
    assert np.all(shared<=busy+1e-6) and np.all(busy<=stay+1e-6)
    np.testing.assert_allclose(stay.sum()+b[-1],z.area,rtol=1e-8,atol=1e-4)
    return dict(dispatch=h.astype(np.int32),hops=links.astype(np.int32),residence=stay,
                busy=busy,shared=shared,radio=b[-1],parts=c[:4],arrivals=env.audit()["counts"])


def measure(dll,info,x,flow):
    seed = info["seed"]
    with PairedEnvironment(dll,seed,flow) as env:
        obs,n = env.observe()
        frame = env.resources()
        assert n==0 and sha256(frame.tobytes()).hexdigest()==info["stamp"]
        assert [v.tolist() for v in state(obs,0,frame,0)[2:]]==info["visible"]
        step = advance(env,SimpleNamespace(action=x,logp=None),0,(0,0.))
        step["exogenous"] = info["stamp"]
        z = outcome([step],1)
        assert z.failure is not None and packed(x)==step["packed"]
        r = dict(seed=seed,steps=[step],f=z.failure,n=z.arrivals,area=z.area,
                 delay=z.delay,pending=z.pending,status=z.status)
        return r,counters(env,x,z)


def inputs(seed,dll,actors):
    if seed in FRESH:
        return prepare(dll,actors,seed)
    info = read(OLD/f"{seed}.json")
    rows = info.pop("rows")
    xs = [unpack(r["steps"][0]["packed"]) for r in rows]
    caps = np.asarray(info["caps"])
    check(xs[0],xs[0],caps)
    for x in xs[1:]:
        validate_pair(xs[0],x,caps)
    return info,xs


def store_results(info,rep,base,jobs):
    seed = info["seed"]
    raw = [job.result() for job in jobs]
    rows = [dict(r,base=base) for r,_ in raw]
    old = read(OLD/f"{seed}.json") if seed in REPLAY and rep==0 else None
    for j,r in enumerate(rows):
        match([rows[0]],[r])
        if old:
            assert r==old["rows"][j],(seed,j,"replay")
    for i in range(rep):
        prior = read(DATA/f"{seed}-{i}.json")
        assert all(prior[k]==v for k,v in info.items())
        assert prior["rows"][0]["steps"][0]["fingerprint"]!=rows[0]["steps"][0]["fingerprint"]
    path = DATA/f"{seed}-{rep}"
    np.savez_compressed(path.with_suffix(".npz"),**{
        k:np.array([d[k] for _,d in raw]) for k in raw[0][1]})
    save_json(path.with_suffix(".json"),dict(info,rows=rows,flow=stream(seed,rep)))


def verified_prefix():
    # A Windows sharing violation occurred after all 15 outputs and the
    # progress temp file had been written. Retain both original manifests.
    tmp = ROOT/"measured.json.tmp"
    assert sha(tmp)=="bfe18618bb1d686be4b90145c20829cf0d53c71975f5c462b7f15f752ee57386"
    assert sha(ROOT/"measured.json")=="f2c2b4fdde3ddf4008f7b22bed6d200e074a805ea25b712111f5914134ad4fbf"
    m = read(tmp)
    assert m["progress"][:-1]==read(ROOT/"measured.json")["progress"]
    assert m["calls"]==2055 and m["forwards"]==27 and m["engine"]==sha(LIB)
    assert m["software"]==software() and m["prior"]==PRIOR
    files = [(s,i) for i in range(4) for s in REPLAY]+[(s,0) for s in FRESH[:27]]
    paths = [DATA/f"{s}-{i}.{ext}" for s,i in files for ext in ("npz","json")]
    assert set(paths)==set(DATA.iterdir())
    m["prefix"] = digest(DATA,paths)
    assert m["prefix"]=="e1e78cdb687614413dd76192b77bd518f6b8153b40c2c84f38e8eb8c4aaeb358"
    for s,i in files:
        data = read(DATA/f"{s}-{i}.json")
        rows = data["rows"]
        assert len(rows)==5 and data["flow"]==stream(s,i)
        if s in REPLAY and not i:
            assert rows==read(OLD/f"{s}.json")["rows"]
        with np.load(DATA/f"{s}-{i}.npz") as f:
            stay = f["residence"].sum(1)+f["radio"]
            dispatch = f["dispatch"]
            assert f["hops"].shape==(5,22,104) and f["busy"].shape==f["shared"].shape==(5,136)
            assert (f["arrivals"].sum(1)==[r["n"] for r in rows]).all()
        for j,r in enumerate(rows):
            match([rows[0]],[r])
            assert r["seed"]==s and r["steps"][0]["exogenous"]==data["stamp"]
            x = unpack(r["steps"][0]["packed"])
            if j:
                validate_pair(unpack(r["base"]),x,np.array(data["caps"]))
            assert not dispatch[j][x==0].any()
            z = outcome(r["steps"],1)
            assert (z.failure,z.arrivals,z.area)==(r["f"],r["n"],r["area"])
            np.testing.assert_allclose(stay[j],z.area,rtol=1e-8,atol=1e-4)
    m.update(original=m["sha"],original_entry=m["entry"],sha=version(),entry=sha(Path(__file__)))
    save_json(ROOT/"prefix.json",read(tmp))
    return m


def measure_all(resume=False):
    assert DATA.exists()==resume
    start = monotonic()
    guard = watchdog(55*60)
    archive()
    sim = Simulation(setup())
    dll = configure()
    actors = {m:restore(sim,AROOT/str(m)/"A/policy-096.pt").agent.actor for m in MODELS}
    if resume:
        meta = verified_prefix()
        start -= meta["seconds"]
        print("verified",meta["calls"],meta["prefix"],flush=True)
    else:
        DATA.mkdir()
        meta = dict(sha=version(),entry=sha(Path(__file__)),engine=sha(LIB),prior=PRIOR,
                    software=software(),calls=0,forwards=0,done=False,progress=[])
    def record(label):
        dt = monotonic()-start
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        assert size<570_000_000 and dt<3300 and meta["calls"]<=3860
        row = [label,meta["calls"],round(dt,1),size]
        meta["progress"].append(row)
        meta.update(seconds=dt,size=size)
        for attempt in range(20):
            try:
                save_json(ROOT/"measured.json",meta)
                break
            except PermissionError:
                if attempt==19:
                    raise
                sleep(.1)
        if meta["calls"]%120==0 or meta["calls"]<=15:
            print(*row,flush=True)

    try:
        record("resume" if resume else "start")
        with ThreadPoolExecutor(max_workers=15) as pool:
            batches = [(FRESH[27:],0)] if resume else [(REPLAY,i) for i in range(4)]+[(FRESH,0)]
            for seeds,rep in batches:
                for k in range(0,len(seeds),3):
                    block = []
                    for seed in seeds[k:k+3]:
                        info,xs = inputs(seed,dll,actors)
                        meta["forwards"] += int(seed in FRESH)
                        assert len(xs)==5 and meta["calls"]+len(xs)<=3860
                        meta["calls"] += len(xs)
                        jobs = [pool.submit(measure,dll,info,x,stream(seed,rep)) for x in xs]
                        block.append((info,rep,packed(xs[0]),jobs))
                    for args in block:
                        store_results(*args)
                    record(f"{seed}-{rep}")
        assert (meta["calls"],meta["forwards"])==(3840,384)
        meta.update(done=True,digest=digest(DATA,DATA.iterdir()))
        record("done")
    finally:
        guard.cancel()


def main(args):
    if not __debug__:
        raise RuntimeError("assertions required")
    if args==["measure"]:
        measure_all()
    elif args==["resume"]:
        measure_all(True)
    elif args in (["fit"],["evaluate"]):
        from training.placement_readout import fit,evaluate
        (fit if args==["fit"] else evaluate)()
    else:
        raise ValueError("rebuild138 measure, fit or evaluate")
