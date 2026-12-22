"""REBUILD139. Paired placements with train-only resource telemetry."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from training import placement_visibility as prev

ROOT = prev.ROOT.parent/"REBUILD139"
DATA = ROOT/"records"
TRAIN = prev.REPLAY + prev.FRESH
TEST = list(range(139791001,139791385))
REPRO = [137791076,138791001,138791171]
PRIOR = "5a940c701f52618c9af1cfcf681e3a1185b82de8bf4acb4161782b63cb7acc3b"


def archive():
    prev.archive()
    old = prev.read(prev.ROOT/"measured.json")
    assert old["done"] and old["engine"]==prev.sha(prev.LIB)
    assert old["digest"]==PRIOR==prev.digest(prev.DATA,prev.DATA.iterdir())
    assert not set(TEST).intersection(TRAIN)


def save(path,obj):
    for i in range(20):
        try:
            prev.save_json(path,obj)
            return
        except PermissionError:
            if i==19:
                raise
            sleep(.1)


def store(info,base,jobs):
    s = info["seed"]
    raw = [job.result() for job in jobs]
    rows = [dict(r,base=base) for r,_ in raw]
    for r in rows:
        prev.match([rows[0]],[r])
    data = dict(info,rows=rows,flow=s)
    arrays = {k:np.array([d[k] for _,d in raw]) for k in raw[0][1]}
    if s in REPRO:
        assert data==prev.read(prev.DATA/f"{s}-0.json")
        with np.load(prev.DATA/f"{s}-0.npz") as ref:
            assert set(ref.files)==set(arrays)
            for k,v in arrays.items():
                np.testing.assert_array_equal(v,ref[k])
    np.savez_compressed(DATA/f"{s}-0.npz",**arrays)
    save(DATA/f"{s}-0.json",data)


def measure():
    start = monotonic()
    guard = prev.watchdog(6000)
    archive()
    DATA.mkdir()
    sim = prev.Simulation(prev.setup())
    dll = prev.configure()
    actors = {m:prev.restore(sim,prev.AROOT/str(m)/"A/policy-096.pt").agent.actor
              for m in prev.MODELS}
    meta = dict(sha=prev.version(),entry=prev.sha(Path(__file__)),start=start,
                software=prev.software(),engine=prev.sha(prev.LIB),prior=PRIOR,
                calls=0,forwards=0,done=False,progress=[])
    save(ROOT/"start.json",meta)
    with ThreadPoolExecutor(max_workers=15) as pool:
        for seeds in (REPRO,TEST):
            for j in range(0,len(seeds),3):
                jobs = []
                for seed in seeds[j:j+3]:
                    info,xs = prev.prepare(dll,actors,seed)
                    assert len(xs)==5 and meta["calls"]+5<=1935
                    meta["forwards"] += 1
                    meta["calls"] += 5
                    jobs.append((info,prev.packed(xs[0]),
                                 [pool.submit(prev.measure,dll,info,x,seed) for x in xs]))
                for args in jobs:
                    store(*args)
                dt = monotonic()-start
                meta["progress"].append([seed,meta["calls"],dt])
                save(ROOT/"measured.json",meta)
                if seeds==REPRO or j%12==9:
                    print(seed,meta["calls"],round(dt,2),flush=True)
    assert meta["calls"]==1935 and meta["forwards"]==387
    meta.update(done=True,seconds=monotonic()-start,digest=prev.digest(DATA,DATA.iterdir()))
    save(ROOT/"measured.json",meta)
    guard.cancel()


def main(args):
    if not __debug__:
        raise RuntimeError("assertions required")
    if args==["measure"]:
        return measure()
    from training.placement_flow_fit import run
    run(args)
