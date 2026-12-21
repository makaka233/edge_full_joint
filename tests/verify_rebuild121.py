"""REBUILD121: paired audit and exact, isolated counterfactual. No policy calls."""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Timer
from time import monotonic

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_rebuild119 as prev
from verify_rebuild119 import prior, base, load_library, Environment
from training.environment import DoublePtr, CURRENT_ENGINE

OUT = Path("runs/results/REBUILD121")
SRC = OUT.parent/"REBUILD120"
BAD = "116790001-11504-1-column-3"
FROZEN = "6e807ddc257473f9b28e25e460d33ddab0e629ba24dfee42129229855bdb49ef"
CONTROLS = [("low","116790001-11502-0-tree-2",1),
            ("high","116790001-11501-1-tree-3",0),
            ("stop","116790001-11501-1-tree-5",2)]
NAMES = "sent received carry peak_count peak exact stored shadow rounding_units cleanup_units cleared worst".split()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def balances(env, fixed):
    out = np.empty((32,len(NAMES)))
    fn = env.dll.rebuild121_audit
    fn.argtypes = [ct.c_void_p,DoublePtr,ct.c_size_t]
    assert fn(env.handle,out.ctypes.data_as(DoublePtr),out.size)==int(fixed)
    assert np.isfinite(out).all()
    assert np.all(out[:,0]+out[:,2]>=out[:,1]) and np.all(out[:,5]>=0)
    np.testing.assert_array_equal(out[:,6],out[:,5 if fixed else 7])
    return [dict(zip(NAMES,line)) for line in out.tolist()]


def same(env, actual, saved):
    # Only the last 32 CPU-in-transit entries and the containing hash may differ.
    if "residual" not in saved:
        assert actual==saved
        return 0.
    obs = env.observe()[0].copy()
    before = np.asarray(saved["residual"][32:64])
    err = float(np.max(np.abs(obs[6880:6912]-before)))
    obs[6880:6912]=before
    assert sha256(obs.tobytes()).hexdigest()==saved["observation"]
    assert dict(actual,observation=saved["observation"],
                residual=actual["residual"][:32]+before.tolist()+actual["residual"][64:])==saved
    return err


def run(sha,phase):
    start = monotonic()
    target = OUT/(phase+".json")
    assert not target.exists()
    rows,man,files = prior.source()
    design = prior.load(SRC/"r1/batch4.json",FROZEN)
    fault = prev.unpack(design["choices"][BAD][0])
    olddiag = json.loads((SRC/"diagnosis/detail.json").read_bytes())
    assert sha256(fault.tobytes()).hexdigest()==olddiag["action"]
    output = dict(sha=sha,phase=phase,original=digest(CURRENT_ENGINE),source=FROZEN,steps=0,cases={})
    ledger = output["cases"]

    def advance(env,action):
        env.validate_layout(action)
        output["steps"]+=1
        assert output["steps"]<=12
        return env.step(action)

    def initial(env,key,isolated):
        seed = rows[key]["seed"]
        assert prior.snapshot(env)==man["initial"][str(seed)]
        assert not advance(env,prior.matrix(man,key))
        saved = prior.load(prior.OLD/(key+".json"),files[key+".json"])["end"]
        t = prior.snapshot(env)
        if isolated:
            err = same(env,t,saved)
        else:
            assert t==saved
            err=0.
        return t,err

    if phase=="audit":
        output["build"]=digest(OUT/"audit.dll")
        for name,dll in [("original",load_library()),("audit",load_library(OUT/"audit.dll"))]:
            with Environment(dll,116790001,168,occupancy=True) as env:
                t,_ = initial(env,BAD,False)
                z=ledger[name]=dict(first=t)
                if name=="audit":
                    z["before"]=balances(env,False)
                try:
                    advance(env,fault)
                except RuntimeError as e:
                    assert str(e)=="simulation DLL error -2"
                    z["time"]=env.risk()["time"]
                    assert z["time"]==olddiag["partial_time"]
                else:
                    raise AssertionError("expected failure was not reproduced")
                if name=="audit":
                    dll.rebuild120_exception.restype=ct.c_char_p
                    z["error"]=dll.rebuild120_exception().decode()
                    assert z["error"]==olddiag["message"]
                    z["at_error"]=balances(env,False)
                    b=z["at_error"][26]
                    assert b["sent"]==b["received"] and b["exact"]==0 and b["stored"] < -1e-7
                    assert b["rounding_units"]+b["cleanup_units"]==b["stored"]*2**55
                    print("failure",b)
        output["verified"]=True
    else:
        result=json.loads((OUT/"audit.json").read_bytes())
        assert result["verified"] and result["build"]==digest(OUT/"audit.dll")
        output["audit"]=digest(OUT/"audit.json")
        output["build"]=digest(OUT/"exact.dll")
        dll=load_library(OUT/"exact.dll")
        end = prior.load(base.OUT/"end.json",prev.SOURCE)
        def old(name):
            return prior.load(base.OUT/name,end["files"][name])
        catalog=old("design.json")
        ck=OUT/"failed-first.state"
        for label,key,i in [("fault",BAD,0)]+CONTROLS:
            x=fault if label=="fault" else prev.unpack(catalog["actions"][key]["choices"][i])
            z=ledger[label]=dict(key=key,i=i,layout=sha256(x.tobytes()).hexdigest())
            with Environment(dll,rows[key]["seed"],168,occupancy=True) as env:
                t,err=initial(env,key,True)
                z.update(first=t,first_difference=err,before=balances(env,True))
                if label=="fault":
                    assert not ck.exists()
                    env.save(ck)
                assert not advance(env,x)
                second=prior.snapshot(env)
                z.update(second=second,after=balances(env,True))
                if label!="fault":
                    ref=old(key+f"-next{i}.json")["end"]
                    z["second_difference"]=same(env,second,ref)
                elif second["risk"]["reason"]:
                    assert second["report"]["time"]>olddiag["partial_time"]
                else:
                    assert second["report"]["time"]==14400
                    assert round(900*sum(second["arrivals"]))==second["report"]["arrived"]-t["report"]["arrived"]
                    np.testing.assert_allclose(900*sum(second["occupancy"]),
                         second["risk"]["area"]-t["risk"]["area"],rtol=1.e-7,atol=.001)
            print(label,second["report"]["time"],second["risk"]["reason"],second["report"]["pending"],flush=True)
            if label=="fault":
                with Environment(dll,116790001,168,occupancy=True) as env:
                    env.restore(ck)
                    assert prior.snapshot(env)==t
                    z["restore_before"]=balances(env,True)
                    assert not advance(env,x)
                    assert prior.snapshot(env)==second
                    z["restore_after"]=balances(env,True)
                    assert [b["exact"] for b in z["restore_after"]]==[b["exact"] for b in z["after"]]
                    z["restore_verified"]=True
                with Environment(load_library(),116790001,168,occupancy=True) as env:
                    try:
                        env.restore(ck)
                    except RuntimeError:
                        z["original_rejected"]=True
                    else:
                        raise AssertionError("version guard")
        output["verified"]=True
    output["seconds"]=monotonic()-start
    with target.open("x",encoding="utf8") as f:
        json.dump(output,f,allow_nan=False,sort_keys=True)
    print(phase,output["steps"],output["seconds"],digest(target))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1]!="rebuild121" or sys.argv[2] not in ("audit","exact"):
        raise ValueError("use rebuild121 audit or exact")
    timer=Timer(330,lambda:os._exit(124))
    timer.daemon=True
    timer.start()
    try:
        git=shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
        subprocess.run([git,"diff","--quiet","HEAD","--","simulation/native","training",
                        "tests/verify_rebuild*.py","research/REBUILD121/PROTOCOL.md"],check=True)
        run(subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip(),sys.argv[2])
    finally:
        timer.cancel()
