"""Independent scalar enumeration on a tiny asymmetric route graph. No World."""
from itertools import product, combinations, combinations_with_replacement
from types import SimpleNamespace
import math

import numpy as np
import pytest

from research.REBUILD192 import frontier as f

MASK = (1 << 64)-1
STEP = 0x9e3779b97f4a7c15


@pytest.fixture(scope="module")
def kernel():
    with f.single_core():
        yield f.Kernel(f.BASE/"frontier_a")


def mix(x):
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9 & MASK
    x = (x ^ (x >> 27))*0x94d049bb133111eb & MASK
    return x ^ (x >> 31)


def uniform(x):
    return ((mix(x & MASK) >> 12)+.5)*2.**-52


def synthetic():
    paths = np.zeros((3,3,4))
    paths[0,1,0] = paths[1,0,1] = 1.
    paths[1,2,2] = paths[2,1,3] = 1.
    paths[0,2,[0,2]] = paths[2,0,[3,1]] = 1.
    rng = np.random.default_rng(192)
    s = SimpleNamespace(n=3,edges=4,paths=paths,
                        route=np.array([[-1,0,0],[1,-1,2],[3,3,-1]],np.int32),
                        dst=np.array([1,0,2,1],np.int32), entry=np.arange(f.AP,dtype=np.int32)%3,
                        mb=rng.uniform(1.,4.,f.M+f.B),work=rng.uniform(2.,8.,(f.M,3)),
                        split="audit",index=19299311)
    x = np.zeros((2,f.M,3), np.uint8)
    x[0,:,[0,2]] = 1
    x[1,:,[1,2]] = 1
    caps = rng.uniform(1.,8.,(16,7+f.AP))
    # A very slow initial frame, and a slow last frame that continues
    # after the arrival cutoff. The latter must NOT be capped at 900s.
    caps[[0,15]] = .003
    rates = np.zeros((16,f.AP*f.B))
    for i in (0,2,7,8,11,15):
        rates[i,[0,1,16,17]] = .0015
    cdf = np.cumsum(rates, axis=1)
    source = f.key(s.split,s.index,"arrival")
    hist = np.zeros((16,f.AP,f.B),np.int32)
    jobs = []
    digest = 0
    for i,row in enumerate(cdf):
        state = source ^ mix(i+31)
        t = 900.*i
        while row[-1]:
            state += STEP
            t -= math.log(uniform(state))/row[-1]
            if t >= 900.*(i+1):
                break
            state += STEP
            mark = next(k for k,v in enumerate(row) if v > uniform(state)*row[-1])
            a,b = divmod(mark,f.B)
            hist[i,a,b] += 1
            q = len(jobs)
            digest = mix(digest^mix(q+mark)^mix(int(t*1e6)))
            jobs.append((q,i,a,b,.5+uniform(source^mix(q+877)),900.*(i+1)-t))
    return s,(cdf,caps),hist,digest,x,jobs


def explicit(s, caps, jobs, x):
    """Enumerate paths, anchor sequences, and all nonempty replica subsets."""
    out = np.zeros((2,8))
    policy = f.key(s.split,s.index,("S",0))
    subsets = [p for k in range(1,4) for p in combinations(range(3),k)]
    for block,b in product(range(2),range(2)):
        stages = list(range(int(f.FIRST[b]),int(f.FIRST[b+1])))
        hypothetical = list(product(range(3),repeat=len(stages)))
        group = []
        for q,i,a,label,w,remaining in jobs:
            if i//8!=block or b!=label:
                continue
            radio = 7+a
            def seconds(rate,path):
                result = (s.mb[stages[0]]+s.mb[f.M+b])/rate[radio]
                u = int(s.entry[a])
                for j,v in zip(stages+[f.M+b], path+(int(s.entry[a]),)):
                    if v>u:
                        result += sum(s.mb[j]/rate[3+2*k] for k in range(u,v))
                    else:
                        result += sum(s.mb[j]/rate[4+2*k] for k in range(v,u))
                    if j < f.M:
                        result += s.work[j,v]/rate[v]
                    u=v
                return result*w
            global_min = min(seconds(caps.max(0),p) for p in hypothetical)
            frame = {p:seconds(caps[i],p) for p in hypothetical}
            cap = remaining if i<15 else math.inf
            bounded = {p:max(global_min,min(t,cap)) for p,t in frame.items()}
            u = [uniform(policy^mix(q*f.M+j)) for j in stages]
            d = [tuple(np.flatnonzero(x[block,j])) for j in stages]
            assigned = tuple(h[int(r*len(h))] for r,h in zip(u,d))
            out[block] += [global_min,min(bounded.values()),0.,
                           min(bounded[p] for p in product(*d)),bounded[assigned],1.,
                           min(frame.values())>cap,frame[assigned]>cap]
            group.append((u,bounded))
        anchors = []
        for k in range(len(stages)):
            seq = sorted(group,key=lambda pair:pair[0][k])
            choices = [[min(t for p,t in costs.items() if p[k]==node) for node in range(3)]
                       for _,costs in seq]
            anchors.append(min(sum(z[v] for z,v in zip(choices,assignment))
                        for assignment in combinations_with_replacement(range(3),len(seq))))
        feasible_min = min(sum(costs[tuple(h[int(r*len(h))] for r,h in zip(u,rows))]
                               for u,costs in group)
                           for rows in product(subsets,repeat=len(stages)))
        assert max(anchors) <= feasible_min+1.e-8
        out[block,2] += max(anchors)
    return out


def test_all_bounds_by_enumeration(kernel):
    s,tape,h,d,x,jobs = synthetic()
    exact = explicit(s,tape[1],jobs,x)
    rows,mass = kernel.evaluate(s,tape,h,d,x)
    np.testing.assert_allclose(rows,exact,rtol=2e-13)
    assert rows[0,6] > 0 and rows[1,6] == 0
    assert rows[1,1] > 900.*h[-1].sum() > 0
    assert rows[:,2].sum() > rows[:,1].sum()
    assert rows[:,4].sum() > rows[:,3].sum()
    np.testing.assert_allclose(mass.sum(),sum(j[4] for j in jobs),rtol=1e-14)


def test_singleton_and_input_integrity(kernel):
    s,tape,h,d,x,_ = synthetic()
    x.fill(0)
    x[:,:,0]=1
    rows,_ = kernel.evaluate(s,tape,h,d,x)
    np.testing.assert_allclose(rows[:,3],rows[:,4],rtol=1e-13)
    with pytest.raises(ValueError,match="digest"):
        kernel.evaluate(s,tape,h,d^1,x)
    corrupted = h.copy()
    corrupted[0,0,0]+=1
    with pytest.raises(ValueError,match="counts"):
        kernel.evaluate(s,tape,corrupted,d,x)
    x[0,0]=0
    with pytest.raises(ArithmeticError,match="matrices"):
        kernel.evaluate(s,tape,h,d,x)

def test_existing_all_h6_peak_bound():
    """Optional full audit with the pre-existing, separate bound192 binary."""
    import ctypes as C
    import importlib.util
    import json
    import os

    prior = f.BASE/"bound"
    proofs = sorted((f.BASE/"frontier_a").glob("evidence_*/summary.json"))
    suffix = ".dll" if os.name=="nt" else ".so"
    compatible = [prior/(p.stem.split("_")[1]+suffix) for p in prior.glob("replay_*.cpp")
                  if p.read_text("ascii")==f.original._REPLAY]
    binaries = [b for b in compatible if b.is_file()]
    if not proofs or not binaries:
        pytest.skip("optional archived reference binary and full result not installed")
    with f.single_core():
        spec = importlib.util.spec_from_file_location("_existing_bound_reference",f.original.__file__)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        replay = C.CDLL(str(binaries[0])).replay
        replay.argtypes = [C.c_uint64,C.c_int]+[C.c_void_p]*4
        replay.restype = C.c_int
        reference._kernel = lambda: replay
        differences = []
        for first,n,steps in f.PANELS:
            path = f.BASE/f"h6_dev_{first}_512"
            for i in range(first,first+n):
                with np.load(path/f"{i}_{f.LABEL}_0.npz",allow_pickle=False) as z:
                    history = z["history"]
                assert len(history)==steps*8
                s = f.provision(f.draw("dev",i))
                digest = json.loads((path/f"{i}.json").read_bytes())[f.LABEL][0]["hash"]
                minimum = reference.lower(s,history,digest)
                for proof in proofs:
                    record = json.loads((proof.parent/f"{i}.json").read_bytes())
                    differences.append(abs(minimum-record["lower_s"]["peak_any"]))
        assert len(differences)==32*len(proofs) and max(differences)<1.e-12
        print(f"Independent peak check {len(differences)} systems, max abs {max(differences)} seconds, "
              f"reference SHA256 {f.sha(binaries[0])}")

def test_later_checkpoint_isolated_selection():
    from research.REBUILD192 import frontier_next as n
    assert n.panels(True)==((0,12,12),(24,12,12))
    assert n.panels(False)==f.PANELS
    for at in (896,1000,1536):
        assert n.snapshot(at).LABEL==f"h6_joint-{at}-base"
        assert f.LABEL=="h6_joint-512-base"
    with pytest.raises(ValueError,match="positive"):
        n.label(0)
    with pytest.raises(FileNotFoundError,match="Incomplete"):
        n.plan(f.BASE/"frontier_0896"/"missing",896,False)


def test_short_archive_and_input_identity():
    from research.REBUILD192 import frontier_next as n
    if not all((f.BASE/f"h6_dev_{i}_896"/"summary.json").exists() for i in (0,24)):
        pytest.skip("later checkpoint not installed")
    planned=n.plan(f.BASE,896,True)
    assert len(planned)==2
    assert len({n.preflight(896,spec)[0]["checkpoint_sha"] for spec in planned})==1
    import json
    if n.reference512() is not None:
        row=json.loads((n.REFERENCE/"0.json").read_bytes())
        assert n.compare512(row)["observed_difference_s"]==0
        row["arrival_digest"] ^= 1
        with pytest.raises(ArithmeticError,match="paired input"):
            n.compare512(row)
