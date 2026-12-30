"""Reconcile actual H10 paths, full score archives and updated actor vectors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from research.REBUILD192.paired_runs import require
from simulation.catalog192 import key
from simulation.world192 import OUT
from training.field192 import initial
from training.learn192 import vector
from training.persistlogin192 import physical, digest
from training.quartet192 import frozen
from training.run192 import write


def derive(s,a):
    # Independently sum each future difference, then differentiate each path.
    idx = [(0,1),(2,3),(0,2),(1,3),(0,3),(1,2)]
    g = []
    for i,j in idx:
        gap = a[i]-a[j]
        future = np.array([gap[t:].sum() for t in range(len(gap))])
        g.append(((s[i]-s[j]).T@future)/2)
    return np.stack(g)


def rows(path,n):
    with path.open("rb") as f:
        data = [f.readline() for _ in range(n)]
    require(all(r.endswith(b"\n") for r in data), "missing full records")
    return [json.loads(r) for r in data], sha256(b"".join(data)).hexdigest()


def audit(source,through):
    d = OUT/source
    updates, ush = rows(d/"updates.jsonl",through)
    episodes, esh = rows(d/"episodes.jsonl",through*4)
    info = json.loads((d/"run.json").read_bytes())
    seed = int(info["argv"][info["argv"].index("--seed")+1])
    first, stamp = frozen(source,0)
    expected = initial(seed)
    for x,y in zip(first[:2],expected[:2]):
        torch.testing.assert_close(vector(x),vector(y),rtol=0,atol=0)
    require(not len(first[3]) and first[4] is None and not first[2].table.any(), "nonempty initialization")
    actor = vector(first[0]).numpy()
    checked, peak, difference, updates_n = [], 0., 0., 0
    previous_counts = first[3]
    for u, record in enumerate(updates, 1):
        seed_ix = key("fit",seed,("estate",u,0))
        curr = episodes[4*u-4:4*u]
        require(len({r["hash"] for r in curr})==1 and record["update"]==u, "source")
        areas, common = [], {}
        for arm,r in enumerate(curr):
            require((r["index"],r["arm"],r["seed"],r["update"],r["observations"],r["steps"]) ==
                    (seed_ix,arm,seed,u,u-1,12), "episode index")
            path = d/f"e{u:05d}_{seed_ix}_{arm}.npz"
            with np.load(path,allow_pickle=False) as z:
                physical(r,z)
                for name in ("opening","history","market","indices","rates"):
                    val = z[name]
                    np.testing.assert_array_equal(common.setdefault(name,val),val)
                areas.append(z["exposure"].sum(1))
                np.testing.assert_allclose(r["area_return"], -sum(areas[-1]), rtol=2.e-8)
            checked.append(digest(path))
        path = d/f"score_{u:05d}.npz"
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(areas,z["areas"])
            s = z["scores"]
            require(s.shape == (4,12,3387) and np.isfinite(s).all() and np.max(z["errors"]) <= 1.e-7,
                    "scores")
            peak = max(peak,float(np.max(z["errors"])))
            g = derive(s,z["areas"])
        checked.append(digest(path))
        norms = np.linalg.norm(g,axis=1)
        np.testing.assert_allclose(norms,[v["norm"] for v in record["pair"]],rtol=1.e-10,atol=1.e-6)
        grads = g/(norms[:,None]+1.e-12)
        target = actor-.04*grads.mean(0)
        model, tag = frozen(source,u)
        checked.append(tag)
        current = vector(model[0]).numpy()
        np.testing.assert_allclose(current,target,rtol=0,atol=1.e-10)
        diff = np.linalg.norm(current-actor)
        np.testing.assert_allclose(record["delta"],diff,rtol=1.e-10,atol=1.e-13)
        updates_n += int(diff>0.)
        require(record["changed"] == updates_n, "update counter")
        difference = max(difference,float(np.max(np.abs(current-target))))
        np.testing.assert_array_equal(model[3][:-1],previous_counts)
        np.testing.assert_array_equal(model[3][-1],common["history"][:8].sum((0,1)))
        previous_counts, actor = model[3],current
    return dict(source=source, seed=seed, begin_sha=stamp, through=through, actual=updates_n,
                tape_checks=len(episodes),requests=sum(r["requests"] for r in episodes),
                unique_arrivals=sum(r["requests"] for r in episodes[::4]),
                run_sha=digest(d/"run.json"), update_sha=ush, episode_sha=esh,
                max_action_error=peak, max_parameter_error=difference, files=checked,
                audit_sha=digest(Path(__file__)), revision=info["revision"])


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--out",required=True)
    args.add_argument("--source",required=True)
    args.add_argument("--through",type=int,required=True)
    opt = args.parse_args()
    require(opt.source.isidentifier() and opt.out.isidentifier() and opt.through>0, "path")
    torch.set_num_threads(1)
    tick = time.perf_counter()
    result = audit(opt.source,opt.through)
    result["wall"] = time.perf_counter()-tick
    dest = OUT/opt.out
    dest.mkdir()
    write(dest/"summary.json", result)
    print(result["through"],result["actual"],result["max_parameter_error"],result["max_action_error"])


if __name__=="__main__":
    main()
