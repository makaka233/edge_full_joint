"""Cost of action pairing at two frozen decisions. No optimizer and no parameter writes."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import provision, draw, key
from simulation.world192 import OUT, STEP
from training.admission192 import run, frozen
from training.calibration192 import LABELS
from training.persistlogin192 import digest
from training.run192 import start, write
from training.learn192 import paired_gradient, vector
from research.REBUILD192.paired_runs import require
from research.REBUILD192.four_variance import pairing, report

SYSTEMS = tuple(range(19647000, 19647048))
WIDTH = 3387


def score(actor, e):
    """All prefix scores for the same physical action summed, without averaging."""
    scores, errors = [], []
    for tr in e.traces:
        lp, _ = tr.replay(actor)
        err = float(np.abs(lp.detach().numpy()-tr.logp).max())
        require(np.isfinite(err) and err <= 1.e-7, "replay likelihood")
        errors.append(err)
        gradients = torch.autograd.grad(lp.sum(), tuple(actor.parameters()))
        scores.append(torch.cat([p.flatten() for p in gradients]).numpy())
    scores = np.stack(scores)
    require(scores.dtype == np.float64 and scores.shape == (12, WIDTH)
            and np.isfinite(scores).all(), "score shape")
    return scores, max(errors)


def extract(actor, episodes):
    if len(episodes) != 4:
        raise ValueError("four independent samples required")
    areas, rows, peak = [], [], 0.
    for arm,e in enumerate(episodes):
        z = e.tape
        require(e.row["arm"] == arm and e.row["hash"] == episodes[0].row["hash"]
                and e.row["requests"] == z["history"].sum() == z["hist"].sum(),
                "identity and closure")
        for k in ("history","opening","market","indices","rates"):
            np.testing.assert_array_equal(z[k],episodes[0].tape[k])
        v = z["exposure"].sum(1)
        np.testing.assert_allclose(v,z["frames"][:,3].reshape(12, STEP).sum(1),rtol=2.e-8)
        np.testing.assert_allclose(v.sum(),e.row["total"],rtol=2.e-8)
        areas.append(v)
        s,err = score(actor,e)
        rows.append(s)
        peak = max(peak,err)
    h = pairing(np.stack(rows), np.stack(areas))
    g, record = paired_gradient(actor,episodes[0],episodes[1])
    peak = max(peak,record["max_error"])
    np.testing.assert_allclose(h[0,0],g.numpy(),atol=1.e-5,rtol=1.e-8)
    return dict(scores=np.stack(rows),areas=np.stack(areas),pairs=h), peak


def one(s, tape, name, model, out):
    before = vector(model[0])
    args = SimpleNamespace(seed=key(s.split,s.index,"eval"),steps=12)
    episodes = [run(s,tape,*model,0,arm,args) for arm in range(4)]
    data, err = extract(model[0], episodes)
    require(torch.equal(before, vector(model[0])), "changed actor")
    files = {}
    for e in episodes:
        path = out/f"{s.index}_{name}_{e.row['arm']}.npz"
        np.savez_compressed(path, **e.tape)
        files[path.name] = digest(path)
    path = out/f"{s.index}_{name}_scores.npz"
    np.savez_compressed(path, **data)
    files[path.name] = digest(path)
    write(out/f"{s.index}_{name}.json",dict(files=files,rows=[e.row for e in episodes],
                                             max_error=err, seed=args.seed))
    return data["pairs"], np.array([[e.row["requests"],e.row["total"],
                                    e.row["backlog"]>10000,e.row["elapsed_physical"]>87300]
                                   for e in episodes]),err


def results(records):
    h, rows, errors = zip(*records)
    v = report(np.stack(h))
    n, total, severe, drain = np.stack(rows).reshape(-1,4).T
    failed = (severe+drain)>0
    v0 = v["variance_2x2"]
    gain = v["gain"]/v0 if v0 > 0 else None
    passed = (gain is not None and gain >= .1 and v["ci95"]["gain"][0]>0
              and min(v["leave_one"]["gain"])>0)
    return dict(estimate=v, fraction=gain, supported=bool(passed), maximum_error=max(errors),
                requests=int(n.sum()),delay=total.sum()/n.sum(),episodes=len(n),
                severe=int(severe.sum()),drain=int(drain.sum()),failed=failed.sum(),
                area_share_failed=total[failed].sum()/total.sum())


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = {}
    for name,(n,meta,stamp) in LABELS.items():
        require(digest(OUT/name/"run.json")==meta and digest(OUT/name/f"w{n:05d}.pt")==stamp,
                "frozen origin")
        models[name], got = frozen(name,n)
        require(got==stamp and models[name][-1] is not None, "invalid source")
    out = start(args)
    now = json.loads((out/"run.json").read_bytes())
    for name in models:
        old = json.loads((OUT/name/"run.json").read_bytes())
        require(old["dll"]==now["dll"] and all(now["hashes"].get(k)==v for k,v in old["hashes"].items())
                and now["hashes"]["four192.py"]==digest(Path(__file__)), "source mismatch")
    script = Path("research/REBUILD192/four_variance.py")
    stamp = digest(script)
    write(out/"design.json",dict(sources=LABELS,systems=SYSTEMS,analysis=stamp,
                                 protocol=digest(Path("research/REBUILD192/FOUR.md"))))
    tick = time.perf_counter()
    records = {name:[] for name in models}
    for ix in SYSTEMS:
        s = provision(draw("audit",ix))
        tape = s.exogenous(12*STEP)
        for name,model in models.items():
            records[name].append(one(s,tape,name,model,out))
        print(ix,round(time.perf_counter()-tick,2), flush=True)
    require(stamp==digest(script),"source drift")
    q = {name:results(data) for name,data in records.items()}
    write(out/"summary.json",dict(seconds=time.perf_counter()-tick,results=q,
                                 support=all(r["supported"] for r in q.values())))
