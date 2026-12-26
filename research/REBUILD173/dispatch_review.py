"""Exploratory audit of the own-coordinate dispatch contrast on real free positions.

Uses only the pre-update behavior model, never the subsequent fit. A site with
no deployment receives zero NEW dispatches of that stage. This is a test only,
not a constraint, loss or feature of the trained network.
"""
import argparse
import json
from pathlib import Path

from .milestones import (LENGTH, check, digest, events_through, inputs,
                         load_models, np, torch)


def summary(data):
    d, m, y, x, p = data.T
    v = p*(1-p)
    assigned = y > 0
    check(not y[x == 0].any(), "dispatch to absent deployment")
    check(assigned.any(), "no dispatch evidence")
    score = 2*(x-p)*d*(y-m) - v*d**2
    # Variance-weighted mean of E[Y|X=1,H] - E[Y|X=0,H].
    # The observed numerator has conditional mean p*(1-p)*Delta.
    return dict(free=len(x), deployed=int(x.sum()), assigned=int(assigned.sum()),
                negative=int((d < 0).sum()), negative_assigned=int((d[assigned] < 0).sum()),
                mass=v.sum(), observed_numerator=((1-p)*y).sum(), predicted_numerator=(v*d).sum(),
                predicted_zero_mae=np.abs(m-p*d).mean(), score=score.mean(),
                score_no_baseline=(2*(1-p)*d*y-v*d**2).mean())


def pool(rows):
    def total(key):
        return sum(row[key] for row in rows)
    def weighted(key):
        return sum(row[key]*row["free"] for row in rows)/total("free")
    return dict(first=rows[0]["task"], last=rows[-1]["task"], free=total("free"),
                deployed=total("deployed"), assigned=total("assigned"),
                negative_fraction=total("negative")/total("free"),
                negative_when_assigned=total("negative_assigned")/total("assigned"),
                observed_units=total("observed_numerator")/total("mass"),
                predicted_units=total("predicted_numerator")/total("mass"),
                predicted_zero_mae=weighted("predicted_zero_mae"),
                score=weighted("score"), score_no_baseline=weighted("score_no_baseline"),
                positive_tasks=sum(int(row["score"] > 0) for row in rows))


@torch.no_grad()
def audit(path, n):
    torch.set_num_threads(1)
    records = events_through(path, n)
    models, snapshots = load_models(path, records, n)
    result = []
    source = {f.name: digest(f) for f in (Path(__file__), Path(__file__).with_name("milestones.py"),
                                         *sorted(Path("agents/deployment").glob("*.py")))}
    for task, model in enumerate(models[:-1], 1):
        base = path / f"task{task:03d}_routes.npy"
        cache = path / f"dispatch_task{task:03d}.json"
        key = dict(code=source, model=snapshots[task-1]["sha256"], routes=digest(base),
                   periods=[digest(path/f"task{task:03d}_period{i:03d}.npz") for i in range(1, LENGTH+1)])
        if cache.exists():
            prior = json.loads(cache.read_text("utf8"))
            if prior["inputs"] == key:
                result.append(prior["result"])
                continue
        routes = np.load(base)
        rows = []
        for t in range(1, LENGTH+1):
            obs, act, y, e, logits, _, _ = inputs(path, task, t, routes, model.physics.encoder.units)
            ell, _, _, m, d = model.replay(obs, act, values=True)
            check(float((ell.double() - logits).abs().max()) < 2.e-5, "policy replay mismatch")
            j = np.arange(len(e))
            rows.append(np.column_stack((d[j, e], m[j, e], y[e], act.layout.ravel()[e],
                                         logits.sigmoid())))
        row = dict(task=task, **summary(np.concatenate(rows)))
        result.append(row)
        tmp = cache.with_suffix(".part")
        tmp.write_text(json.dumps(dict(inputs=key, result=row), allow_nan=False), "utf8")
        tmp.replace(cache)
        print(task, row["free"], row["score"], flush=True)
    windows = [pool(result[a:b]) for a,b in [(0,5),(5,10),(10,n),(0,n)] if a < n]
    out = dict(through=n, units="10,000 new dispatches", tasks=result, windows=windows,
               design="Exploratory, post-hoc, free positions only. No inference of policy benefit.")
    (path/f"dispatch_review{n:03d}.json").write_text(json.dumps(out, indent=2, allow_nan=False), "utf8")
    print(json.dumps(windows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    audit(args.run, args.through)
