"""Compare the original sampled actor gradient to its raw Monte Carlo counterpart.

Read completed records only. Does not step an optimizer or sample a trajectory.
"""
import argparse
import json
from pathlib import Path

from .milestones import (LENGTH, SCALE, check, digest, events_through, inputs,
                         load_models, np, torch)


def compare(path, n):
    torch.set_num_threads(1)
    records = events_through(path, n)
    models, snapshots = load_models(path, records, n)
    gradients = [r for r in records if r["event"] == "gradient"]
    results = []
    source = {f.name: digest(f) for f in (Path(__file__), Path(__file__).with_name("milestones.py"),
                                         *sorted(Path("agents/deployment").glob("*.py")))}
    for task, model in enumerate(models[:-1], 1):
        target = path/f"gradient_review{task:03d}.json"
        base = path/f"task{task:03d}_routes.npy"
        records_t = [r for r in records if r["event"] == "period" and r["task"] == task]
        check(len(records_t) == LENGTH, "wrong episode length")
        fingerprint = dict(task=task, source=source, routes=digest(base),
                           before=snapshots[task-1]["sha256"], gradient=gradients[task-1],
                           periods=[digest(path/f"task{task:03d}_period{i:03d}.npz")
                                    for i in range(1, LENGTH+1)])
        if target.exists():
            cached = json.loads(target.read_text("utf8"))
            if cached["inputs"] == fingerprint:
                results.append(cached["result"])
                continue
        routes = np.load(base)
        params = tuple(model.actor.parameters())
        cost = np.cumsum([r["cost"]/SCALE for r in records_t[::-1]])[::-1]
        raw, actual = [torch.zeros_like(torch.nn.utils.parameters_to_vector(params).detach())
                       for _ in range(2)]
        for period in range(LENGTH, 0, -1):
            obs, act, _, _, logits, centered, _ = inputs(path, task, period, routes,
                                                        model.physics.encoder.units)
            ell, v, *_ = model.replay(obs, act, values=True)
            check(float((ell.detach().double()-logits).abs().max()) < 2.e-5, "replay drift")
            g = float(cost[period-1])
            for vec, w, keep in ((raw, g, True), (actual, g - v.detach().double(), False)):
                obj = (ell.double() @ (w*centered)) / (704*LENGTH)
                grad = torch.autograd.grad(obj, params, retain_graph=keep)
                vec.add_(torch.nn.utils.parameters_to_vector(grad))
        check(np.isclose(actual.norm().item(), gradients[task-1]["norm"], rtol=1.e-4, atol=1.e-6),
              "training actor gradient norm not reproduced")
        x, y = raw.double(), actual.double()
        check(x.norm() > 0 and y.norm() > 0, "zero gradient")
        result = dict(task=task, raw_norm=x.norm().item(), actual_norm=y.norm().item(),
                      relative_effect=float((x-y).norm()/x.norm()),
                      cosine=float((x@y)/(x.norm()*y.norm())))
        part = target.with_suffix(".json.part")
        part.write_text(json.dumps(dict(inputs=fingerprint, result=result), allow_nan=False), "utf8")
        part.replace(target)
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--through", required=True, type=int)
    options = parser.parse_args()
    compare(options.path, options.through)
