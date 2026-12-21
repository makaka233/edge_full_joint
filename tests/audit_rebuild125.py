"""Exact root marginals on already-evaluated inputs. No physical steps or fitting."""
import json

import numpy as np
import torch

from agents.deployment.adaptive import choose
from agents.deployment.hierarchy import plans, decision
from training.adaptive_run import BASE, ROOT, Run
from training.agent_d_run import Simulation, Trainer, setup, save_json, version
from training.environment import Environment
from training.graph_attention import state


def root(model, ctx, caps):
    # At the root all 3**22 splits are legal, hence rows are independent
    # conditional on the selected mixture component (not marginally).
    for kids, left, right in plans(caps)[0].values():
        assert left.all() and right.all()
    u, gates = model(model.encode(ctx), torch.ones((22,32), dtype=torch.bool), 32)
    a, b = u[:, :, :16].mean(2), u[:, :, 16:].mean(2)
    lp = torch.stack((a,b,a+b), 2).log_softmax(2)
    both = lp[:, :, 2]
    w = gates.softmax(0)
    return dict(second=w[1].item(), both=float(w @ both.exp().sum(1)),
                full=float(w @ both.sum(1).exp()),
                conditional_entropy=float(-w @ (lp.exp()*lp).sum((1,2))))


@torch.no_grad()
def main():
    meta = json.loads((ROOT/"manifest.json").read_text())
    assert meta["done"] and __debug__
    sim = Simulation(setup(), limit=0)
    result = {}
    for seed in ("12401","12402"):
        folder = ROOT/seed
        last = Run.load(sim, folder/"policy-012.pt")
        ref = Trainer.load(sim, BASE/seed/"batch-00004.pt").agent
        init = Run.load(sim, folder/"policy-000.pt").agent
        retained = Run.load(sim, folder/f"policy-{last.best:03d}.pt").agent
        results = {tag: json.loads((folder/f"eval-2-{tag}.json").read_bytes())
                   for tag in ("init","best","old")}
        checks = []
        for i, row in enumerate(results["init"]):
            with Environment(sim.dll, row["seed"], 168, occupancy=True) as env:
                raw, bins = env.observe()
                frame = env.resources()
                ctx = state(raw, bins, frame, 0)
                caps = tuple(map(tuple, frame[32:96].reshape(2,32).T.astype(int)))
                first = row["steps"][0]
                x = np.unpackbits(np.frombuffer(bytes.fromhex(first["packed"]), np.uint8)).reshape(22,32)
                env.validate_layout(x)
                item = dict(seed=row["seed"], passed=(first["risk"]["reason"] == 0 and
                            first["risk"]["area"] < first["report"]["arrived"]))
                for key, agent in (("old",ref), ("init",init), ("best",retained), ("last",last.agent)):
                    item[key] = root(agent.actor, ctx, caps)
                    if key in results:
                        actual = results[key][i]
                        assert actual["seed"] == row["seed"]
                        rng = np.random.default_rng([125, int(seed), row["seed"], 0])
                        sampled, prob, info = decision(agent.actor, ctx, caps, rng)
                        assert np.packbits(sampled).tobytes().hex() == actual["steps"][0]["packed"]
                        assert abs(prob.item()-actual["steps"][0]["lp"]) < 1e-8
                        item[key]["component"] = info["mix"][0]
                    if key != "old":
                        lp = choose(agent.actor, ctx, caps, action=x)[1].item()
                        item[key]["delta"] = lp-first["lp"]
                        if key == "init":
                            assert abs(item[key]["delta"]) < 1e-8
                checks.append(item)
        result[seed] = checks
    save_json(ROOT/"audit.json", dict(sha=version(), data=result, calls=sim.calls))


if __name__ == "__main__":
    main()
