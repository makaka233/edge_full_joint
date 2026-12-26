"""Replay a saved task prefix without simulator calls or parameter updates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from agents.deployment.legality import Legality
from agents.deployment.policy import AgentD


@torch.no_grad()
def audit(run, task, count):
    root = Path(run)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    torch.set_num_threads(meta["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(meta["seed"])
    model = AgentD()
    start = "init.pt" if task == 1 else f"task{task-1:03d}.pt"
    # Run metadata stores torch.__version__ as the TorchVersion string subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(root / start, map_location="cpu", weights_only=True)
    if task == 1:
        for key, p in model.state_dict().items():
            torch.testing.assert_close(p, saved["model"][key], rtol=0., atol=0.)
    else:
        model.load_state_dict(saved["model"])
    stream = np.random.SeedSequence([meta["seed"]+task-1, 173]).spawn(3)
    rng = np.random.default_rng(stream[1])
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf8").splitlines()]
    rows = [r for r in events if r["event"] == "period" and r["task"] == task]
    if count < 1 or len(rows) < count:
        raise ValueError("requested prefix unavailable")
    routes = np.load(root / f"task{task:03d}_routes.npy")
    prev = np.zeros((22, 32))
    prior = np.zeros(3296)
    error = area = total = 0.
    for i, r in enumerate(rows[:count], 1):
        with np.load(root / f"task{task:03d}_period{i:03d}.npz") as z:
            data = dict(z)
        # No current action, costs or feedback passed to the actor.
        obs = {key: data[key] for key in ("history", "valid", "nodes", "stages", "links",
                                          "residual", "alpha", "beta", "prior_feedback", "previous")}
        obs.update(routes=routes, t=int(data["t"]))
        np.testing.assert_array_equal(obs["previous"], prev)
        np.testing.assert_array_equal(obs["prior_feedback"], prior)
        if i > 1:
            np.testing.assert_allclose(obs["residual"], prior[-168:], atol=1e-7, rtol=0.)
        if i == 1:
            legal = Legality(obs["stages"][:, -2:], obs["nodes"][:, 1:])
        action = model.sample(obs, legal, rng)
        for k in ("layout", "order", "masks"):
            np.testing.assert_array_equal(data[k], getattr(action, k))
        np.testing.assert_allclose(data["logits"], action.logits, atol=2.e-5, rtol=0.)
        if sha256(action.layout.tobytes()).hexdigest() != r["action_sha256"]:
            raise ValueError("matrix hash differs")
        _, _, ids = action.unpack()
        logits = model.replay(obs, action).double()
        error = max(error, (logits - torch.from_numpy(data["logits"])[ids]).abs().max().item())
        if error > 2.e-5 or r["arrived"] != r["pending"] + r["completed"]:
            raise ValueError("probability or conservation mismatch")
        area += float(data["cost"])
        np.testing.assert_allclose(area, r["delay"]+r["age"], rtol=1.e-7, atol=1.e-5)
        total += len(ids)
        prev, prior = action.layout, data["feedback"]
    return dict(revision=meta["revision"], task=task, periods=count, free=int(total),
                replay_max=error, observed_area=area, last_pending=rows[count-1]["pending"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--task", type=int, default=1)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.task, args.count), allow_nan=False))
