"""Two-period paired policy interventions on a matched warm state."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from training.rollout import direct_rollout, pairing, unpack


def compare(ref, alternative):
    """Report differences in the direction trained minus alternative."""
    pairs = []
    for r, a in zip(ref, alternative, strict=True):
        if r["seed"] != a["seed"] or r["steps"][0] != a["steps"][0]:
            raise ArithmeticError("warm-up diverged")
        pairing([(r["seed"], r["steps"]), (a["seed"], a["steps"])])
        item = dict(scene=r["seed"], warmup_failure=len(r["steps"]) == 1)
        if not item["warmup_failure"]:
            x, y = (unpack(row["steps"][1]["packed"]) for row in (r, a))
            item.update(changed=bool((x != y).any()), count_match=bool((x.sum(1) == y.sum(1)).all()),
                        severe_delta=int(r["severe"])-int(a["severe"]),
                        risk_delta=int(r["status"] == "risk")-int(a["status"] == "risk"),
                        both_window=r["status"] == a["status"] == "window",
                        residence_delta=r["sum_s"]-a["sum_s"])
        pairs.append(item)
    active = [p for p in pairs if not p["warmup_failure"]]
    full = [p["residence_delta"] for p in active if p["both_window"]]
    return dict(pairs=pairs, intervened=len(active), changed=sum(x["changed"] for x in active),
                exact_count_pairs=sum(x["count_match"] for x in active), both_window=len(full),
                faster=sum(x < 0 for x in full), identical=full.count(0),
                median_delta_s=float(np.median(full)) if full else None,
                severe_delta=sum(x["severe_delta"] for x in active), risk_delta=sum(x["risk_delta"] for x in active))


def run(folder, tools):
    setup, make, restore, fingerprint, identity, metrics, write = tools
    original = json.loads((folder/"status.json").read_bytes())
    cfg = original["config"]
    if original["state"] != "completed" or cfg["experiment"] not in ("REBUILD161", "REBUILD162"):
        raise ValueError("requires completed round-policy training")
    first = 161710001 if cfg["experiment"] == "REBUILD161" else 162710001
    scenes = list(range(first, first+8))
    held = cfg["development"]+cfg["test"]+cfg["acceptance"]+[cfg["repeat"]]
    train = range(cfg["train_start"], cfg["train_start"]+cfg["scenes"]*cfg["updates"])
    if any(s in train or s in held for s in scenes):
        raise ValueError("scene overlap")
    devices = setup(cfg)
    output = folder/"factorial"
    output.mkdir(exist_ok=False)
    report = dict(state="running", scenes=scenes, version=identity(), calls=0, results={})

    def reserve(n):
        report["calls"] += n
        write(output/"status.json", report)

    try:
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            for seed in cfg["seeds"]:
                cold = make(devices, cfg, seed).eval()
                if fingerprint(cold) != original["initial"][str(seed)]:
                    raise ArithmeticError("wrong random initialization")
                rows, arms = {}, {}
                for arm in ("trained", "initial_quantity", "initial_placement", "permuted_graph"):
                    model = make(devices, cfg, seed)
                    restore(folder, original, seed, model)
                    report["current"] = [seed, arm]

                    def after_period(batch):
                        write(output/"latest.json", dict(seed=seed, arm=arm, rows=batch))
                        if any(len(row["steps"]) != 1 for row in batch):
                            return
                        if arm == "initial_quantity":
                            model.quantity.load_state_dict(cold.quantity.state_dict())
                        if arm == "initial_placement":
                            model.placement.load_state_dict(cold.placement.state_dict())
                        if arm == "permuted_graph":
                            order = torch.tensor(np.random.default_rng(161701).permutation(32))
                            for x in (model.placement.paths, model.placement.path_seconds):
                                x.copy_(x[order][:, order])

                    rows[arm], _ = direct_rollout(devices[0], pool, model, scenes, 2, 16107, reserve,
                                                   progress=after_period)
                    arms[arm] = metrics(rows[arm])
                    write(output/f"{seed}-{arm}.json", dict(metrics=arms[arm], rows=rows[arm]))
                report["results"][str(seed)] = dict(arms=arms, comparisons={
                    arm:compare(rows["trained"], values) for arm, values in rows.items() if arm != "trained"})
                write(output/"status.json", report)
        report.update(state="completed", current=None)
    except BaseException as exc:
        report.update(state="interrupted", error=repr(exc))
        raise
    finally:
        write(output/"status.json", report)
    return output
