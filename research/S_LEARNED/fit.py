"""Fit dispatch action costs from independent simulator interventions within each state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .ranker import FEATURE_NAMES, LearnedRanker


def load_groups(paths):
    """Every action in a group has the same initial physical state and future arrivals."""
    result = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            x, y, group = data["x"], data["y"], data["group"]
            if (x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or x.shape[0] != y.size
                    or y.ndim != 1 or group.shape != y.shape or not np.isfinite(x).all()
                    or not np.isfinite(y).all()):
                raise ValueError(f"Invalid physical labels in {path}")
            for key in np.unique(group):
                selected = group == key
                if selected.sum() < 2:
                    raise ValueError("Each group needs at least two actions")
                result.append((x[selected].copy(), y[selected].copy()))
    return result


def pack(groups, shuffle_rng=None):
    k = max(len(y) for _, y in groups)
    x = np.zeros((len(groups), k, len(FEATURE_NAMES)), dtype="float32")
    y = np.zeros((len(groups), k), dtype="float32")
    mask = np.zeros((len(groups), k), dtype=bool)
    for i, (features, costs) in enumerate(groups):
        n = len(costs)
        x[i, :n] = features
        if shuffle_rng is not None:
            costs = shuffle_rng.permutation(costs)
        # The shared future arrivals contribute a large common offset. Centering
        # within state cancels it exactly; seconds*10 matches observation time units.
        y[i, :n] = 10 * (costs - np.mean(costs))
        mask[i, :n] = True
    return tuple(torch.from_numpy(v) for v in (x, y, mask))


def group_loss(predictions, labels, mask):
    counts = mask.sum(dim=-1, keepdim=True)
    center = (predictions * mask).sum(dim=-1, keepdim=True) / counts
    loss = F.smooth_l1_loss(predictions - center, labels, beta=.3, reduction="none")
    return ((loss * mask).sum(dim=-1, keepdim=True) / counts).mean()


@torch.no_grad()
def audit(model, packed):
    x, labels, mask = packed
    q = model(x)
    chosen = q.masked_fill(~mask, torch.inf).argmin(-1)
    best = labels.masked_fill(~mask, torch.inf).min(-1).values
    regret = labels.gather(1, chosen[:, None]).squeeze(1) - best
    return dict(groups=len(labels), actions=int(mask.sum()), huber=float(group_loss(q, labels, mask)),
                observed_regret_ms=float(regret.mean() * 100),
                argmin_hit_fraction=float((regret < 1e-6).float().mean()))


def fit(args):
    train_paths = sorted({p.resolve(strict=True) for p in args.train})
    validation_paths = sorted({p.resolve(strict=True) for p in args.validation})
    if set(train_paths) & set(validation_paths):
        raise ValueError("A physical label file cannot occur in both fitting and validation")
    def digest(p):
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    ids = {str(p):digest(p) for p in train_paths + validation_paths}
    if len(set(ids.values())) != len(ids):
        raise ValueError("Duplicate physical label file contents")
    seen_keys = set()
    continuation = None
    for split, paths in (("train", train_paths), ("validation", validation_paths)):
        for path in paths:
            meta = json.loads(path.with_name("receipt.json").read_bytes())
            case = meta["case"]
            source = meta.get("continuation", {"mode": "p3"})
            if (source.get("mode") not in ("p3", "learned")
                    or source["mode"] == "learned" and not (source.get("model_sha256") and "model_seed" in source)
                    or continuation is not None and continuation != source):
                raise ValueError(f"Mixed or invalid frozen continuation for {path}")
            continuation = source
            if (meta["split"] != split or case["split"] != "train" or case["part"] != "DS"
                    or tuple(meta["feature_names"]) != FEATURE_NAMES or case["id"] in seen_keys):
                raise ValueError(f"Invalid or overlapping demand split for {path}")
            seen_keys.add(case["id"])
    train = pack(load_groups(train_paths), np.random.default_rng(90871) if args.shuffle_outcomes else None)
    validation = pack(load_groups(validation_paths))
    torch.set_num_threads(1)
    model = LearnedRanker(args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0005)
    generator = torch.Generator().manual_seed(args.seed + 1939)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    history = []
    best = None
    best_weights = None
    for step in range(args.steps + 1):
        if step % 100 == 0 or step == args.steps or step == args.endpoint_step:
            diagnostics = audit(model, validation)
            history.append(dict(step=step, fit=audit(model, train), validation=diagnostics))
            # Choose only between checkpoints learned on the fitting split.
            # Validation costs are real simulator measurements on separate training demand.
            key = (diagnostics["observed_regret_ms"], diagnostics["huber"])
            if step and (args.endpoint_step is None or step == args.endpoint_step) and (best is None or key < best[0]):
                best = (key, step)
                best_weights = {k:t.detach().clone() for k,t in model.state_dict().items()}
        if step == args.steps:
            break
        idx = torch.randint(len(train[1]), (args.batch,), generator=generator)
        x, y, mask = (v[idx] for v in train)
        loss = group_loss(model(x), y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
    registration = dict(seed=args.seed, steps=args.steps, batch=args.batch, continuation=continuation,
                        shuffled_outcomes=args.shuffle_outcomes, chosen_step=best[1], fixed_endpoint=args.endpoint_step,
                        train_receipts={str(p.parent.name)+"/"+p.name:ids[str(p)] for p in train_paths},
                        validation_receipts={str(p.parent.name)+"/"+p.name:ids[str(p)] for p in validation_paths})
    torch.save(dict(kind="learned_dispatch_v1", seed=args.seed, features=list(FEATURE_NAMES),
                    state_dict=best_weights, training=registration), folder / "ranker.pt")
    with (folder / "fit.json").open("x", encoding="utf-8") as f:
        json.dump(dict(**registration, history=history), f, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(dict(seed=args.seed, selected_step=best[1], groups_train=len(train[0]),
                     groups_valid=len(validation[0]), regret_initial=history[0]["validation"]["observed_regret_ms"],
                     regret_fitted=best[0][0])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--endpoint-step", type=int, help="Use the same learned checkpoint step for control arms")
    parser.add_argument("--shuffle-outcomes", action="store_true")
    args = parser.parse_args()
    if args.endpoint_step is not None and not 1 <= args.endpoint_step <= args.steps:
        parser.error("--endpoint-step must be within the update budget")
    if args.steps < 1 or args.batch < 1:
        parser.error("Positive update and batch counts required")
    fit(args)
