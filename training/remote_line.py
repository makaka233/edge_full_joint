"""Run a single locked remote seed in its own process."""
from datetime import datetime, timezone
import os
from time import sleep
from types import SimpleNamespace

import numpy as np
import torch

from .paired import checkpoint, map_layout, read, require, verify_training
from .prefix_run import run_prefix
from .remote_report import acceptance, behavior, summarize_group
from .rollout import atomic, cohort, digest


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_pilot(folder, matching=False):
    """Recompute checks from the second durable checkpoint, even after a restart."""
    second = checkpoint(folder, 8, reference_segments=3 if matching else 42)
    require(len(second["lanes"]) == 8, "missing pilot lane")
    rows = [read(folder/f"update-{i:03}.json") for i in (1, 2)]
    graph = "graph_grad" if matching else "upstream_grad"
    heads = ("match_grad", "quantity_grad") if matching else ("stage_grad", "continue_grad")
    require(rows[0][graph] == 0 and rows[1][graph] > 0, "hidden gradient")
    if matching:
        require(rows[0]["history_grad"] == 0 and rows[1]["history_grad"] > 0
                and all(u["trace_e"] > 0 for u in rows), "trace verification failed")
        np.testing.assert_allclose(second["traces"].norm(dim=(0, 2)).numpy(),
                                   [rows[1]["trace_e"], rows[1]["trace_f"]])
    for i, u in enumerate(rows):
        require(u["index"] == i+1 and u["n"] == 32 and u["history_size"] == i
                and not u["terminal"] and u["replay_error"] <= 2e-5
                and all(u[k] > 0 for k in (*heads, "actor_change", "critic_change")), "invalid pilot")
    reports = []
    for lane in second["lanes"]:
        require([s["policy_version"] for s in lane.history] == [0]*4+[1]*4, "pilot policy order")
        reports.append(lane.history[3]["report"])
    area = np.array([r["delay"]+r["age"] for r in reports])
    count = np.array([r["arrived"] for r in reports])
    np.testing.assert_allclose(rows[0]["reference_s"], (area.sum()-area)/(count.sum()-count))
    np.testing.assert_allclose(rows[1]["reference_s"], area.sum()/count.sum())


def record(folder, filename, data):
    # The read-only status command may briefly have a Windows file handle open.
    for attempt in range(6):
        try:
            atomic(folder/filename, data)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(.05)


def fixed_control(base, catalog):
    mapped = {}

    def control(seed, frame):
        if seed not in mapped:
            mapped[seed] = map_layout(base, catalog, frame[32:64], frame[64:96])
        return mapped[seed]

    return control


def run_line(root, cfg, versions, dll, catalog, base):
    matching = cfg.get("matching48", False)
    require(matching == (base is None), "control and algorithm mismatch")
    train = root/"train"
    groups = cfg["train_groups"]
    panel = [(l.seed, l.policy_seed) for l in cohort(cfg, "eval", 0)]

    def status(stage):
        record(root, "status.json", dict(stage=stage, pid=os.getpid(), utc=now()))
        print(now(), stage, flush=True)

    def execute(name, *, limit=float("inf"), weights=None, fixed=None):
        training = name == "train"
        folder = root/name
        args = SimpleNamespace(root=root, name=name, command="train" if training else "evaluate",
                               groups=groups if training else 1, weights=weights,
                               until_boundary=float("inf"), until_update=limit, verify=False,
                               resume=(folder/"checkpoint.pt").exists())

        def progress(tick, group, updates):
            if training and group and tick == group*168:
                result = summarize_group(train/f"group-{group:03}.json")
                record(root, f"train-{group:03}.json", result)
            record(root, f"progress-{name}.json",
                   dict(tick=tick, group=group, updates=updates, utc=now()))

        if args.resume:
            # A crash between the model commit and its small status file must not
            # force a new rollout or leave gaps in the eventual return package.
            saved = torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=False)
            if training:
                for i in range(1, saved["group"]+1):
                    if not (root/f"train-{i:03}.json").exists():
                        record(root, f"train-{i:03}.json", summarize_group(train/f"group-{i:03}.json"))
            del saved
        run_prefix(args, cfg, dll, catalog, fixed=fixed, on_commit=progress)
        if limit == float("inf"):
            totals = read(folder/"results.json")
            require(totals["groups_done"] == args.groups and
                    totals["periods"] == args.groups*168*8, "wrong period count")
            # Also repair a missing progress sidecar if interrupted after the final commit.
            progress(args.groups*168, args.groups, totals["updates"])

    if not (root/"pilot.json").exists():
        status("pilot")
        saved = train/"checkpoint.pt"
        tick = torch.load(saved, map_location="cpu", weights_only=False)["tick"] if saved.exists() else 0
        require(tick <= 8, "pilot evidence missing")
        if tick <= 4:
            execute("train", limit=1)
            checkpoint(train, 4, reference_segments=cfg["reference_segments"])
        execute("train", limit=2)
        verify_pilot(train, matching)
        atomic(root/"pilot.json", dict(utc=now(), updates=2, verified=True))
    status("training")
    require((train/"checkpoint.pt").is_file(), "missing training checkpoint")
    execute("train")
    verify_training(train, groups, matching=matching)
    rows = {}
    for version in (versions if matching else [*versions, "R0"]):
        fixed = version == "R0"
        name = "fixed-r0" if fixed else f"eval-{version:03}"
        status(name)
        policy = None if fixed else train/f"policy-{version:03}.pt"
        execute(name, weights=policy, fixed=fixed_control(base, catalog) if fixed else None)
        folder = root/name
        result = summarize_group(folder/"group-001.json")
        require([(l["seed"], l["policy_seed"]) for l in result["trajectories"]] == panel,
                "unexpected panel")
        result["weights_sha256"] = digest(policy) if policy else None
        result["behavior"] = behavior(folder, catalog, [s for s, _ in panel], fixed=fixed)
        rows[version] = result
        atomic(root/f"frozen-{version}.json", result)
    atomic(root/"acceptance.json", acceptance(rows, versions, matching=matching))
    status("complete")
