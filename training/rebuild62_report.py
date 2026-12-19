"""Small, read-only summaries of remote graph trials. Never open a training checkpoint."""
import json
from time import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def progress(run, active):
    data = read(run/"status.json") if (run/"status.json").exists() else {"stage": "not_started"}
    if "active" in data:
        data["active_lanes"] = data.pop("active")
    data["active"] = active
    if not (run/"manifest.json").exists():
        return data
    manifest = read(run/"manifest.json")
    data["seconds_left"] = max(0, int(manifest["deadline"]-time()))
    data["pilot_verified"] = (run/"pilot.json").exists()
    data["updates"] = 0
    updates = sorted((run/"train").glob("update-*.json"))
    if updates:
        row = read(updates[-1])
        data["updates"] = row["version"]
        data["last_update"] = {k: row[k] for k in
                               ("batch_s", "failures", "mean_reward", "mean_replicas")}
        data["last_update"]["max_replay_error"] = max(s["replay_error"] for s in row["samples"])
        if "policy" in row:
            data["last_update"]["policy"] = row["policy"]
            data["last_update"]["head_norms"] = row["actor"].get("head_norms")
        for net in ("actor", "critic"):
            data["last_update"][net] = {k: row[net].get(k) for k in
                                       ("norm", "graph_norm", "displacement", "skipped")}
    data["frozen"] = [v for v in manifest["config"]["versions"]
                      if (run/f"eval-{v}"/"frozen.json").exists()]
    return data


def compact_slots(folder, batch, updates):
    # Preserve placement frequencies by four-period block, never the ordered action path.
    counts = np.zeros((22, 32), dtype=int)
    block = None
    for path in sorted(folder.glob("slot-*.json")):
        _, index, lane = path.stem.split("-")
        index, lane = int(index), int(lane)
        group = (index-1)//batch + 1
        if block != group:
            if block is not None:
                yield dict(block=block, placement_counts=counts.tolist())
            counts.fill(0)
            block = group
        row = read(path)
        actions = row["actions"]
        if actions[-1] != counts.size or row["lane"] != lane:
            raise ValueError(f"inconsistent action summary in {path}")
        counts.reshape(-1)[actions[:-1]] += 1
        record = {k: row[k] for k in (
            "seed", "lane", "period", "version", "cost", "report", "risk", "failed", "missing",
            "counts", "breakdown", "tail_calls", "simulation_s", "coverage", "replicas", "forced",
            "encode_s", "mask_s", "construct_s", "prior_prediction", "policy") if k in row}
        record.update(slot=index, block=group, stop_at_coverage=row["stop_probs"][row["coverage"]],
                      stop_at_end=row["stop_probs"][-1])
        if folder.name == "train":
            record["update_recorded"] = group in updates
        yield record
    if block is not None:
        yield dict(block=block, placement_counts=counts.tolist())


def lines(archive, name, records):
    with archive.open(name, "w") as stream:
        for record in records:
            stream.write((json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n").encode())


def bundle(run):
    """Called under the run lock after simulation has stopped, including on timeout."""
    if not (run/"manifest.json").exists():
        raise ValueError("no run manifest")
    manifest = read(run/"manifest.json")
    cfg = manifest["config"]
    trial = "REBUILD68" if cfg.get("horizon") == 1 else "REBUILD62"
    target = run.parent/f"{trial}-analysis.zip"
    tmp = target.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("manifest.json", "status.json", "assessment.json"):
            if (run/name).exists():
                archive.write(run/name, name)
        paths = sorted((run/"train").glob("update-*.json"))
        updates = {int(path.stem.split("-")[1]) for path in paths}
        lines(archive, "updates.jsonl", (read(path) for path in paths))
        for name in ["train", *(f"eval-{v}" for v in cfg["versions"])]:
            folder = run/name
            if folder.is_dir():
                lines(archive, f"{name}/slots.jsonl", compact_slots(folder, cfg["batch"], updates))
            if (folder/"frozen.json").exists():
                results = read(folder/"frozen.json")["results"]
                archive.writestr(f"{name}/results.json", json.dumps(results, allow_nan=False))
        summary = dict(assessment_available=(run/"assessment.json").exists(),
                       pilot_verified=(run/"pilot.json").exists(), updates=len(updates),
                       frozen=[v for v in cfg["versions"] if (run/f"eval-{v}"/"frozen.json").exists()])
        archive.writestr("summary.json", json.dumps(summary))
    tmp.replace(target)
    return target
