"""Offline H3 vs shared linear control. Never starts training or evaluation.

python -B -m research.REBUILD192.shared_audit --out shared_audit_01 --block 128
Append --dev RUN_A RUN_B ... to pair completed validation directories.
--through U limits a reproducible snapshot to a committed common prefix.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

from . import compatibility as compat
from .learning_curves import require, series, validate, verify_updates
from .paired_runs import ROOT, TAIL, digest, folder, paired, percentile, physical, read, system
import numpy as np
import torch
from simulation.catalog192 import FIRST, key


PLAN = dict(seed=192941, steps=12, pairs=2, updates=1536)
POLICY = dict({"class":"LinearActor"}, params=30, scale=False, extend=True, metered=True)
ORIGINAL = "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54"
LINEAR = ["study192", "controls", "shared"]
LINEAR_SHA = "167f3e4e9a5268927a2272ad1cc2d926bf27bf4b3d97013d4a252468c2671bb6"
LINEAR_TRAIN = "780a1bf66649cbd93d10b246a62bc5a74c1b517c"
LINEAR_MANIFEST = "4902e4fcb61b941ff84315d2c18eec7818fdefda98eb305b7d6677da167a9ebf"
DISPATCH = {
    "b75d56992346a35ebbbaceacc3684c69f8800d8e49c94c96526ce6529adcf505":
        (LINEAR_TRAIN, ()),
    "815b89c358780ccc9578c524b3f8f3f850c524282148d9c1e9da77f08ab28b4e":
        ("48a82ad7eabea3675a81e80e0e79495afd42e18b", ("drift", "fork")),
    "d5e7cb8d0db72a3e0c87bc005b109245c88a81ac51ed685779b728117f702386":
        ("01ba6d709f3ab03aed10ada677c02e74e3c20cea", ("coverage", "drift", "fork")),
}


@lru_cache(None)
def control_blob(revision, name):
    """Read source bytes only. Never import a module from a recorded Git revision."""
    require(re.fullmatch("[0-9a-f]{40}", revision) and name in ("linear192.py", "controls192.py"),
            "bad control source identity")
    return subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob",
                                    f"{revision}:training/{name}"], cwd=compat.ROOT)


def dispatch_proof(train, evaluation):
    """Only the enumerated lazy imports before the unchanged shared branch are admitted."""
    ref, current = train["hashes"], evaluation["hashes"]
    require(train["revision"] == LINEAR_TRAIN and digest(compat.canonical(ref)) == LINEAR_MANIFEST
            and train["argv"][1:5] == LINEAR+["learn"] and evaluation["argv"][1:5] == LINEAR+["validate"],
            "wrong linear training manifest or command")
    sha = current["controls192.py"]
    require(sha in DISPATCH and ref["linear192.py"] == current["linear192.py"] == LINEAR_SHA
            and all(current.get(k) == v for k, v in ref.items() if k != "controls192.py"),
            "different control evaluator source")
    version, extra = DISPATCH[sha]
    old = control_blob(LINEAR_TRAIN, "controls192.py")
    linear = control_blob(LINEAR_TRAIN, "linear192.py")
    require(digest(old) == ref["controls192.py"] and digest(linear) == LINEAR_SHA,
            "unverified control training blobs")
    shared = b"    if argv and argv[0]=='shared':\n"
    require(old.count(shared) == 1, "unexpected shared dispatcher")
    additions = "".join(
        f"    if argv and argv[0]=='{cmd}':\n"
        f"        from training.{cmd}192 import main as run_{cmd}\n"
        f"        return run_{cmd}(argv[1:])\n" for cmd in extra).encode("ascii")
    expected = old.replace(shared, additions+shared)
    require(digest(expected) == sha, "unexpected dispatcher changes")
    # Later documentation commits can keep an identical pair of Git blobs.
    # The witness, actual launch revision and recorded bytes must all agree.
    for rev in (version, evaluation["revision"]):
        require(control_blob(rev, "linear192.py") == linear
                and control_blob(rev, "controls192.py") == expected, "control Git blob mismatch")
    return dict(training=LINEAR_TRAIN, evaluator=evaluation["revision"], source_witness=version,
                training_dispatch_sha256=ref["controls192.py"], evaluator_dispatch_sha256=sha,
                linear_sha256=LINEAR_SHA, inserted_lazy_commands=extra)


def tensor_sha(value):
    """Hash tensor content and structure, independent of torch.save ZIP metadata."""
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            a = x.detach().cpu().numpy()
            require(np.isfinite(a).all(), "nonfinite checkpoint")
            h.update(repr((a.dtype.str, a.shape)).encode())
            h.update(a.tobytes())
        elif isinstance(x, dict):
            h.update(b"{")
            for k in sorted(x, key=repr):
                visit(k)
                visit(x[k])
            h.update(b"}")
        elif isinstance(x, (list, tuple)):
            h.update(b"[")
            for item in x:
                visit(item)
            h.update(b"]")
        else:
            h.update(json.dumps(x, allow_nan=False).encode() + b";")

    visit(value)
    return h.hexdigest()


def read_snapshot(path, linear):
    meta = read(path/"run.json")
    args = meta["argv"][1:]
    prefix = (LINEAR if linear else ["study192"]) + ["learn"]
    require(args[:len(prefix)] == prefix, f"wrong command {path.name}")
    cli = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--lr", type=float, default=.04, choices=[.04])
    for k in (*PLAN, "workers"):
        cli.add_argument("--"+k, type=int, required=True)
    if not linear:
        for k in ("metered", "context", "extend"):
            cli.add_argument("--"+k, action="store_true", required=True)
    opt = cli.parse_args(args[len(prefix):])
    require(opt.run == path.name and opt.workers > 0 and all(getattr(opt,k)==v for k,v in PLAN.items()),
            f"different training budget or seed {path.name}")
    if linear:
        policy = read(path/"policy.json")
        require(compat.canonical({k:policy[k] for k in POLICY}) == compat.canonical(POLICY),
                "wrong linear controller or response flags")
    else:
        policy = {"class":"ContextActor"}
    # An update line is appended only after all four episodes and atomic
    # checkpoint publication. Never promote a pending checkpoint by filename.
    for _ in range(8):
        ufile = path/"updates.jsonl"
        log = ufile.read_bytes()
        raw = (path/"episodes.jsonl").read_bytes()
        summary = read(path/"summary.json") if (path/"summary.json").exists() else None
        if log.endswith(b"\n") and raw.endswith(b"\n") and log == ufile.read_bytes():
            break
        time.sleep(.15)
    else:
        raise ValueError(f"moving or truncated log, retry {path.name}")
    updates = [json.loads(x) for x in log.splitlines()]
    n = len(updates)
    lines = raw.splitlines()
    pending = [json.loads(x) for x in lines[4*n:]]
    require(not pending or (summary is None and n < PLAN["updates"] and len(pending) <= 4
            and all(r["update"] == n+1 for r in pending)), "invalid uncommitted tail")
    batches = validate(lines[:4*n], PLAN, summary)
    verify_updates(log.splitlines(), series(batches, 1))
    episodes = [json.loads(x) for x in lines[:4*n]]
    for u, row in enumerate(updates, 1):
        expected = [(key("fit", PLAN["seed"], ("estate",u,i)), arm)
                    for i in range(2) for arm in range(2)]
        batch = episodes[4*u-4:4*u]
        require([(r["index"],r["arm"]) for r in batch] == expected and
                all(r["split"] == "fit" and r["update"] == u and type(r["hash"]) is int for r in batch),
                f"wrong system key/order {path.name} {u}")
        require(row["update"] == u and len(row["pair"]) == 2 and
                all(0 <= p["max_error"] <= 1.e-7 for p in row["pair"]) and
                math.isclose(row["delta"], .04*row["direction_norm"], rel_tol=1.e-8, abs_tol=1.e-12)
                and row["delta"] >= 0 and (path/f"w{u:05d}.pt").is_file(),
                f"invalid committed update or probability replay {path.name} {u}")
        compat.canonical(row)  # reject JSON NaN/Inf anywhere in the update
    info = dict(name=path.name, revision=meta["revision"], argv=args, policy=policy,
                hashes=meta["hashes"], episodes_sha256=digest(raw), updates_sha256=digest(log),
                committed=n, pending_episodes=pending, summary=summary)
    return dict(path=path, meta=meta, episodes=episodes, updates=updates, info=info)


def sources(full, other):
    require(physical(full) == physical(other) and full["dll"] == "9a84bd4bcb3fb0518a67.dll"
            and not other.get("world_dll"), "different physical build")
    for name in ("forecast192.py", "noise192.py", "decision.cpp"):
        require(full["hashes"][name] == other["hashes"][name], f"different {name}")
    version = tuple(other["hashes"][k] for k in compat.FILES)
    require(version in compat.HASHES.values(), "unverified actor, trainer or validator")
    return version


def checkpoints(runs, through):
    records, previous = [], [None, None]
    for u in range(through+1):
        item = dict(update=u)
        for j, run in enumerate(runs):
            path = run["path"]/f"w{u:05d}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            require(state["seed"] == PLAN["seed"] and state["update"] == u, f"wrong weights {path}")
            actor = torch.cat([v.flatten() for v in state["actor"].values()])
            require(actor.numel() == 30 if j else actor.numel() > 30, f"wrong actor size {path}")
            require(state["forecast"] and state["optimizer"]["param_groups"], "missing forecast state")
            for field in ("forecast", "optimizer"):
                value = tensor_sha(state[field])
                require(item.setdefault(field+"_sha256", value) == value, f"{field} mismatch at {u}")
            if u:
                step = run["updates"][u-1]
                change = float((actor-previous[j]).norm())
                require(math.isclose(step["delta"], change, rel_tol=1e-8, abs_tol=1e-12),
                        f"actual actor change differs {path}")
                for k in ("rates", "demand_loss"):
                    require(item.setdefault(k, step[k]) == step[k], f"forecast record differs at {u}")
            else:
                change = 0.
            previous[j] = actor
            item[run["path"].name] = dict(sha256=digest(path.read_bytes()), actor_delta=change,
                parameters=actor.numel(), actor_sha256=tensor_sha(state["actor"]),
                response_sha256=tensor_sha(state["response"]))
        if u == 0:
            require(len({item[r["path"].name]["response_sha256"] for r in runs}) == 1,
                    "response initializations differ")
        records.append(item)
    return records


def physical_arm(path, row):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files)==compat.KEYS and len(z.files)==len(compat.KEYS), f"tape fields {path}")
        f, h, rates = z["frames"], z["history"], z["rates"]
        exp, res, pairs, offered = z["exposure"], z["resources"], z["pairs"], z["offered"]
        x, ids, count, scores = z["x"], z["paths"], z["count"], z["logp"]
    t, nodes = row["steps"], row["nodes"]
    size = 22*nodes
    require(x.shape == (t,22,nodes) and (x <= 1).all() and (x >= 0).all()
            and x.sum(2).all() and count.shape == (t,) and (count > 0).all()
            and ids.shape == scores.shape == (count.sum(),) and np.isfinite(scores).all()
            and (scores <= 1.e-10).all() and (ids >= 0).all() and (ids <= size).all()
            and (ids[count.cumsum()-1] == size).all(), f"invalid deployment tape {path}")
    packed = ids + np.repeat(np.arange(t)*(size+1), count)
    visits = np.bincount(packed, minlength=t*(size+1)).reshape(t, size+1)
    require(np.array_equal(visits[:, :-1], x.reshape(t,-1)) and (visits[:, -1] == 1).all(),
            f"path/stop does not match deployment {path}")
    require(h.shape == (8*t,32,8) and rates.shape == (t,32,8) and np.isfinite(rates).all()
            and (rates >= 0).all() and offered.shape == (t,3,len(res)) and (offered[:,2] > 0).all()
            and exp.shape == (t,len(res)+1) and pairs.shape == (22,nodes,4), f"bad physical tape {path}")
    visits = np.diff(FIRST) @ h.sum((0,1),dtype=np.int64)
    require(f[-1,23] == 0 and row["drain"] == f[-1,4]
            and f[-1,18] == 7200*t and f[-1,19] >= f[-1,18]
            and visits == row["decisions"] == f[:,6].sum() == pairs[:,:,0].sum()
            and np.array_equal(np.cumsum(f[:,0]-f[:,1])[:-1], f[:-1,4]),
            f"inventory or drain mismatch {path}")
    wait = exp[:,-1].sum()
    totals = [*f[-1,20:23], exp.sum(), res[:,2].sum()+wait, f[:,8:11].sum()+wait]
    require(np.allclose(totals, row["total"], rtol=1e-8, atol=1e-9)
            and np.allclose(exp.sum(1), f[:,3].reshape(t,8).sum(1), rtol=2e-8, atol=1e-7)
            and math.isclose(row["startup"]*row["requests"], wait, rel_tol=1e-8, abs_tol=1e-9),
            f"residence accounting mismatch {path}")
    fingerprint = tuple(digest(a.tobytes()) for a in (h, rates, offered[:,2]))
    return fingerprint, exp.sum(1), f[:,4].reshape(t,8).max(1)


def one_system(rows, files, logged=None):
    record = system(rows, files)
    # Sparse histogram storage remains exact at 512 bins/octave through
    # 32768 bins. Keep the full paired 1536-update audit within host memory.
    identity, values, (bins, masses) = record
    require(masses.max() <= np.iinfo(np.uint32).max, "unexpected system histogram count")
    record = identity, values, (bins.astype(np.uint16), masses.astype(np.uint32))
    details = [physical_arm(p, r) for p, r in zip(files, rows, strict=True)]
    require(len({x[0] for x in details}) == 1, "different external histories, forecasts or supplies")
    if logged is not None:
        a, b = details
        gap = (a[1]-b[1])[::-1].cumsum()[::-1]
        require(np.array_equal(-np.diff(np.r_[gap,0]), logged["source_area_gap"])
                and np.array_equal(np.maximum(a[2], b[2])>10000, logged["severe"]),
                f"paired gradient input mismatch {files[0]}")
    return record, details[0][0]


def matched(full, linear):
    require(full[1] == linear[1], "different histories, forecasts or available resources across actors")
    row = paired(full[0], linear[0])
    row.update(rates_sha256=full[1][1], capacity_sha256=full[1][2],
               arm_delta_s=[x["delay"]-y["delay"] for x,y in zip(
                   row["full"]["episodes"], row["reference"]["episodes"], strict=True)])
    return row


def fit_pairs(runs, through):
    rows = []
    for u in range(1, through+1):
        for i in range(2):
            offset = 4*(u-1) + 2*i
            sides = []
            for r in runs:
                arms = r["episodes"][offset:offset+2]
                files = [r["path"]/f"e{u:05d}_{a['index']}_{a['arm']}.npz" for a in arms]
                sides.append(one_system(arms, files, r["updates"][u-1]["pair"][i]))
            rows.append(matched(*sides))
    return rows


def metrics(rows, draws, seed):
    """Independent resampling unit is a system with all its arms, never a request."""
    n = len(rows)
    if n == 0:
        return dict(systems=0)
    requests = np.array([r["requests"] for r in rows])
    columns, sides = [], {}
    for j, name in enumerate(("full", "reference")):
        records = [r[name] for r in rows]
        hist = np.zeros(32768, dtype=np.int64)
        for r in rows:
            bins, mass = r["hist"][j]
            hist[bins] += mass
        require(hist.sum() == requests.sum(), "pooled histogram mismatch")
        def col(k):
            return np.array([r[k] for r in records])
        columns.append((col("total"), col("severe"), ~col("stable"), col("severe_episodes")))
        sides[name] = dict(weighted_s=col("total").sum()/requests.sum(),
                           median_system_s=np.median(col("delay")), severe_systems=int(col("severe").sum()),
                           severe_episodes=int(col("severe_episodes").sum()),
                           unstable_systems=int((~col("stable")).sum()), max_backlog=int(col("backlog").max()),
                           max_drain_s=col("drain_s").max(), maximum_s=col("maximum").max(),
                           **{k+"_s":percentile(hist,p) for k,p in TAIL.items()})
    (a, sa, ua, ea), (b, sb, ub, eb) = columns
    arms = len(rows[0]["arm_delta_s"])
    rng = np.random.default_rng(seed)
    def effects(sample):
        x, y = a[sample].sum(1), b[sample].sum(1)
        return np.column_stack([1-x/y, (x-y)/requests[sample].sum(1),
                                np.median((1-a/b)[sample], axis=1), (a<b)[sample].mean(1),
                                (sa-sb)[sample].mean(1), (ea-eb)[sample].mean(1)/arms,
                                (ua.astype(int)-ub)[sample].mean(1)])
    # Bound peak memory for multi-thousand-system reports.
    observed = effects(np.arange(n)[None])[0]
    boot = np.vstack([effects(rng.integers(n, size=(min(64, draws-k), n))) for k in range(0,draws,64)])
    fields = ("weighted_gain", "delay_delta_s", "median_paired_gain", "win_fraction",
              "severe_system_risk_delta", "severe_arm_risk_delta", "unstable_system_risk_delta")
    interval = np.quantile(boot, [.025, .975], axis=0)
    estimates = {k:dict(value=observed[i], paired_95=interval[:,i].tolist() if n>1 else None)
                 for i,k in enumerate(fields)}
    return dict(systems=n, arms_per_system=arms, requests_per_method=int(requests.sum()), **sides,
                effects=estimates, opposite_arm_signs=sum(min(r["arm_delta_s"]) < 0 < max(r["arm_delta_s"])
                                                         for r in rows))


def compare(rows, args):
    return dict(all=metrics(rows, args.draws, args.bootstrap_seed),
                jointly_stable=metrics([r for r in rows if r["both_stable"]], args.draws, args.bootstrap_seed),
                both_le20=metrics([r for r in rows if max(r["full"]["backlog"],r["reference"]["backlog"])<=20],
                                  args.draws, args.bootstrap_seed))


def evaluate_ledgers(names, runs, checkpoints, args):
    """Load only completed saved validations. Separate directories are matched by panel and step."""
    groups, origins, excluded = {}, {}, []
    for name in names:
        path = folder(name)
        meta, hashes, summary = [read(path/f"{k}.json") for k in ("run", "sources", "summary")]
        argv = meta["argv"][1:]
        linear = argv[:3] == LINEAR
        prefix = (LINEAR if linear else ["study192"]) + ["validate"]
        require(argv[:len(prefix)] == prefix, f"wrong validate source {name}")
        sources(runs[0]["meta"], meta)
        cli = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
        cli.add_argument("--run", required=True)
        cli.add_argument("--groups", nargs="+", required=True)
        for k in ("first", "systems", "steps"):
            cli.add_argument("--"+k, type=int, required=True)
        cli.add_argument("--rolls", type=int, default=1)
        cli.add_argument("--workers", type=int)
        cli.add_argument("--snapshot", action="store_true")
        opt = cli.parse_args(argv[len(prefix):])
        indices = range(opt.first, opt.first+opt.systems)
        require(opt.run == name and opt.systems > 0 and opt.rolls > 0 and opt.steps > 0
                and {q.stem for q in path.glob("*.json") if q.stem.isdigit()} == {str(i) for i in indices}
                and {g.replace(":","-") for g in opt.groups} == hashes.keys() == summary["results"].keys()
                and len(opt.groups)==len(hashes), f"completed validation expected {name}")
        ledgers = [read(path/f"{i}.json") for i in indices]
        require(all(doc.keys() == hashes.keys() for doc in ledgers), f"incomplete evaluation {name}")
        side = int(linear)
        run = runs[side]
        if linear:
            require(read(path/"policy.json") == run["info"]["policy"], "different control evaluator policy")
            dispatch = dispatch_proof(run["meta"], meta)
        origins[name] = dict(meta=meta, checkpoints=hashes, wall_s=summary["wall"])
        if linear:
            origins[name]["dispatch_proof"] = dispatch
        for label, sha in hashes.items():
            source, raw_u, mode = label.rsplit("-", 2)
            u = int(raw_u)
            require(source == run["path"].name and mode == "base" and 0 <= u <= len(run["updates"]),
                    f"unsupported or pending validation {name} {label}")
            require(sha == digest((run["path"]/f"w{u:05d}.pt").read_bytes()),
                    f"checkpoint mismatch {name} {label}")
            if u >= len(checkpoints):
                excluded.append([name, label, "beyond common prefix"])
                continue
            require(checkpoints[u][source]["sha256"] == sha, f"checkpoint changed {name} {label}")
            group = (u, opt.first, opt.systems, opt.steps, opt.rolls)
            data = groups.setdefault(group, {})
            require(side not in data, f"duplicate validation {group} {source}")
            batch = []
            for i, doc in zip(indices, ledgers):
                rows = doc[label]
                require(len(rows)==opt.rolls and all(r["index"] == i and r["split"]=="dev"
                        and r["update"] is None and r["steps"]==opt.steps
                        and r["seed"] == key("dev", i, "eval") for r in rows),
                        f"invalid development identity {name} {label} {i}")
                files = [path/f"{i}_{label}_{a}.npz" for a in range(opt.rolls)]
                batch.append(one_system(rows, files))
            count = sum(z[0][0][5] for z in batch)*opt.rolls
            result = summary["results"][label]
            require(result["requests"] == count and result["cases"] == opt.systems * opt.rolls
                    and result["severe"] == sum(z[0][1]["severe_episodes"] for z in batch)
                    and math.isclose(result["delay"], math.fsum(z[0][1]["total"] for z in batch)/count),
                    f"invalid evaluation summary {name} {label}")
            data[side] = (name, label, batch)
    comparisons, rows = {}, {}
    for group, data in sorted(groups.items()):
        if len(data) != 2:
            excluded.append([*next(iter(data.values()))[:2], "unmatched counterpart"])
            continue
        g = "_".join(map(str, group))
        pairs = [matched(a, b) for a, b in zip(data[0][2], data[1][2], strict=True)]
        comparisons[g] = dict(checkpoint=group[0], first=group[1], systems=group[2],
                              steps=group[3], rolls=group[4], full_run=data[0][0],
                              linear_run=data[1][0], **compare(pairs,args))
        rows[g] = pairs
    return dict(origins=origins, unmatched=excluded, comparisons=comparisons), rows


def flat_block(block):
    m = block["all"]
    row = {k:block[k] for k in ("first", "last", "partial_block")}
    row.update(systems=m["systems"], requests=m["requests_per_method"])
    for side in ("full", "reference"):
        for key, value in m[side].items():
            row[side+"_"+key] = value
    for name, est in m["effects"].items():
        row[name] = est["value"]
        row[name+"_lo"], row[name+"_hi"] = est["paired_95"] or (None, None)
    row["jointly_stable_systems"] = block["jointly_stable"]["systems"]
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True)
    cli.add_argument("--full", default="h3_duration")
    cli.add_argument("--reference", default="h3_linear")
    cli.add_argument("--through", type=int)
    cli.add_argument("--dev", action="extend", nargs="+", default=[])
    cli.add_argument("--block", type=int, default=128)
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--bootstrap-seed", type=int, default=192941)
    args = cli.parse_args()
    out = folder(args.out)
    require(not out.exists() and args.full != args.reference and args.block > 0 and args.draws >= 1000
            and len(set(args.dev)) == len(args.dev), "use new output, distinct inputs and valid sampling budget")
    torch.set_num_threads(1)
    start = time.perf_counter()
    runs = [read_snapshot(folder(args.full), False), read_snapshot(folder(args.reference), True)]
    a, b = [r["meta"] for r in runs]
    variant = sources(a,b)
    require(a["revision"] == compat.TRAIN and digest(compat.canonical(a["hashes"]))==compat.TRAIN_MANIFEST
            and digest((ROOT/"native"/a["dll"]).read_bytes()) == ORIGINAL,
            "expected original H3 training and native binary")
    require(b["hashes"].get("linear192.py") == LINEAR_SHA, "unverified linear implementation fingerprint")
    proof = compat.proof(a) if variant == compat.HASHES[compat.SCALE] else None
    common = min(len(x["updates"]) for x in runs)
    n = common if args.through is None else args.through
    require(1 <= n <= common, f"common committed prefix ends at {common}")
    states = checkpoints(runs, n)
    pairs = fit_pairs(runs, n)
    for run in runs:
        updates = run["updates"][:n]
        run["info"].update(common_max_replay_error=max(p["max_error"] for r in updates for p in r["pair"]),
                           skipped_actor_steps=[r["update"] for r in updates if not r["delta"]],
                           unpaired_committed=len(run["updates"])-n,
                           underflow=sum(r["exp_underflow"] for r in run["episodes"][:4*n]),
                           max_logit_spread=max(r["max_logit_spread"] for r in run["episodes"][:4*n]))
    blocks = []
    for i in range(0,n,args.block):
        end = min(n, i+args.block)
        blocks.append(dict(first=i+1, last=end, partial_block=(end-i<args.block),
                           **compare(pairs[2*i:2*end], args)))
    validation, dev = evaluate_ledgers(args.dev, runs, states, args)
    complete = n == PLAN["updates"] and all(run["info"]["summary"] for run in runs)
    report = dict(status="complete_training" if complete else "partial_common_prefix",
                  options=vars(args), common_updates=n, full=runs[0]["info"], reference=runs[1]["info"],
                  script_sha256=digest(Path(__file__).read_bytes()), physical=physical(a),
                  original_dll_sha256=ORIGINAL, disabled_scale_proof=proof, checks=n+1,
                  forecast_initial_sha256=states[0]["forecast_sha256"],
                  forecast_last_sha256=states[-1]["forecast_sha256"], validation=validation,
                  all_updates=compare(pairs,args), blocks=blocks, audit_wall_s=time.perf_counter()-start,
                  notes=[
        "Full = H3. Reference = linear. Gain is 1 - full/reference. Deltas are full minus reference.",
        "Training batch u uses checkpoint u-1. Different fit systems over time cannot prove plateau or generalization.",
        "Two arms per fit system share all external requests. Counts include both executions.",
        "Percentile intervals resample paired systems with all arms. Single-seed training intervals are descriptive.",
        "Per-system arm deltas are reported separately. They are not independent request-level confidence intervals.",
        "Stable requires every arm peak frame-end <=10000 and drain <=900s. Both-le20 conditions on backlog only.",
        "Replay errors come from the frozen training replay ledger. Saved paths, matrices and costs are independently checked.",
        "All common forecast and optimizer tensor hashes are checked. Physical response fits are policy dependent.",
        "A complete training prefix is not a performance verdict. Unmatched evaluations are never pooled."])
    out.mkdir()
    with (out/"checkpoints.jsonl").open("x", encoding="utf8") as stream:
        for row in states:
            print(json.dumps(row, allow_nan=False), file=stream)
    with (out/"systems.jsonl").open("x", encoding="utf8") as stream:
        for name, batch in {"fit":pairs, **dev}.items():
            for row in batch:
                public = {k:v for k,v in row.items() if k!="hist"}
                print(json.dumps(dict(panel=name, **public), allow_nan=False), file=stream)
    with (out/"blocks.csv").open("x", encoding="utf8", newline="") as stream:
        table = [flat_block(x) for x in blocks]
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(out, report["status"], n, "updates", n+1, "matching forecast states", flush=True)


if __name__ == "__main__":
    main()
