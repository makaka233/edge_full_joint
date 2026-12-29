"""Offline H5 exposure vs H3 duration. No rollout, model fitting or inference.

python -B -m research.REBUILD192.field_audit --through 2 --out field_audit_0002
Append --dev h3_dev_0_48 h5_dev_0_48 ... for matched registered panels.
Use a new output name on each call. Full = H5, reference = H3.
"""
import argparse
import io
import json
import math
from pathlib import Path
import subprocess
import time

from . import compatibility as compat, shared_audit as shared
from .duration import PANELS
from .learning_curves import require, series, validate, verify_updates
from .paired_runs import ROOT, digest, folder, physical, read
from simulation.catalog192 import key
import numpy as np
import torch


H5, H3 = "h5_exposure", "h3_duration"
EXPOSURE = "ca428a7d8e5e816f6b2458ffa4709859ef6b484a"
MANIFEST = "4372f4a401a9885ec446eeecc95aacd56072d79bf186a36d3873a9aa7ec2b6b6"
INIT = "b7bfd6c6b2beea19f4206d28a944693937876d51effd275b4b917016c1e8b745"
PLAN = dict(seed=192941, steps=12, pairs=2, updates=1536)
UPDATE_TIMES = {"seconds", "rollouts", "cumulative"}


def source_proof(field, duration):
    for name, meta, rev, manifest, cmd, flags in (
            (H3, duration, compat.TRAIN, compat.TRAIN_MANIFEST, "learn", ["--metered", "--context", "--extend"]),
            (H5, field, EXPOSURE, MANIFEST, "field", ["--context", "--extend", "--metered", "--work"])):
        require(meta["argv"][1:] == ["study192", cmd, "--run", name, "--seed", "192941",
                "--steps", "12", "--pairs", "2", "--updates", "1536", "--workers", "4", *flags]
                and meta["revision"] == rev and digest(compat.canonical(meta["hashes"])) == manifest
                and not meta.get("world_dll"), f"wrong training command, code or version {name}")
    require(shared.sources(duration, field) == compat.HASHES[compat.SCALE]
            and digest((ROOT/"native"/field["dll"]).read_bytes()) == shared.ORIGINAL,
            "wrong training library or sampler")
    evidence = {}
    for name in ("field192.py", "run192.py", "forecast192.py", "noise192.py", *compat.FILES):
        blob = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob",
                                        f"{EXPOSURE}:training/{name}"], cwd=compat.ROOT)
        evidence[name] = digest(blob)
        require(evidence[name] == field["hashes"][name], f"wrong field source {name}")
    return dict(h5_git_sha256=evidence, physical=physical(duration), dll_sha256=shared.ORIGINAL,
                scale_disabled_witness=compat.proof(duration))


def prefix(path, n):
    """Read exactly n committed updates, independent of an appending writer."""
    def lines(name, count):
        with (path/name).open("rb") as f:
            rows = [f.readline() for _ in range(count)]
        require(all(r.endswith(b"\n") for r in rows), f"uncommitted prefix {path} {name}")
        return rows

    log = lines("updates.jsonl", n)
    raw = lines("episodes.jsonl", 4*n)
    summary = read(path/"summary.json") if n == PLAN["updates"] and (path/"summary.json").is_file() else None
    batches = validate(raw, PLAN, summary)
    verify_updates(log, series(batches, 1))
    updates, episodes = [json.loads(r) for r in log], [json.loads(r) for r in raw]
    for u, row in enumerate(updates, 1):
        compat.canonical(row)
        order = [(key("fit", PLAN["seed"], ("estate", u, i)), arm) for i in range(2) for arm in range(2)]
        batch = episodes[4*u-4:4*u]
        require([(e["index"], e["arm"]) for e in batch] == order and
                all(e["update"] == u and e["split"] == "fit" and type(e["hash"]) is int for e in batch),
                f"wrong training stream or arm order {path} {u}")
        require(row["update"] == u and len(row["pair"]) == 2 and row["delta"] >= 0
                and math.isclose(row["delta"], .04*row["direction_norm"], rel_tol=1e-8, abs_tol=1e-12)
                and all(0 <= p["max_error"] <= 1e-7 for p in row["pair"]), f"bad actor update {path} {u}")
    info = dict(name=path.name, summary=summary, update_prefix_sha256=digest(b"".join(log)),
                episode_prefix_sha256=digest(b"".join(raw)), max_replay_error=max(
                    p["max_error"] for r in updates for p in r["pair"]),
                zero_updates=[r["update"] for r in updates if not r["delta"]],
                exp_underflow=sum(e["exp_underflow"] for e in episodes),
                max_logit_spread=max(e["max_logit_spread"] for e in episodes))
    return dict(path=path, episodes=episodes, updates=updates, info=info)


def first_batch(runs):
    def untimed(run):
        row = run["updates"][0]
        require(UPDATE_TIMES <= row.keys(), "missing update timers")
        return compat.canonical({k:v for k,v in row.items() if k not in UPDATE_TIMES})
    a, b = runs
    require(untimed(a) == untimed(b), "different first update metrics or gradient evidence")
    cases = []
    for x, y in zip(a["episodes"][:4], b["episodes"][:4], strict=True):
        require(compat.row_bytes(x) == compat.row_bytes(y), "different first batch non-timing ledger")
        file = f"e00001_{x['index']}_{x['arm']}.npz"
        cases.append(dict(file=file, row_sha256=digest(compat.row_bytes(x)),
                          arrays_sha256=compat.identical_arrays(a["path"]/file, b["path"]/file)))
    return dict(episodes=cases, all_keys=sorted(compat.KEYS), update_sha256=digest(untimed(a)),
                excluded_timers=sorted(UPDATE_TIMES | compat.TIMING))


def exposure(raw):
    # Independent expression for x = odds of k/512, with the last x fixed at 512.
    k = np.arange(1, 513, dtype=float)
    x = k/np.maximum(512-k, 1)
    table = np.zeros_like(raw)
    table[:, 1:] = x*np.log1p(np.expm1(np.maximum(raw[:, 1:], 0.))/x)
    return table


def state_fields(state, name):
    require(set(state) == {"actor","forecast","optimizer","response","seed","update","torch_rng"}
            and state["forecast"] and state["optimizer"]["param_groups"], "bad state layout")
    response = state["response"]
    require(set(response) == {"gram","rhs","coef","table"} and response["table"].shape == (2,513)
            and response["coef"].shape == (2,32), "bad response shape")
    actual = response["table"].numpy()
    basis = np.maximum(0., np.arange(513)[:,None]/512.-np.arange(32)/32.)
    raw = (basis @ response["coef"].numpy().T).T
    expected = exposure(raw) if name == H5 else raw
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13, err_msg=f"bad response table {name}")
    fields = {k:shared.tensor_sha(v) for k,v in state.items() if k != "response"}
    fields.update({"response."+k:shared.tensor_sha(v) for k,v in response.items()})
    return fields, float(np.max(np.abs(expected-actual)))


def checkpoints(runs, n):
    records, previous = [], {}
    for u in range(n+1):
        row, tables = dict(update=u), {}
        for run in runs:
            name = run["path"].name
            path = run["path"]/f"w{u:05d}.pt"
            raw = path.read_bytes()
            state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            require(state["seed"] == PLAN["seed"] and state["update"] == u, f"bad checkpoint {path}")
            fields, err = state_fields(state, name)
            tables[name] = state["response"]["table"].numpy()
            actor = torch.cat([v.flatten() for v in state["actor"].values()])
            change = 0.
            if u:
                change = float((actor-previous[name]).norm())
                logged = run["updates"][u-1]
                require(math.isclose(change, logged["delta"], rel_tol=1e-8, abs_tol=1e-12),
                        f"actor movement mismatch {path}")
                for k in ("rates","demand_loss"):
                    require(row.setdefault(k, logged[k]) == logged[k], f"forecast metric differs {u}")
            previous[name] = actor
            row[name] = dict(sha256=digest(raw), fields=fields, table_error=err,
                             actor_delta=change, parameters=actor.numel())
        a, b = row[H5]["fields"], row[H3]["fields"]
        diff = sorted(k for k in a if a[k] != b[k])
        require(not set(diff).intersection(("forecast","optimizer","torch_rng","seed","update")),
                f"unmatched forecast, optimizer or random state at {u}")
        if u == 0:
            require(not diff and row[H5]["sha256"] == row[H3]["sha256"] == INIT, "wrong initialization")
        if u == 1:
            require(diff == ["response.table"] and np.array_equal(exposure(tables[H3]), tables[H5]),
                    "first change is not solely the registered table transformation")
        row.update(different_fields=diff, actor_distance=float((previous[H5]-previous[H3]).norm()))
        records.append(row)
    return records


def development(args, meta, states):
    """Never infer run identity from its filename or pair across different panels."""
    groups, origins, excluded, seen, exogenous = {}, {}, [], set(), {}
    for name in args.dev:
        path = folder(name)
        info, hashes, summary = [read(path/f"{k}.json") for k in ("run","sources","summary")]
        version = compat.version(meta[H3], info)
        shared.sources(meta[H3], info)
        cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        cli.add_argument("--run", required=True)
        cli.add_argument("--groups", nargs="+", required=True)
        for k in ("first","steps","systems"):
            cli.add_argument("--"+k, type=int, required=True)
        cli.add_argument("--rolls", type=int, default=1)
        cli.add_argument("--workers", type=int, default=4)
        cli.add_argument("--snapshot", action="store_true")
        opt = cli.parse_args(info["argv"][3:])
        require(opt.run == name and opt.first in PANELS and opt.workers > 0 and opt.rolls == 1,
                f"unexpected evaluation command {name}")
        count, steps, grid = PANELS[opt.first]
        indices = range(opt.first, opt.first+count)
        require((count, steps) == (opt.systems, opt.steps)
                and {q.stem for q in path.glob("*.json") if q.stem.isdecimal()} == {str(i) for i in indices}
                and len(opt.groups) == len(hashes)
                and {x.replace(":","-") for x in opt.groups} == hashes.keys() == summary["results"].keys(),
                f"incomplete evaluation {name}")
        docs = [read(path/f"{i}.json") for i in indices]
        require(all(d.keys() == hashes.keys() for d in docs), f"missing results {name}")
        origins[name] = dict(meta=info, checkpoints=hashes, evaluator_file_version=version,
                             summary_sha256=digest((path/"summary.json").read_bytes()))
        for label, sha in hashes.items():
            src, raw_u, mode = label.rsplit("-",2)
            u = int(raw_u)
            identity = src, opt.first, u
            require(src in meta and u in grid and mode == "base" and label == f"{src}-{u}-base"
                    and identity not in seen, f"unregistered or duplicate panel {identity}")
            seen.add(identity)
            if src == H5:
                require(version == compat.SCALE and info["hashes"]["run192.py"] == meta[H5]["hashes"]["run192.py"]
                        and info["hashes"].get("field192.py") == meta[H5]["hashes"]["field192.py"],
                        f"wrong H5 evaluation source {name}")
            require(sha == digest((folder(src)/f"w{u:05d}.pt").read_bytes()), f"wrong source SHA {label}")
            if u >= len(states):
                excluded.append([name, label, "beyond requested common prefix"])
                continue
            require(states[u][src]["sha256"] == sha, f"checkpoint changed {label}")
            items = []
            for i, doc in zip(indices, docs, strict=True):
                rows = doc[label]
                require(len(rows) == 1 and rows[0]["seed"] == key("dev", i, "eval")
                        and rows[0]["index"] == i and rows[0]["split"] == "dev" and rows[0]["update"] is None
                        and rows[0]["steps"] == steps, f"wrong validation identity {name} {i}")
                tape = path/f"{i}_{label}_0.npz"
                item = shared.one_system(rows, [tape])
                # Forecasts may evolve across checkpoints. History and supply must not.
                signature = (item[0][0], item[1][2])
                require(exogenous.setdefault(i, signature) == signature, f"changed dev data {name} {i}")
                items.append((item, rows[0], tape))
            actual = [x[1] for x in items]
            s = summary["results"][label]
            requests = sum(r["requests"] for r in actual)
            require(s["cases"] == count and s["requests"] == requests
                    and s["severe"] == sum(r["backlog"]>10000 for r in actual)
                    and s["peak"] == max(r["backlog"] for r in actual)
                    and math.isclose(s["median"], np.median([r["delay"] for r in actual]))
                    and math.isclose(s["copies"], np.mean([r["copies"] for r in actual]))
                    and math.isclose(s["delay"], math.fsum(r["total"] for r in actual)/requests),
                    f"bad panel summary {label}")
            groups.setdefault((opt.first,u), {})[src] = (name, label, items)
    comparisons, rows = {}, {}
    for (first,u), pair in sorted(groups.items()):
        if len(pair) != 2:
            excluded.append([*next(iter(pair.values()))[:2], "unmatched counterpart"])
            continue
        a, b = pair[H5], pair[H3]
        tag = f"{u}_{first}"
        batch, identical = [], []
        for x, y in zip(a[2], b[2], strict=True):
            batch.append(shared.matched(x[0], y[0]))
            if u == 0:
                require(compat.row_bytes(x[1]) == compat.row_bytes(y[1]), "different initial dev ledger")
                identical.append(compat.identical_arrays(x[2], y[2]))
        rows[tag] = batch
        comparisons[tag] = dict(first=first, checkpoint=u, steps=PANELS[first][1],
                                full_run=a[0], reference_run=b[0], initial_arrays_sha256=identical,
                                **shared.compare(batch,args))
    missing = [[first,u] for first,(_,_,grid) in PANELS.items() for u in grid
               if f"{u}_{first}" not in comparisons]
    return dict(origins=origins, comparisons=comparisons, unmatched=excluded,
                missing_registered_first_update=missing), rows


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--through", required=True, type=int)
    cli.add_argument("--out", required=True)
    cli.add_argument("--block", type=int, default=64)
    cli.add_argument("--dev", nargs="+", action="extend", default=[])
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--bootstrap-seed", type=int, default=192941)
    args = cli.parse_args()
    out, n = folder(args.out), args.through
    require(not out.exists() and 1 <= n <= PLAN["updates"] and args.block > 0 and args.draws >= 1000
            and len(args.dev) == len(set(args.dev)), "use a new output and valid prefix, panels and draws")
    torch.set_num_threads(1)
    start = time.perf_counter()
    meta = {k:read(folder(k)/"run.json") for k in (H5,H3)}
    proof = source_proof(meta[H5],meta[H3])
    runs = [prefix(folder(k),n) for k in (H5,H3)]
    initial = first_batch(runs)
    states = checkpoints(runs,n)
    pairs = shared.fit_pairs(runs,n)
    panels, rows = development(args,meta,states)
    blocks = []
    for i in range(0,n,args.block):
        end = min(n,i+args.block)
        blocks.append(dict(first=i+1,last=end,partial_block=end-i<args.block,
                           **shared.compare(pairs[2*i:2*end],args)))
    complete = n == PLAN["updates"] and all(r["info"]["summary"] for r in runs)
    scripts = {p.name:digest(p.read_bytes()) for p in
               [Path(__file__).with_name(f+".py") for f in
                ("field_audit","compatibility","shared_audit","paired_runs","learning_curves","duration")]}
    report = dict(status="complete_training" if complete else "partial_common_prefix",
                  options=vars(args), source_proof=proof, script_sha256=scripts, training=meta,
                  common_updates=n, checks=len(states), first_batch=initial,
                  first_update_changes=states[1]["different_fields"], initialization_sha256=INIT,
                  full=runs[0]["info"], reference=runs[1]["info"], all_updates=shared.compare(pairs,args),
                  blocks=blocks, validation=panels, audit_wall_s=time.perf_counter()-start,
                  notes=[
                      "Full = H5 exposure. Reference = H3 duration. Positive weighted gain favors H5.",
                      "Single seed development audit only. Panel keys are update_first. Missing comparisons are explicit.",
                      "Intervals resample whole paired systems. Fit request counts include both arms per system.",
                      "All matching initial ledgers exclude timers only. Forecast, optimizer, RNG and input checks span the prefix.",
                      "Raw episode costs, conservation and paths are audited. Replay errors are from training logs.",
                      "Neither this audit nor a complete training prefix establishes convergence or acceptance."])
    payload = json.dumps(report, indent=2, allow_nan=False)
    out.mkdir()
    with (out/"checkpoints.jsonl").open("x", encoding="utf8") as f:
        for row in states:
            print(json.dumps(row, allow_nan=False),file=f)
    with (out/"systems.jsonl").open("x", encoding="utf8") as f:
        for name, data in {"fit":pairs, **rows}.items():
            for row in data:
                item = {k:v for k,v in row.items() if k != "hist"}
                print(json.dumps(dict(panel=name,**item), allow_nan=False),file=f)
    (out/"report.json").write_text(payload,encoding="utf8")
    print(out, n, "updates", len(states), "matching forecast states", len(rows), "paired panels")


if __name__ == "__main__":
    main()
