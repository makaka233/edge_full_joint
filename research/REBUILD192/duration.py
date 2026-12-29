"""H3 or H5 frozen-checkpoint audit from *completed* validate directories only.

python -B -m research.REBUILD192.duration --dev RUN_A RUN_B --dev RUN_C --out NEW_NAME
Add --source h5_exposure for the registered H5 run. Never pool sources.

All names are direct children of runs/results/REBUILD192. The source training
run may be ongoing. No simulator, model or optimizer is instantiated here.
"""
import argparse
import csv
from functools import lru_cache
import io
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import time

from . import compatibility
from .learning_curves import series, validate, verify_updates
from .paired_runs import (TAIL, digest, folder, percentile, physical, read,
                          require, snapshot, system)
import numpy as np


SOURCE = "h3_duration"
FIELD = "h5_exposure"
FIELD_TRAIN = "ca428a7d8e5e816f6b2458ffa4709859ef6b484a"
FIELD_MANIFEST = "4372f4a401a9885ec446eeecc95aacd56072d79bf186a36d3873a9aa7ec2b6b6"
FIELD_ENTRY = "cf177b73761dc3c26b848ccafd83a348cf24eeee33e6a5624c839c792175b77b"
FIELD_INIT = "b7bfd6c6b2beea19f4206d28a944693937876d51effd275b4b917016c1e8b745"
NATIVE_SHA = "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54"
SHORT = (0, 8, 24, 48, 96, 160, 256, 384, 512, 640, 768, 896, 960, 992,
         1000, 1024, 1152, 1280, 1408, 1536)
LONG = (48, 512, 1000, 1536)
# first -> (number of systems, number of deployment intervals, registered updates)
PANELS = {0: (12, 12, SHORT), 24: (12, 12, SHORT), 36: (8, 336, LONG)}
WINDOW, LIMIT, BAND = 384, 1000, .02
BOOTSTRAP_SEED = 192941


@lru_cache(maxsize=64)
def field_blobs(rev, names):
    """Read the actual launch Git blobs as data. Never check out or import them."""
    require(re.fullmatch("[0-9a-f]{40}", rev), "expected full launch SHA")
    paths = ["training/deployment.py"]
    for name in names:
        require(re.fullmatch(r"[A-Za-z0-9_]+\.(py|hpp|cpp)", name), "bad source file name")
        prefix = ("simulation/" if name in ("catalog192.py", "world192.py") else
                  "training/" if name.endswith(".py") else "simulation/edge192/")
        paths.append(prefix+name)
    queries = "".join(f"{rev}:{path}\n" for path in paths).encode()
    data = io.BytesIO(subprocess.check_output(["git","--no-replace-objects","cat-file","--batch"],
                                              cwd=compatibility.ROOT, input=queries))
    def blob(path):
        header = data.readline().split()
        require(len(header) == 3 and header[1] == b"blob", f"missing Git blob {rev} {path}")
        value = data.read(int(header[2]))
        require(data.read(1) == b"\n", f"truncated Git blob {path}")
        return value
    entry = blob(paths[0])
    hashes = {name:digest(blob(path)) for name,path in zip(names,paths[1:],strict=True)}
    return entry, hashes


def field_source(train, info):
    """Every original file remains locked. Only unrelated lazy subcommands can be added."""
    require(train["revision"] == FIELD_TRAIN
            and digest(compatibility.canonical(train["hashes"])) == FIELD_MANIFEST
            and train["argv"][1:] == ["study192","field","--run",FIELD,"--seed","192941","--steps","12",
                  "--pairs","2","--updates","1536","--workers","4","--context","--extend","--metered","--work"],
            "wrong H5 version, command or training manifest")
    require(train["dll"] == info["dll"] == "9a84bd4bcb3fb0518a67.dll"
            and not train.get("world_dll") and not info.get("world_dll")
            and digest((folder("native")/info["dll"]).read_bytes()) == NATIVE_SHA, "wrong H5 library")
    old, base = field_blobs(FIELD_TRAIN, tuple(sorted(train["hashes"])))
    entry, current = field_blobs(info["revision"], tuple(sorted(info["hashes"])))
    require(digest(old) == FIELD_ENTRY and base == train["hashes"] and current == info["hashes"]
            and all(current.get(k) == v for k,v in base.items()), "changed H5 source or Git mismatch")
    # Exact lazy branch form, inserted before 'field' only. No top-level imports,
    # changes to run192.validate, or alternative handlers for existing commands.
    anchor = b'        if entry[1:2] == ["field"]:\r\n'
    before, sep, after = old.partition(anchor)
    require(sep and entry.startswith(before) and entry.endswith(sep+after), "changed H5 launcher")
    new = entry[len(before): -len(sep+after)]
    commands = []
    while new:
        match = re.match(rb'        if entry\[1:2\] == \["([a-z][a-z_0-9]*)"\]:\r\n', new)
        require(match, "unknown launcher change")
        cmd = match[1].decode("ascii")
        branch = (f'        if entry[1:2] == ["{cmd}"]:\r\n'
                  f'            from training.{cmd}192 import main as {cmd}192\r\n'
                  f'            return {cmd}192(entry[2:])\r\n').encode()
        require(cmd not in ("field","validate","controls","learn") and cmd not in commands
                and new.startswith(branch) and cmd+"192.py" not in base, "non-isolated H5 launcher change")
        commands.append(cmd)
        new = new[len(branch):]
    extras = {cmd+"192.py" for cmd in commands}
    if "bracket" in commands:
        # Frozen numerical helper imported solely by the bracket/ensemble
        # branch. Its caller is never selected during H5 validation.
        helper = "mixture192.py"
        require(current.get(helper) == "33bac3ab124c4357067396a3d8c702fee52d268e6593db75c62d71044a6edb21",
                "different CPU readout helper")
        extras.add(helper)
    require(set(current)-set(base) == extras, "unexpected extra H5 sources")
    return dict(locked_training_revision=FIELD_TRAIN, training_manifest_sha256=FIELD_MANIFEST,
                launch_revision=info["revision"], actual_manifest_sha256=digest(compatibility.canonical(current)),
                deployment_git_sha256=digest(entry), added_lazy_commands=commands, native_sha256=NATIVE_SHA)


def field_snapshot(path):
    """Read the field command's original ledger, retaining its real argv and pending tail."""
    from simulation.catalog192 import key
    meta = read(path/"run.json")
    proof = field_source(meta,meta)
    require(digest((path/"w00000.pt").read_bytes()) == FIELD_INIT, "unexpected H5 initialization")
    budget = dict(seed=192941, steps=12, pairs=2, updates=1536)
    for _ in range(8):
        summary = read(path/"summary.json") if (path/"summary.json").exists() else None
        log = (path/"updates.jsonl").read_bytes()
        raw = (path/"episodes.jsonl").read_bytes()
        if log.endswith(b"\n") and raw.endswith(b"\n") and log == (path/"updates.jsonl").read_bytes():
            break
        time.sleep(.1)
    else:
        raise ValueError("moving or truncated H5 ledger")
    records = [json.loads(r) for r in log.splitlines()]
    n = len(records)
    lines = raw.splitlines()
    pending = [json.loads(r) for r in lines[4*n:]]
    require(not pending or (summary is None and n < budget["updates"] and len(pending) <= 4
            and all(r["update"] == n+1 for r in pending)), "invalid uncommitted H5 tail")
    batches = validate(lines[:4*n],budget,summary)
    verify_updates(log.splitlines(),series(batches,1))
    for u,r in enumerate(records,1):
        compatibility.canonical(r)
        identities = [(key("fit",budget["seed"],("estate",u,i)),arm) for i in range(2) for arm in (0,1)]
        require([(e["index"],e["arm"]) for e in map(json.loads,lines[4*u-4:4*u])] == identities,
                f"wrong H5 training system or arm order {u}")
        require((path/f"w{u:05d}.pt").is_file() and len(r["pair"]) == 2 and r["delta"] >= 0
                and math.isclose(r["delta"], .04*r["direction_norm"], rel_tol=1e-8, abs_tol=1e-12)
                and all(0 <= p["max_error"] <= 1e-7 for p in r["pair"]), f"bad H5 update {u}")
    require(all(r["split"] == "fit" and type(r["hash"]) is int for b in batches for r in b),
            "invalid H5 training identity")
    audit = dict(name=FIELD, revision=meta["revision"], argv=meta["argv"], plan=budget,
                 completed_updates=n, summary=summary, episode_sha256=digest(raw), update_sha256=digest(log),
                 pending_episodes=pending, actor_lr=.04, source_proof=proof, initialization_sha256=FIELD_INIT,
                 replay_max_error=max(p["max_error"] for r in records for p in r["pair"]),
                 exp_underflow=sum(r["exp_underflow"] for b in batches for r in b),
                 actor_changed_updates=sum(r["delta"] > 0 for r in records))
    return meta, batches, records, audit


def training(source=SOURCE):
    require(source in (SOURCE, FIELD), "unregistered training source")
    path = folder(source)
    meta, batches, records, audit = field_snapshot(path) if source == FIELD else snapshot(path)
    require(audit["plan"] == dict(seed=192941, steps=12, pairs=2, updates=1536)
            and audit["actor_lr"] == .04 and audit["replay_max_error"] <= 1e-7
            and {"--metered", "--context", "--extend"} <= set(meta["argv"])
            and not any(a.startswith("--scale") for a in meta["argv"]),
            f"different training protocol {source}")
    actual = [0]
    audit["zero_delta"] = []
    for u, r in enumerate(records, 1):
        actual.append(actual[-1] + int(r["delta"] > 0))
        if not r["delta"]:
            audit["zero_delta"].append(u)
    audit["max_logit_spread"] = max(r["max_logit_spread"] for b in batches for r in b)
    return meta, audit, actual


def fingerprint(meta):
    # validate192.py may differ by its support for atomically published snapshots.
    keys = ("agent192.py", "forecast192.py", "noise192.py", "decision.cpp", "learn192.py")
    return physical(meta) | {k: meta["hashes"][k] for k in keys}


def collect(names, meta, actual, source=SOURCE):
    require(source in (SOURCE, FIELD), "unregistered source")
    if source == FIELD:
        from simulation.catalog192 import key
    panels = {first: {} for first in PANELS}
    references, provenance = {}, {}
    witness = None
    for name in names:
        path = folder(name)
        require((path / "summary.json").is_file(), f"unfinished validation directory: {name}")
        info, sources, summary = [read(path / f"{k}.json") for k in ("run", "sources", "summary")]
        argv = info["argv"]
        require(argv[1:3] == ["study192", "validate"] and not any(a.startswith("--scale") for a in argv),
                f"unexpected evaluation for {source}: {name}")
        evaluator = meta["revision"]
        if source == FIELD:
            evaluator = info["revision"]
            witness = field_source(meta,info)
            cli = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
            cli.add_argument("--run",required=True)
            cli.add_argument("--groups",required=True,nargs="+")
            for k in ("first","systems","steps"):
                cli.add_argument("--"+k,required=True,type=int)
            cli.add_argument("--workers",type=int,default=4)
            cli.add_argument("--rolls",type=int,default=1)
            cli.add_argument("--snapshot",action="store_true")
            opt = cli.parse_args(argv[3:])
            flags = [a for a in argv[3:] if a.startswith("--")]
            require(len(set(flags)) == len(flags) and all("=" not in a for a in flags)
                    and opt.workers > 0 and opt.rolls == 1
                    and (opt.snapshot or (folder(source)/"summary.json").is_file()),
                    "unexpected H5 validation flags")
        elif info["hashes"] != meta["hashes"] or fingerprint(info) != fingerprint(meta):
            evaluator = compatibility.version(meta, info)
            if evaluator == compatibility.SCALE and witness is None:
                witness = compatibility.proof(meta)
        def option(k):
            return argv[argv.index("--" + k) + 1]
        first = int(option("first"))
        require(first in PANELS and option("run") == name, f"unregistered panel: {name}")
        n, steps, grid = PANELS[first]
        require(int(option("systems")) == n and int(option("steps")) == steps
                and ("--rolls" not in argv or int(option("rolls")) == 1),
                f"unexpected evaluation protocol: {name}")
        labels = list(itertools.takewhile(lambda x: not x.startswith("--"),
                                         argv[argv.index("--groups")+1:]))
        require(labels and len(labels) == len(sources) and
                {k.replace(":", "-") for k in labels} == sources.keys() == summary["results"].keys(),
                f"incomplete groups: {name}")
        indices = range(first, first+n)
        require({p.stem for p in path.glob("*.json") if p.stem.isdecimal()}
                == {str(i) for i in indices}, f"incomplete systems: {name}")
        ledgers = [read(path / f"{i}.json") for i in indices]
        require(all(x.keys() == sources.keys() for x in ledgers), f"missing ledger: {name}")
        for label, sha in sources.items():
            src, value, mode = label.rsplit("-", 2)
            u = int(value)
            require(src == source and mode == "base" and u in grid and u < len(actual),
                    f"unexpected or uncommitted checkpoint: {label}")
            require(u not in panels[first], f"repeated dev panel and checkpoint: {first}, {u}")
            require(digest((folder(src) / f"w{u:05d}.pt").read_bytes()) == sha,
                    f"checkpoint SHA mismatch: {label}")
            rows = []
            histogram = np.zeros(32768, dtype=np.int64)
            for i, ledger in zip(indices, ledgers):
                rr = ledger[label]
                require(len(rr) == 1 and rr[0]["index"] == i and rr[0]["split"] == "dev"
                        and rr[0]["steps"] == steps and rr[0]["update"] is None,
                        f"invalid evaluation row: {name}, {i}")
                if source == FIELD:
                    require(rr[0]["seed"] == key("dev",i,"eval"), f"wrong H5 evaluation seed {name} {i}")
                signature, fields, (bins, mass) = system(rr, [path / f"{i}_{label}_0.npz"])
                require(references.setdefault(first, {}).setdefault(i, signature) == signature,
                        f"unmatched external request stream, seed or system: {name}, {i}")
                histogram[bins] += mass
                rows.append(dict(index=i, requests=rr[0]["requests"], **fields))
            stats = point(rows)
            check = summary["results"][label]
            require(check["cases"] == n and check["requests"] == stats["requests"]
                    and check["severe"] == stats["severe"] and check["peak"] == stats["backlog"]
                    and math.isclose(check["delay"], stats["weighted_s"])
                    and math.isclose(check["median"], stats["median_s"]),
                    f"summary mismatch: {name}, {label}")
            stats.update({k+"_s": percentile(histogram, p) for k, p in TAIL.items()})
            panels[first][u] = dict(rows=rows, stats=stats, run=name, sha=sha)
        provenance[name] = dict(revision=info["revision"], argv=argv, sources=sources,
                                hashes=info["hashes"], evaluator_file_version=evaluator,
                                compatibility=witness if source == FIELD or evaluator == compatibility.SCALE else None,
                                wall_s=summary["wall"], summary_sha256=digest((path/"summary.json").read_bytes()))
    return panels, references, provenance


def point(rows):
    requests = sum(r["requests"] for r in rows)
    return dict(requests=requests, weighted_s=math.fsum(r["total"] for r in rows)/requests,
                median_s=float(np.median([r["delay"] for r in rows])),
                backlog=max(r["backlog"] for r in rows), severe=sum(r["severe"] for r in rows),
                drain_s=max(r["drain_s"] for r in rows), maximum_s=max(r["maximum"] for r in rows),
                stable=all(r["stable"] for r in rows))


def relative(pairs, draws):
    """Resample whole matched systems, keeping all their requests together."""
    n = len(pairs)
    if not n:
        return dict(systems=0)
    resample = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(draws, n))
    sample = np.vstack([np.arange(n), resample])
    a, b = (np.array([p[k]["delay"] for p in pairs]) for k in (0, 1))
    # The per-system request counts are identical on both sides of each pair.
    masses = np.array([[r["total"] for r in p] for p in pairs])
    totals = masses[sample].sum(axis=1)
    def ci(v):
        interval = np.quantile(v[1:], [.025, .975]).tolist() if n > 1 else None
        return dict(change=float(v[0]), paired_95=interval)
    return dict(systems=n, requests=sum(x["requests"] for x, _ in pairs), improved=int((b < a).sum()),
                weighted=ci(totals[:, 1]/totals[:, 0] - 1),
                median=ci(np.median(b[sample], axis=1)/np.median(a[sample], axis=1) - 1),
                median_pair=ci(np.median((b/a)[sample], axis=1) - 1))


def contrast(before, after, draws):
    pairs = list(zip(before, after, strict=True))
    require(all(a["index"] == b["index"] and a["requests"] == b["requests"] for a, b in pairs),
            "unpaired systems")
    stable = [(a, b) for a, b in pairs if a["stable"] and b["stable"]]
    strict = [(a, b) for a, b in pairs if max(a["backlog"], b["backlog"]) <= 20]
    all_rows = relative(pairs, draws)
    ci = [all_rows[k]["paired_95"] for k in ("weighted", "median")]
    return dict(all=all_rows,
                both_stable=all_rows if pairs == stable else relative(stable, draws),
                both_at_most_20=all_rows if pairs == strict else relative(strict, draws),
                equivalent=all(lo >= -BAND and hi <= BAND for lo, hi in ci),
                clearly_better=all(hi < -BAND for lo, hi in ci),
                regression=any(lo > BAND for lo, hi in ci),
                near=all(abs(all_rows[k]["change"]) <= BAND for k in ("weighted", "median")))


def timing(points, comparisons, actual):
    """An unknown interval is neither an observed plateau nor evidence of learning."""
    missing = [u for u in SHORT if u not in points]
    local, terminal, unresolved = [], [], []
    boundary_uncertain = False
    for j, u in enumerate(SHORT):
        if u not in points or not points[u]["stable"]:
            continue
        later = SHORT[j+1:]
        end = next((v for v in later if v < len(actual) and actual[v]-actual[u] >= WINDOW), None)
        if end is None:
            continue
        window = [v for v in later if v <= end]
        def matches(v):
            return v in points and points[v]["stable"] and comparisons[u, v]["equivalent"]
        if all(map(matches, window)):
            item = dict(start=u, previous=SHORT[j-1] if j else None, through=end,
                        actual_start=actual[u], actual_previous=actual[SHORT[j-1]] if j else None)
            local.append(item)
            if all(map(matches, later)):
                terminal.append(item | {"through": SHORT[-1]})
        if actual[u] <= LIMIT and not any(v in points and points[v]["stable"]
                                         and comparisons[u, v]["clearly_better"] for v in window):
            if actual[u] == LIMIT:
                # An inconclusive window at 1000 could have begun before 1000,
                # even when the first confirmed equivalent point is at 1024.
                boundary_uncertain = True
            else:
                unresolved.append(u)

    first = terminal[0] if terminal else None
    prior = [u for u in sorted(points) if actual[u] < LIMIT and points[u]["stable"]]
    near, unclear = [], []
    if SHORT[-1] in points:
        for u in prior:
            if u == SHORT[-1]:
                continue
            comparison = comparisons[u, SHORT[-1]]
            if comparison["near"]:
                near.append(u)
            if not comparison["clearly_better"]:
                unclear.append(u)
    failures = [u for u in sorted(points) if not points[u]["stable"]]
    if missing:
        status = "incomplete"
    elif actual[-1] != SHORT[-1]:
        status = "skipped_actor_updates"
    elif not points[SHORT[-1]]["stable"]:
        status = "unstable_final"
    elif any(x["actual_start"] < LIMIT for x in local):
        status = "early_equivalence"
    elif near:
        status = "early_near_final"
    elif not first:
        status = "no_confirmed_terminal_equivalence"
    elif first["actual_previous"] is None or first["actual_previous"] < LIMIT:
        status = "onset_interval_crosses_limit"
    elif unresolved or unclear or not prior or boundary_uncertain:
        status = "insufficient_evidence_of_prior_improvement"
    else:
        status = "supported_on_grid"
    return dict(status=status, missing=missing, first_terminal=first, local_windows=local,
                unstable=failures, early_near_final=near, early_windows_not_excluded=unresolved,
                boundary_window_inconclusive=boundary_uncertain,
                early_vs_final_not_clearly_better=unclear,
                regressions=[[a, b] for (a, b), r in comparisons.items() if r["regression"]])


def analyze(first, panel, actual, draws):
    order = sorted(panel)
    pairs = {(u, v): contrast(panel[u]["rows"], panel[v]["rows"], draws)
             for u, v in itertools.combinations(order, 2)}
    stats = {u:panel[u]["stats"] for u in order}
    report = dict(first=first, steps=PANELS[first][1],
                  missing=[u for u in PANELS[first][2] if u not in panel],
                  points=[dict(checkpoint=u, actual_updates=actual[u], run=panel[u]["run"],
                               sha256=panel[u]["sha"], **stats[u]) for u in order],
                  contrasts=[dict(before=a, after=b, **v) for (a, b), v in pairs.items()])
    if first != 36:
        report["timing"] = timing(stats, pairs, actual)
    return report


def decision(reports, audit):
    if audit["summary"] is None or any(p["missing"] for p in reports.values()):
        return "incomplete"
    if not reports[36]["points"][-1]["stable"]:
        return "unstable_long_final"
    if all(reports[k]["timing"]["status"] == "supported_on_grid" for k in (0, 24)):
        return "supported_on_registered_grid_only"
    return "timing_not_established"


def plot(path, reports, source=SOURCE):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True)
    fig.subplots_adjust(top=.86, bottom=.12, left=.08, right=.98, wspace=.26, hspace=.35)
    title = "H5" if source == FIELD else "H3"
    fig.text(.08, .95, f"REBUILD192    /    {title} frozen checkpoints", fontsize=17, weight="bold")
    labels = ("All requests (s)", "Median system (s)", "P99.9 (s)")
    for col, (first, (n, steps, grid)) in enumerate(PANELS.items()):
        panel = reports[first]
        data = {p["checkpoint"]:p for p in panel["points"]}
        x = [data.get(u, {}).get("actual_updates", np.nan) for u in grid]
        for row, keys in enumerate((("weighted_s", "median_s", "p999_s"), ("backlog",), ("drain_s",))):
            ax = axes[row, col]
            for k, c, label in zip(keys, ("#12597b", "#be4d16", "#278269"), labels):
                y = [data.get(u, {}).get(k, np.nan) for u in grid]
                ax.plot(x, y, marker="o", ms=4, color=c, label=label)
            if not row:
                ax.set_title(f"dev {first}–{first+n-1}    /    {steps} steps", loc="left")
                if data:
                    ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=1)
                ax.axhline(10000 if row == 1 else 900, c="#be4d16", lw=1, ls="--")
            ax.axvline(LIMIT, c="#748697", lw=.9, ls=":")
            ax.set_xlim(-30, 1570)
            ax.grid(axis="y", alpha=.2)
            if not col:
                ax.set_ylabel(("Delay (s, log)", "Peak frame-end backlog", "Max drain (s)")[row])
            if row == 2:
                ax.set_xlabel("Nonzero actor updates")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.07, .935), ncol=3, frameon=False)
    fig.text(.08, .03, "No smoothing. Missing checkpoints break lines. Dotted line at 1000 updates. "
             "Dashed lines at 10,000 requests and 900 s. Backlog and drain use symmetric log scales.")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", choices=(SOURCE,FIELD), default=SOURCE)
    cli.add_argument("--dev", nargs="+", action="extend", required=True)
    cli.add_argument("--draws", type=int, default=4000)
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    out = folder(args.out)
    require(not out.exists() and args.draws >= 1000, "use a new directory and at least 1000 draws")
    meta, audit, actual = training() if args.source == SOURCE else training(args.source)
    panels, references, sources = collect(args.dev, meta, actual, args.source)
    reports = {k:analyze(k, p, actual, args.draws) for k, p in panels.items()}
    status = decision(reports, audit)
    report = dict(status=status, training=audit, validation=sources, panels=reports,
                  script_sha256=digest(Path(__file__).read_bytes()), draws=args.draws,
                  bootstrap_seed=BOOTSTRAP_SEED, notes=[
        "Development analysis only. No formal acceptance or claim about unsampled updates.",
        "Change = later/earlier - 1. Negative means lower delay. No failure excluded from all.",
        "Pointwise 95% paired system bootstrap. Weighted totals and ratio of system medians "
        "drive equivalence. Median paired change is descriptive. No simultaneous coverage claimed.",
        "Stable requires peak frame-end backlog <=10000 and drain <=900 s on every system.",
        "Both-at-most-20 conditions only on frame-end counts. Subsets are post-outcome diagnostics.",
        "Local windows run through the first registered point at least 384 nonzero updates later.",
        "Terminal windows also require equivalence to the start at every remaining registered point.",
        "Timing support conservatively requires a previous checkpoint >=1000 and clear improvement "
        "beyond 2% on both metrics from each stable pre-1000 point within its window and at the end. "
        "A stable window starting at 1000 must also show clear further improvement.",
        "Uncertain equivalence is not evidence of improvement. Long runs check risks, not onset.",
        "One seed and one draw per system cannot establish rare-event reliability or generalization."])
    out.mkdir()
    with (out / "systems.jsonl").open("x", encoding="utf8") as f:
        for first, p in panels.items():
            for u, item in sorted(p.items()):
                for r in item["rows"]:
                    signature = references[first][r["index"]]
                    print(json.dumps(dict(first=first, checkpoint=u, seed=signature[2], hash=signature[3],
                                          history_sha256=signature[-1], **r), allow_nan=False), file=f)
    points = [dict(first=k, steps=v["steps"], **r) for k,v in reports.items() for r in v["points"]]
    with (out / "checkpoints.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    plot(out / "checkpoints.png", reports, args.source)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(out, status)


if __name__ == "__main__":
    main()
