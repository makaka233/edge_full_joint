"""Reproducible analytical parameter design on reference counts only. Zero physical GS."""
import argparse
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy

from ..configuration import digest
from ..paths import PROJECT, RESULTS, CONFIG
from . import city_e as parent
from .city_f_figures import plot_design
from .city_f_frontier import frontier
from .city_f_math import design_fraction, scaled, direct_costs, finite_schedule
from .city_f_packing import diagnose
from .city_f_paths import compare
from .city_f_plan import Planner, counts
from .city_f_resources import inventory, audit
from .city_f_shared import bounds
from .city_value import encode
from .environment_b import dump, table
from .environment_b_pair import require
from .environment_b_design import resources

ROUND = "NATIVE7200_CITY_F_20261212"
SPEC = CONFIG/"city_f.json"
E_ROOT = RESULTS/parent.ROUND/"study2"


def identities(out, spec):
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    e_hashes = parent.checked(E_ROOT/"receipt.json", spec["parent_receipt_sha256"])["hashes"]
    es, d_hashes = parent.reference()
    files = {SPEC, PROJECT/"scripts/native_7200s.py", PROJECT/"research"/ROUND/"PROTOCOL.md",
             *Path(__file__).parent.glob("city_f*.py"), parent.SPEC, Path(parent.__file__),
             *[PROJECT/n for n in parent.read(parent.REFERENCE/"identity.json")["sources"]]}
    dump(out/"identity.json", dict(commit=sha, python=sys.version, scipy=scipy.__version__,
         numpy=np.__version__, reference=spec["reference_commit"], parent=spec["parent_receipt_sha256"],
         files={p.relative_to(PROJECT).as_posix(): digest(p) for p in sorted(files)}))
    return sha, es, d_hashes, e_hashes


def source(h, es, d_hashes, e_hashes, cases):
    city = parent.make_profile(h)
    rel = f"{h}/scenario.json"
    require(parent.checked(parent.REFERENCE/rel, d_hashes[rel]) == city, "Changed D profile")
    parent.change_interfaces(city["hardware"], es)
    city["interface_protocol"] = es
    require(parent.checked(E_ROOT/rel, e_hashes[rel]) == city, "Changed E profile")
    controls = {}
    for case in cases:
        k = case["reference_key"]
        plans, seals = parent.controls(h, k, city["hardware"], d_hashes)
        records = parent.checked(parent.REFERENCE/str(h)/str(k)/"input.json", seals["input.json"])
        controls[k] = plans["keep"][0], records["records"][:12]
    return city, controls


def choose(out, hw, old, spec):
    layers = int(old.sum(1).min())
    require(all((old[c] == old[c[0]]).all() for c in hw["services"])
            and np.all(old.sum(1) == layers), "Not a uniform full reference")
    rows = frontier(hw)
    dump(out/"frontier.json", rows)
    require(spec["design_rule"] == "midpoint_of_full_reference_layer_interval"
            and all(r["exact"] for r in rows), "Missing proof")
    alpha = design_fraction(rows, layers)
    require(alpha == Fraction(2, 3) and Fraction(spec["sensitivity_only"]) == Fraction(3, 5),
            "Revisit study protocol and figures")
    draft = deepcopy(hw)
    pairs = [spec["draft_by_role"][r] for r in hw["roles"]]
    draft["ram_GiB"], draft["ssd_GiB"] = map(list, zip(*pairs))
    main = scaled(hw, alpha)
    profiles = {"E": hw, "draft": draft, "sensitivity": scaled(hw, Fraction(3, 5)), "F": main}
    proof, hosts = {}, []
    for name, profile in profiles.items():
        proof[name] = diagnose(profile)
        sites = inventory(profile)
        hosts.extend(dict(profile=name, **s) for s in sites)
        proof[name]["ram_GiB"] = sum(s["ram_GiB"] for s in sites)
        proof[name]["ssd_GiB"] = sum(s["ssd_GiB"] for s in sites)
    dump(out/"packing.json", proof)
    table(out/"capacities.csv", hosts)
    sizes, cap = resources(main)
    overflow = (old.T @ sizes > cap).any(axis=1)
    decision = dict(reference_layers=layers, alpha=str(alpha), ram_GiB=main["ram_GiB"],
                    ssd_GiB=main["ssd_GiB"], old_exceeds_hosts=np.flatnonzero(overflow).tolist(),
                    applied_to_production=False)
    dump(out/"selection.json", decision)
    return alpha


def run(out):
    spec = parent.read(SPEC)
    sha, es, d_hashes, e_hashes = identities(out, spec)
    require(spec["hardware_keys"] == list(parent.HARDWARE)
            and [(d["reference_day"], d["reference_key"]) for d in spec["cases"]] == list(parent.CASES)
            and spec["planning"]["block_length"] == 4, "Registered controls")
    all_paths, prices, timing, losses, ledger = [], [], [], [], []
    first, demand, references = None, {}, {}
    for h in spec["hardware_keys"]:
        city, ctrl = source(h, es, d_hashes, e_hashes, spec["cases"])
        baseline = city["hardware"]
        x = next(iter(ctrl.values()))[0]
        fields = ("services", "roles", "ram_GiB", "ssd_GiB", "stage_ram_GiB", "stage_ssd_GiB")
        if first is None:
            first = [baseline[f] for f in fields]
            alpha = choose(out, baseline, x, spec)
        require([baseline[f] for f in fields] == first, "Capacity or partition drift")
        root = out/str(h)
        root.mkdir()
        hw = scaled(baseline, alpha)
        city["hardware"] = hw
        dump(root/"scenario.json", city)
        paths = compare(hw)
        all_paths.extend(dict(hardware=h, **r) for r in paths)
        for c in spec["cases"]:
            day, k = c["reference_day"], c["reference_key"]
            mark = dict(hardware=h, reference_key=k, day=day)
            old, raw = ctrl[k]
            require(np.array_equal(x, old) and int(x.sum()) == 140, "E reference changed")
            amount, hashes = counts(city, day, k)
            require(hashes == [r["sha256"] for r in raw]
                    and amount.sum((1, 2)).tolist() == [r["count"] for r in raw], "Historical requests")
            require(demand.setdefault(k, hashes) == hashes, "Demand changed with hardware")
            references[k] = int(amount.sum())
            planner = Planner(hw, spec["planning"])
            plans, history = planner.plans(amount, h, k)
            records = audit(hw, plans)
            branches, times = direct_costs(hw, amount, plans, records)
            prices.extend({**mark, **r} for r in branches)
            ledger.extend({**mark, **r} for r in records)
            shared = bounds(hw, paths, amount)
            losses.extend({**mark, **r} for r in shared)
            for kind in ("full", "stage"):
                best = max((r for r in shared if r["kind"] == kind), key=lambda r:r["lower_ms"])
                summary = finite_schedule(hw, plans, times, kind, amount)
                # Check the static bound in request weights, not equal GS weights.
                a = "A" if kind == "full" else "B"
                mean = np.average(times[encode(plans[a][0])], weights=amount.sum((1,2)))
                require(mean+1e-9 >= best["shared_floor_ms"], "Invalid lower bound")
                timing.append({**mark, "requests": int(amount.sum()), "ideal_ms":best["ideal_ms"],
                               "bottleneck":best["host"], "lower_ms":best["lower_ms"],
                               "shared_floor_ms":best["shared_floor_ms"], "feasible_idle_ms":mean, **summary})
            dump(root/f"reference_{k}.json", dict(**mark, total=int(amount.sum()), hashes=hashes,
                 offline_counts=amount.tolist(), search=history,
                 plans={a:[encode(m) for m in seq] for a,seq in plans.items()}))
            print("ANALYTICAL", h, k, int(amount.sum()), flush=True)
    for file, rows in (("paths", all_paths), ("shared", losses), ("schedules", timing),
                       ("costs", prices), ("plans", ledger)):
        table(out/(file+".csv"), rows)
    figures = plot_design(out, parent.read(out/"frontier.json"), all_paths)
    require(len(all_paths) == 640 and len(losses) == 256 and len(ledger) == 192 and
            len(prices) == 16 and len(timing) == 8, "Incomplete analytical controls")
    dump(out/"receipt.json", dict(commit=sha, physical_gs=0, updates=0, test_days=0, alpha=str(alpha),
         distinct_reference_requests=sum(references.values()),
         figures=figures, hashes={p.relative_to(out).as_posix():digest(p)
             for p in sorted(out.rglob("*")) if p.is_file()}))
    print("DESIGN ONLY", sha, alpha, "ZERO GS")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--design", action="store_true")
    mode.add_argument("--holdout", action="store_true")
    mode.add_argument("--review", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.design:
        from .city_f_check import dispatch
        return dispatch(out, args.review)
    require(out.parent == (RESULTS/ROUND).resolve(), "New folder under "+ROUND+" required")
    out.mkdir(parents=True, exist_ok=False)
    run(out)


if __name__ == "__main__":
    main()
