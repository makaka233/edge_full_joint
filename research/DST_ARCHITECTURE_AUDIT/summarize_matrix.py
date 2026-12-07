"""Summarize native-versus-direct representation and verify relaxed decoder certificates."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from research.DST_ARCHITECTURE_AUDIT.decoder_certificate import support_lower_bound


def unpack(text):
    return np.unpackbits(np.frombuffer(bytes.fromhex(text), np.uint8)).reshape(28, 32).astype(bool)


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(timing, root, feature_roots, output, seeds, cases):
    output.mkdir(parents=True, exist_ok=True)
    model_rows = []
    events = []
    certs = []
    opening_inputs = {"geometry_per_case": {}, "models": []}
    for case in cases:
        geometry_files = sorted(
            {
                f
                for d in [root, *feature_roots]
                for f in d.glob(f"*_{case}/opening_decoder_geometry.json")
            }
        )
        if not geometry_files:
            raise ValueError(f"Missing frozen opening decoder geometry for {case}")
        features = read(geometry_files[0])
        opening_inputs["geometry_per_case"][case] = features
        if any(read(f) != features for f in geometry_files):
            raise ValueError("Opening geometry differs within demand case")
        timeline_files = sorted(
            {f for d in [root, *feature_roots] for f in d.glob(f"*_{case}/causal_localities.npz")}
        )
        localities = None
        for f in timeline_files:
            with np.load(f) as z:
                nxt = z["locality"]
            if not np.array_equal(nxt[0], features["locality"]) or nxt.shape != (168, 28, 32):
                raise ValueError("Unexpected causal time or matrix shape")
            if localities is not None and not np.array_equal(nxt, localities):
                raise ValueError(
                    "Causal locality differs between seeds or treatments on the same demand"
                )
            localities = nxt
        for seed in seeds:
            folder = root / f"{seed}_{case}"
            summary = read(folder / "complete.json")
            reg = read(folder / "registration.json")
            mode = reg.get("timing", "replay")
            if (
                mode != timing
                or summary["model_seed"] != seed
                or summary["case"] != case
                or summary["physical_periods"] != 168
                or len(summary["arrival_hashes"]) != 168
            ):
                raise ValueError(f"Incomplete or mismatched run {folder}")
            audit = [json.loads(l) for l in (folder / "optimization.jsonl").open()]
            periods = [json.loads(l) for l in (folder / "periods.jsonl").open()]
            by_period = {r["period"]: r for r in periods}
            slots = [a["period"] for a in audit]
            expected = (
                list(range(1, 169))
                if timing == "live"
                else [r["period"] for r in periods if r["action"] != "KEEP"]
            )
            if slots != expected or len(by_period) != 168:
                raise ValueError("Missing optimization or timing decision")
            native, direct = summary["native"], summary["direct"]
            row = {
                "case": case,
                "seed": seed,
                "gs": summary["training_gs"],
                "requests": native["requests"],
                "solved": len(audit),
                "installed": summary["installed_events"],
            }
            for key, scale in [
                ("task_penalized", 1000),
                ("p99", 1000),
                ("reward", 1),
                ("holding", 1),
                ("initial", 1),
                ("switch", 1),
                ("total", 1),
                ("redeploy", 1),
                ("severe", 1),
                ("censored", 1),
                ("dropped", 1),
                ("terminal", 1),
            ]:
                row.update(
                    {
                        f"native_{key}": native[key] * scale,
                        f"direct_{key}": direct[key] * scale,
                        f"delta_{key}": (direct[key] - native[key]) * scale,
                    }
                )
            model_rows.append(row)
            for a in audit:
                p = a["period"]
                original = unpack(a["original"])
                chosen = unpack(a["deployed"])
                event = {
                    "case": case,
                    "seed": seed,
                    "period": p,
                    "action": by_period[p]["action"],
                    "moves": len(a["moves"]),
                    "net_relocated": int((chosen & ~original).sum()),
                    "score_gain_ms": 1000 * (a["proxy_initial_seconds"] - a["proxy_final_seconds"]),
                    "evaluated": a["legal_swaps_evaluated"],
                    "feasible_at_end": a["terminal_legal_swaps"],
                }
                if not a["no_improving_legal_swap"] or not np.array_equal(
                    chosen.sum(1), original.sum(1)
                ):
                    raise ValueError("Invalid matrix termination or stage counts")
                events.append(event)
                if p == 1 or localities is not None:
                    active_features = features if p == 1 else dict(features, locality=localities[p - 1])
                    src = support_lower_bound(original, active_features)
                    result = support_lower_bound(chosen, active_features)
                    if src["excludes_native_decoder"]:
                        raise AssertionError("Known native positive control failed")
                    if p == 1:
                        opening_inputs["models"].append(
                            {
                                "case": case,
                                "seed": seed,
                                "original": a["original"],
                                "target": a["deployed"],
                                "native_certificate": src,
                                "direct_certificate": result,
                            }
                        )
                    certs.append(
                        {
                            "case": case,
                            "seed": seed,
                            "period": p,
                            "action": event["action"],
                            "native_mandatory_lower_bound": src["minimum_mandatory"],
                            "direct_mandatory_lower_bound": result["minimum_mandatory"],
                            "native_transport_limit": result["basic_transport_limit"],
                            "excluded": result["excludes_native_decoder"],
                        }
                    )
    write_csv(output / "matrix_pairs.csv", model_rows)
    write_csv(output / "matrix_events.csv", events)
    write_csv(output / "decoder_certificates.csv", certs)
    write_csv(output / "opening_certificates.csv", [r for r in certs if r["period"] == 1])
    (output / "opening_certificate_inputs.json").write_text(
        json.dumps(opening_inputs, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    report = {}
    for case in cases:
        rows = [r for r in model_rows if r["case"] == case]
        sel = [a for a in events if a["case"] == case]
        cs = [c for c in certs if c["case"] == case]
        keys = [k for k in rows[0] if k.startswith(("delta_", "native_", "direct_"))]
        report[case] = {k: mean(r[k] for r in rows) for k in keys}
        report[case].update(
            seed_count=len(rows),
            mean_improved=sum(r["delta_task_penalized"] < 0 for r in rows),
            p99_improved=sum(r["delta_p99"] < 0 for r in rows),
            reward_improved=sum(r["delta_reward"] > 0 for r in rows),
            solves=len(sel),
            median_moves=median(r["moves"] for r in sel),
            median_net_relocated=median(r["net_relocated"] for r in sel),
            median_proxy_gain_ms=median(r["score_gain_ms"] for r in sel),
            certificates=len(cs),
            excluded=sum(c["excluded"] for c in cs),
            excluded_at_install=sum(c["excluded"] and c["action"] != "KEEP" for c in cs),
            installed_certificates=sum(c["action"] != "KEEP" for c in cs),
        )
    (output / "matrix_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--timing", required=True, choices=("live", "replay"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--features-from", type=Path, nargs="*", default=[])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seeds", nargs="+", type=int, default=list(range(20261113, 20261118)))
    cli.add_argument("--cases", nargs="+", default=["A", "B"])
    args = cli.parse_args()
    run(args.timing, args.root, args.features_from, args.output, args.seeds, args.cases)
