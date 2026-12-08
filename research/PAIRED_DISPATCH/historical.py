"""Verify the previous failed factual-policy controls on the two reused diagnostic cases."""
import argparse
import csv
import json
from pathlib import Path

from research.FACTUAL_DST import evaluate as previous
from .evaluate import CHECKPOINTS, SEEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-root", required=True, type=Path)
    p.add_argument("--frozen", required=True, type=Path, help="Current native controls")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prior, frozen, out = a.prior_root.resolve(), a.frozen.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive = prior / "frozen"
    published = json.loads((archive / "verification.json").read_bytes())
    policies = [previous.Job(prior, archive, "candidate", seed, gs, case) for seed in SEEDS
                for gs in CHECKPOINTS for case in ("923", "924")]
    native = [previous.Job(prior, frozen, "native", j.seed, j.gs, j.case) for j in policies]
    checked = previous.verify(policies + native)
    rows = []
    for j in policies:
        cell = checked["cells"][j.folder.name]
        if cell != published["cells"][j.folder.name]:
            raise ValueError(f"Old factual control differs from its published evidence: {j.folder}")
        d = json.loads((j.folder / "summary.json").read_bytes())
        rows.append(dict(algorithm="previous_factual_DDQN", **{k:d[k] for k in (
            "seed", "gs", "case", "periods", "requests", "reward", "mean_ms", "p99_ms", "fee", "severe",
            "censored", "dropped", "terminal", "redeploy", "weights", "trace", "external", "windows_sha256")},
            summary_sha256=cell["summary"]))
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checked["historical_policies"] = len(rows)
    checked["source_manifest_sha256"] = previous.checksum(archive / "verification.json")
    checked["table_sha256"] = previous.checksum(out / "results.csv")
    (out / "verification.json").write_text(json.dumps(checked, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
