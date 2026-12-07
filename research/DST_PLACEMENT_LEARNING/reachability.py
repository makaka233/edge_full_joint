"""Certify opening layouts actually emitted by a location head under the matching legacy decoder key."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from edge_joint import matched_service as native
from research.DST_ARCHITECTURE_AUDIT.decoder_certificate import geometry, support_lower_bound
from research.DST_ARCHITECTURE_AUDIT.score_projection import unpack_matrix
from scripts import exp115_parallel
from scripts.prepare_joint_inputs import prepare


def check(evaluations, output, seeds, cases):
    prepare()
    output.parent.mkdir(parents=True, exist_ok=True)
    native.ROOT = output.parent / "certificate_private"
    native.install("multi")
    exp115_parallel.plan_guard = lambda _: nullcontext()
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    rows = []
    for case_name in cases:
        for seed in seeds:
            directory = evaluations / str(seed) / case_name
            reg = json.loads((directory / "registration.json").read_bytes())
            if reg["case_name"] != case_name or reg["model_seed"] != seed:
                raise ValueError(f"Different seed or demand in {directory}")
            case = reg["case"]
            env = native.world(case, candidate)
            env.w.t = 0
            features = geometry(env, case["decoder"])
            with (directory / "projections.jsonl").open(encoding="utf-8") as stream:
                record = json.loads(next(stream))
            if record["period"] != 1:
                raise ValueError("Expected the real bootstrap deployment")
            native_layout, projected = [unpack_matrix(record[key], (env.K, env.N))
                                        for key in ("native_matrix", "projected_matrix")]
            ordinary, learned = [support_lower_bound(layout, features) for layout in (native_layout, projected)]
            if ordinary["excludes_native_decoder"]:
                raise AssertionError("Native positive control fails the necessary support condition")
            rows.append(dict(seed=seed, case=case_name, native_bound=ordinary["minimum_mandatory"],
                             learned_bound=learned["minimum_mandatory"], native_limit=ordinary["basic_transport_limit"],
                             learned_certified_unreachable=learned["excludes_native_decoder"],
                             relocated=int((native_layout ^ projected).sum()) // 2))
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113, 20261118)))
    parser.add_argument("--cases", nargs="+", default=["A", "B", "C"])
    args = parser.parse_args()
    check(args.evaluations, args.output, args.seeds, args.cases)
