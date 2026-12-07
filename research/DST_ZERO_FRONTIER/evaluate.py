"""Evaluate one native or location-head checkpoint on a complete registered holdout."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
import struct

import numpy as np
import torch

from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_5040.evaluate_policy_ablation import PERIOD_FIELDS
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas
from research.DST_PLACEMENT_LEARNING.experiment import full_case, setup
from research.DST_PLACEMENT_LEARNING.model import LocationHead, location_features
from scripts.joint_compare_frozen import dumps, file_hash, request_records

# Canonical matched arrivals in the previously frozen A and B test populations.
FLOW_REFERENCES = {
    "A": (64344, "d54ee0a64c5f3323cc2b08f9322672c231bffe17d58d426b9bb8e43b7032f222",
          "8ca8b8cfdbaa3d5a4f61e6f33c77057e8d5e1e1a68ad547ddc7c430fcba9ff98"),
    "B": (71969, "38bedf555f4d449ed0ee5e7dea31f5dd61d312c0e71606ee2ac378300f88fcad",
          "31351ed947c8a93e395e233403ef6fae26956bff7c14c7016ffd5ddecbffac86"),
}


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(dumps(data) + "\n", encoding="utf-8")
    tmp.replace(path)


def policy_signature(learner, ident):
    from edge_joint.matched_service import digest
    # Full inference metadata include the timing calibration and system reward scale.
    return digest(dict(seed=ident["seed"], networks=learner.hashes(), cfg=vars(learner.cfg),
                       timing=learner.t.state()["meta"], offset=learner.offset,
                       prior=getattr(learner.t, "timing_prior_spec", None)))


def evaluate(args):
    root, learner, ident, checkpoint_sha, candidate = setup(args)
    signature = policy_signature(learner, ident)
    head_sha = file_hash(args.head) if args.head else None
    record = dict(seed=ident["seed"], gs=ident["training_gs"], signature=signature,
                  checkpoint_sha256=checkpoint_sha, head_sha256=head_sha, case=args.case,
                  counts=ident["counts"], network_hashes=ident["hashes"], periods=168,
                  case_registration=full_case(args.case), train=False)
    snapshot_meta = args.checkpoint.with_suffix(".json")
    if snapshot_meta.is_file():
        meta = json.loads(snapshot_meta.read_bytes())
        if (meta["checkpoint_sha256"] != checkpoint_sha or meta["hashes"] != ident["hashes"]
                or (head_sha is not None and meta["head_sha256"] != head_sha)):
            raise ValueError("Snapshot receipt differs from loaded model")
        record["training_counts"] = meta["counts"]
        record["position_updates"] = meta.get("position_updates", 0)
    if (root / "complete.json").exists():
        complete = json.loads((root / "complete.json").read_bytes())
        saved = complete["registration"]
        for key in ("training_counts", "position_updates"):
            if key not in saved and key in record:
                saved[key] = record[key]
        if saved != record:
            raise ValueError("Output belongs to another policy or demand")
        return
    write(root / "registration.json", record)
    projection = None
    proposals = []
    if args.head:
        payload = torch.load(args.head, weights_only=True)
        if (payload["checkpoint_sha256"], payload["model_seed"], payload["training_gs"]) != (
                checkpoint_sha, ident["seed"], ident["training_gs"]):
            raise ValueError("Location head does not belong to this checkpoint")
        head = LocationHead()
        head.load_state_dict(payload["state_dict"])
        head.eval()
        def projection(env, raw, period):
            result = head.layout(location_features(env, raw), raw, env.spec, env.capacity)
            if (not np.array_equal(placement_quotas(result, env.capacity), placement_quotas(raw, env.capacity))
                    or np.any(result.T @ env.spec > env.capacity + 1e-8)):
                raise AssertionError("Changed quota or exceeded capacity")
            proposals.append((period, matrix_hex(result), int((result ^ raw).sum())))
            return result

    cache = getattr(args, "initial_cache", None)
    if cache is not None:
        reference = json.loads((cache / "complete.json").read_bytes())
        old = reference["registration"]
        if (ident["training_gs"] != 0 or old["gs"] != 0 or old["seed"] != ident["seed"]
                or old["signature"] != signature or old["case_registration"] != full_case(args.case)
                or old["train"] or old["head_sha256"] is not None
                or tuple(reference["flow"]) != FLOW_REFERENCES[args.case]
                or any(ident["counts"].values()) or (args.head and torch.count_nonzero(head.weight).item())):
            print("Initial reference differs. Running a fresh physical evaluation.", flush=True)
            cache = None
    if cache is not None:
        for name in ("periods.jsonl", "requests.jsonl.gz", "flows.json"):
            dest = root / name
            if dest.exists():
                if file_hash(dest) != file_hash(cache / name):
                    raise ValueError("Output contains a different trajectory")
            else:
                try:
                    os.link(cache / name, dest)
                except OSError:
                    shutil.copyfile(cache / name, dest)
        receipt = dict(registration=record, metrics=reference["metrics"], flow=reference["flow"],
                       different_proposals=0, relocated_proposal_replicas=0,
                       final_head_sha256=head_sha, identical_initial_policy_sha256=signature,
                       reused_physical_receipt_sha256=file_hash(cache / "complete.json"))
        write(root / "complete.json", receipt)
        return
    with (root / "periods.jsonl").open("w", encoding="utf-8") as stream:
        def settled(row):
            stream.write(dumps({k: row[k] for k in PERIOD_FIELDS}) + "\n")
            if row["period"] % 28 == 0:
                stream.flush()
        result = physical_evaluation(learner, full_case(args.case), candidate, periods=168,
                                     policy="joint", include_ledger=True, on_settled=settled,
                                     placement_transform=projection)
    rows = result["rows"]
    if (len(rows) != 168 or result["train"] or result["new_T_updates"] or not result["complete_episode"]
            or rows[0]["action"] != "BOOTSTRAP" or signature != policy_signature(learner, ident)):
        raise AssertionError("Incomplete trajectory or changed policy")
    if args.head:
        active = None
        if len(proposals) != len(rows):
            raise AssertionError("Expected one deployment plan per physical window")
        for (period, packed, _), row in zip(proposals, rows, strict=True):
            if row["action"] != "KEEP":
                active = packed
            if period != row["period"] or packed != row["candidate_matrix"] or active != row["active_matrix"]:
                raise AssertionError("Timing and deployment diverged from the proposed layout")

    identity = hashlib.sha256()
    key = struct.Struct("<QQIIdI")
    delays = []
    with gzip.open(root / "requests.jsonl.gz", "wt", compresslevel=2, encoding="utf-8") as stream:
        for item in request_records(result):
            identity.update(key.pack(item["id"], item["user"], item["access"], item["service"],
                                     item["arrival"], item["period"]))
            delays.append(item["penalized_e2e_seconds"])
            stream.write(dumps(item) + "\n")
    counts = len(delays)
    values = result["metrics"]
    np.testing.assert_allclose((np.mean(delays), np.quantile(delays, .99), np.mean([r["reward_raw"] for r in rows])),
                               (values["task_penalized"], values["p99"], values["reward"]), rtol=0, atol=1e-10)
    flow_keys = result["external_step_hashes"]
    signatures = (counts, identity.hexdigest(), hashlib.sha256("\n".join(flow_keys).encode()).hexdigest())
    if signatures != FLOW_REFERENCES[args.case] or counts != values["requests"]:
        raise AssertionError("Demand or request count differs from the registered holdout")
    write(root / "flows.json", dict(external_step_hashes=flow_keys, request_identity_sha256=identity.hexdigest()))
    write(root / "complete.json", dict(registration=record, metrics=values, flow=signatures,
                                       different_proposals=sum(changed > 0 for _, _, changed in proposals),
                                       relocated_proposal_replicas=sum(changed // 2 for _, _, changed in proposals),
                                       final_head_sha256=file_hash(args.head) if args.head else None))
    print(ident["seed"], ident["training_gs"], args.case, values["task_penalized"] * 1000, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expected-seed", required=True, type=int)
    parser.add_argument("--expected-gs", required=True, type=int)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--case", required=True, choices=FLOW_REFERENCES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial-cache", type=Path, help="Exact previously measured GS 0 policy on this demand")
    evaluate(parser.parse_args())
