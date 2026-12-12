"""Causal inputs from the sealed urban D schedules. No rollout or policy update."""
from hashlib import sha256
import json

import numpy as np

from ..paths import PROJECT, RESULTS
from .environment_b_design import fees, legal
from .environment_b_pair import require
from .urban_demand import UrbanDemand
from .urban_profile import city_profile
from .urban_review import CASES, HARDWARE


STUDY = RESULTS / "URBAN_INFERENCE_20261213" / "study"
RECEIPT_SHA = "a6dd98f0d13dfa535363da6ba8ba15d1b73563911e68a9d8227f44d7c442b1bd"


def _sealed(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Changed urban evidence: {path.name}")
    return raw


def load_prefix(day: int, period: int):
    """Return hardware, features and separate provenance before zero-based period.

    Whole-file hashes authenticate the archive. Only rows [0, period) supply
    features. Settled cohort outcomes may cross boundaries and are never used.
    """
    keys = dict(CASES)
    require(type(day) is int and day in keys, "Unknown urban replay day")
    require(type(period) is int and 0 <= period < 12, "Invalid decision period")
    key = keys[day]
    receipt = json.loads(_sealed(STUDY / "receipt.json", RECEIPT_SHA))
    base = STUDY / str(HARDWARE)
    folder = base / str(key)
    scenario = receipt["hashes"][f"{HARDWARE}/scenario.json"]
    city = city_profile()
    require(city == json.loads(_sealed(base / "scenario.json", scenario)), "Urban profile drift")
    hw = city["hardware"]
    seal = receipt["hashes"][f"{HARDWARE}/{key}/hashes.json"]
    hashes = json.loads(_sealed(folder / "hashes.json", seal))
    info = json.loads(_sealed(folder / "input.json", hashes["input.json"]))
    require((info["day_offset"], info["key"]) == (day, key), "Wrong day identity")
    plans = json.loads(_sealed(folder / "plans.json", hashes["plans.json"]))["D"]
    lines = _sealed(folder / "D.jsonl", hashes["D.jsonl"]).splitlines()
    require(min(len(info["records"]), len(plans), len(lines)) >= period, "Incomplete prefix")

    counts = np.empty((period, 32, 10), dtype=np.int64)
    utilization = np.empty((period, 168), dtype=np.float64)
    old = None
    stamps = []
    source = UrbanDemand(city, key) if period else None
    for j in range(period):
        row = json.loads(lines[j])
        record = info["records"][j]
        rows = source.requests(day * 12 + j)
        stamp = sha256(rows).hexdigest()
        require(row["arm"] == "D" and row["gs"] == record["gs"] == j + 1
                and not record["tail"] and row["arrived"] == record["count"] == len(rows)
                and stamp == record["sha256"], f"Request identity at GS {j+1}")
        stamps.append(stamp)
        counts[j] = np.bincount(10 * rows["ap"].astype(int) + rows["service"],
                                minlength=320).reshape(32, 10)
        # Served work divided by window capacity: CPU, directed links, AP.
        u = np.asarray(row["utilization"], dtype=float)
        require(u.shape == (168,) and np.all((u >= -1e-9) & (u <= 1+1e-9)),
                f"Invalid utilization at GS {j+1}")
        utilization[j] = u
        packed = np.frombuffer(bytes.fromhex(plans[j]), dtype=np.uint8)
        layout = np.unpackbits(packed).reshape(28, 32).astype(bool)
        previous = layout if old is None else old
        require(legal(layout, hw) and layout.sum() == row["replicas"]
                and np.count_nonzero(layout != previous) == row["changed_bits"]
                and np.allclose(fees(layout, previous, hw), (row["holding"], row["switch"]),
                                atol=1e-12, rtol=0), f"Deployment mismatch at GS {j+1}")
        old = layout

    history = dict(counts=counts, utilization=utilization, old=old)
    evidence = dict(source=folder.relative_to(PROJECT).as_posix(), commit=receipt["commit"],
                    day=day, key=key, period=period, arm="D", requests=int(counts.sum()),
                    receipt_sha256=RECEIPT_SHA, scenario_sha256=scenario, manifest_sha256=seal,
                    request_sha256=stamps, counts_sha256=sha256(counts).hexdigest(),
                    utilization_sha256=sha256(utilization).hexdigest(),
                    old_sha256=None if old is None else sha256(old).hexdigest())
    return hw, history, evidence
