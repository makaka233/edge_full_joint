"""Evaluation-only histogram reader and explicitly invoked recorded-action replay.

The caller may replay ONLY matrices already executed by a frozen evaluation
policy. This module never samples a policy or chooses a matrix.
"""
import argparse
import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.environment import CURRENT_ENGINE, Environment, load_library, read_catalog, read_routes

OFFICIAL_SHA = "df31ab2ccf30741a4758a125cf51e96f34af745c1654aa848efd7647b154aa72"
SCHEMA = [160, 1, 8, 46082, -20, 24, 10]
DEFAULT_DLL = ROOT / "runs/results/REBUILD160/observer/observer160.dll"
U64P = ct.POINTER(ct.c_uint64)
I64P = ct.POINTER(ct.c_int64)
D64P = ct.POINTER(ct.c_double)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interval(bucket):
    if bucket == 0:
        return 0., math.ldexp(1., SCHEMA[4])
    if bucket == SCHEMA[3]-1:
        return math.ldexp(1., SCHEMA[5]+1), None
    if not 0 < bucket < SCHEMA[3]-1:
        raise ValueError("invalid latency bucket")
    exponent, mantissa = divmod(bucket-1, 1 << SCHEMA[6])
    exponent += SCHEMA[4]
    return (math.ldexp(1.+mantissa/(1 << SCHEMA[6]), exponent),
            math.ldexp(1.+(mantissa+1)/(1 << SCHEMA[6]), exponent))


def quantile_bounds(counts):
    counts = np.asarray(counts)
    if counts.shape != (SCHEMA[3],) or counts.dtype != np.uint64:
        raise ValueError("expected the uint64 histogram defined by schema 160/1")
    cumulative = np.cumsum(counts, dtype=np.uint64)
    total = int(cumulative[-1])
    result = {}
    for name, numerator, denominator in (("p50", 1, 2), ("p95", 95, 100), ("p99", 99, 100)):
        if not total:
            result[name] = None
            continue
        rank = (numerator*total+denominator-1)//denominator
        bucket = int(np.searchsorted(cumulative, np.uint64(rank), side="left"))
        low, high = interval(bucket)
        result[name] = dict(lower_s=low, upper_s=high, upper_exclusive=True,
                            bucket=bucket, rank=rank, population=total)
    return result


@dataclass(frozen=True)
class Histogram:
    counts: np.ndarray
    completed: np.ndarray
    updates: int
    invalid: int
    pending: int
    naturally_settled: bool

    def summary(self):
        combined = self.counts.sum(0, dtype=np.uint64)
        bounds = quantile_bounds(combined)
        return dict(schema=SCHEMA, completed_requests=int(combined.sum()), pending=self.pending,
                    updates=self.updates, invalid=self.invalid,
                    completed_only_quantile_bounds_s=bounds,
                    all_arrivals_quantile_bounds_s=bounds if self.naturally_settled else None,
                    per_service_completed_quantile_bounds_s=[quantile_bounds(row) for row in self.counts],
                    per_service_completed=self.completed.tolist(),
                    underflow=int(combined[0]), overflow=int(combined[-1]),
                    in_range_relative_bin_width_bound=1/(1 << SCHEMA[6]),
                    interpretation=("Nearest-rank empirical quantiles are enclosed by the reported bins; "
                                    "no exact point estimate is asserted. Unfinished requests are not in "
                                    "completed-only quantiles. All-arrival quantiles require natural settlement. "
                                    "Merge counts across scenes before taking a request-weighted quantile."))


class LatencyObserver:
    def __init__(self, path=DEFAULT_DLL):
        self.path = Path(path).resolve()
        self.dll = load_library(self.path)
        self.dll.rebuild160_latency_schema.argtypes = [I64P, ct.c_size_t]
        self.dll.rebuild160_latency_bucket.argtypes = [ct.c_double]
        self.dll.rebuild160_latency_read.argtypes = [ct.c_void_p, U64P, ct.c_size_t, U64P, ct.c_size_t]
        schema = np.empty(7, dtype=np.int64)
        if self.dll.rebuild160_latency_schema(schema.ctypes.data_as(I64P), schema.size) != 0 or schema.tolist() != SCHEMA:
            raise RuntimeError("latency observer schema mismatch")

    def read(self, env):
        if env.dll is not self.dll:
            raise ValueError("histogram handles must originate from this observer DLL")
        counts = np.empty((SCHEMA[2], SCHEMA[3]), dtype=np.uint64)
        metadata = np.empty(SCHEMA[2]+2, dtype=np.uint64)
        status = self.dll.rebuild160_latency_read(env.handle, counts.ctypes.data_as(U64P), counts.size,
                                                 metadata.ctypes.data_as(U64P), metadata.size)
        if status != 0:
            raise RuntimeError(f"histogram read failed: {status}")
        report = env.report()
        completed, updates, invalid = metadata[:8].copy(), int(metadata[8]), int(metadata[9])
        if (invalid or not np.array_equal(counts.sum(1, dtype=np.uint64), completed)
                or updates != int(completed.sum()) or updates != report.completed):
            raise RuntimeError("invalid/incomplete histogram; snapshot restore is unsupported")
        counts.flags.writeable = completed.flags.writeable = False
        return Histogram(counts, completed, updates, invalid, report.pending, bool(report.done and not report.pending))


def physical_bytes(env):
    """Read all common audit buffers; no settling, RNG draw, or physical write."""
    buffers = {}
    report = np.empty(7, np.float64)
    done = env.dll.rebuild03_report(env.handle, report.ctypes.data_as(D64P), report.size)
    if done < 0:
        raise RuntimeError("report failed")
    buffers["report"] = report.tobytes()
    buffers["done"] = int(done)
    buffers["resources"] = env.resources().tobytes()
    risk = env.risk()
    buffers["risk"] = (risk["reason"], np.array([risk["area"], risk["high"], risk["pending"], risk["time"]], np.float64).tobytes())
    if not done and not risk["reason"] and report[0] % 7200 == 0:
        observation, valid = env.observe()
        buffers["observation"] = (valid, observation.tobytes())
    audit = env.audit()
    buffers["service_counts"] = np.asarray(audit["counts"], np.int64).tobytes()
    buffers["service_delay"] = np.asarray(audit["delay"], np.float64).tobytes()
    buffers["marks"] = (audit["marks"], audit["fingerprint"])
    buffers["resource_times"] = env.resource_times().tobytes()
    for name, size in (("rebuild121_audit", 32*12), ("rebuild130_tail", 6)):
        if hasattr(env.dll, name):
            fn = getattr(env.dll, name)
            fn.argtypes = [ct.c_void_p, D64P, ct.c_size_t]
            array = np.empty(size, np.float64)
            code = fn(env.handle, array.ctypes.data_as(D64P), size)
            if code < 0:
                raise RuntimeError(f"{name} failed")
            buffers[name] = (int(code), array.tobytes())
    return buffers


def assert_bitwise_equal(original, observed):
    """Call after feeding the same recorded X to both environments."""
    left, right = physical_bytes(original), physical_bytes(observed)
    different = [key for key in left.keys() | right.keys() if left.get(key) != right.get(key)]
    if different:
        raise ArithmeticError(f"observer changed common state buffers: {different}")
    return sorted(left)


def _same_recorded(actual, recorded, name):
    """JSON binary64 round-trips are compared by bits, with no tolerance."""
    import struct
    if isinstance(recorded, dict):
        if not isinstance(actual, dict) or actual.keys() != recorded.keys():
            raise ArithmeticError(f"recorded dictionary differs: {name}")
        for key in recorded:
            _same_recorded(actual[key], recorded[key], f"{name}.{key}")
    elif isinstance(recorded, list):
        if len(actual) != len(recorded):
            raise ArithmeticError(f"recorded array length differs: {name}")
        for i, (left, right) in enumerate(zip(actual, recorded, strict=True)):
            _same_recorded(left, right, f"{name}[{i}]")
    elif isinstance(recorded, float):
        if struct.pack("<d", float(actual)) != struct.pack("<d", recorded):
            raise ArithmeticError(f"recorded floating-point bits differ: {name}")
    elif actual != recorded:
        raise ArithmeticError(f"recorded value differs: {name}")


def validate_recorded_file(path):
    """Validate a complete tag's existing evidence, without creating an engine."""
    from training.deployment_feedback import population_accounting
    path = Path(path).resolve()
    if path.suffix != ".json" or path.name in ("latest.json", "status.json") or path.stem.endswith("-partial"):
        raise ValueError("replay requires an immutable completed <tag>.json, not a live/partial snapshot")
    raw = path.read_bytes()
    document = json.loads(raw)
    rows = document.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("recorded tag has no trajectory rows")
    accounting = population_accounting(rows)
    required = {"report", "risk", "fingerprint", "stamp", "packed", "copies", "cpu", "links",
                "service_counts", "service_delay", "service_arrival_delta", "service_completed_delay_delta"}
    for i, row in enumerate(rows):
        if int(row.get("calls", len(row["steps"]))) != len(row["steps"]):
            raise ValueError(f"source row {i} has unrecorded calls")
        last = None
        for j, step in enumerate(row["steps"]):
            if required-step.keys():
                raise ValueError(f"source row {i} step {j} lacks audit fields: {sorted(required-step.keys())}")
            packed = bytes.fromhex(step["packed"])
            if len(packed) != 88:
                raise ValueError("source matrix is not a complete 22 by 32 binary deployment")
            matrix = np.unpackbits(np.frombuffer(packed, np.uint8)).reshape(22, 32)
            if matrix.sum(1).tolist() != step["copies"] or (matrix.sum(1) == 0).any():
                raise ValueError("source matrix/count/coverage discrepancy")
            if step.get("period", j) != j:
                raise ValueError("source period indices are not consecutive")
            if j >= 168 and packed != last:
                raise ValueError("recorded settlement changed the final deployment")
            last = packed
    return dict(path=path, document=document, rows=rows,
                sha256=hashlib.sha256(raw).hexdigest(), accounting=accounting,
                recorded_calls=sum(len(r["steps"]) for r in rows))


def _capture_recorded_step(env, matrix, expected, period, previous_audit):
    """One actual replay step. Only the caller's already-executed matrix enters."""
    from dataclasses import asdict
    before_observation, valid = env.observe()
    frame = env.resources()
    stamp = hashlib.sha256(frame.tobytes()+before_observation[:valid*256].tobytes()).hexdigest()
    _same_recorded(stamp, expected["stamp"], "pre-decision stamp")
    before_report, before_times = env.report(), env.resource_times()
    raw = matrix.tobytes()
    # Match direct_rollout: a tail holds the last deployed matrix while its
    # requests settle; it is not a new deployment against a later frame.
    if period < 168:
        env.validate_layout(matrix)
    if env.report() != before_report or matrix.tobytes() != raw:
        raise ArithmeticError("replay legality audit changed physical state or matrix")
    done = env.step(matrix)
    if matrix.tobytes() != raw:
        raise ArithmeticError("replay changed the recorded deployment")
    report, risk, audit = env.report(), env.risk(), env.audit()
    if done != report.done:
        raise ArithmeticError("replay terminal flag differs from report")
    counts, delay = np.asarray(audit["counts"], np.int64), np.asarray(audit["delay"], np.float64)
    current = dict(report=asdict(report), risk=risk, fingerprint=audit["fingerprint"], stamp=stamp,
                   packed=np.packbits(matrix).tobytes().hex(), copies=matrix.sum(1).astype(int).tolist(),
                   service_counts=counts.tolist(), service_delay=delay.tolist(),
                   service_arrival_delta=(counts-np.asarray(previous_audit["counts"], np.int64)).tolist(),
                   service_completed_delay_delta=(delay-np.asarray(previous_audit["delay"], np.float64)).tolist())
    times = env.resource_times()-before_times
    for name, load in (("cpu", times[:, :32]), ("links", times[:, 32:])):
        current[name] = dict(busiest=int(load[0].argmax()), busy=float(load[0].max()), shared=float(load[1].max()))
    if period < 168 and not done and not risk["reason"]:
        observation, valid = env.observe()
        current["service_area"] = (900*observation[7016:9064].reshape(-1, 8).sum(0)).tolist()
    for key in current:
        if key not in expected:
            raise ArithmeticError(f"original step lacks reproduced audit field {key}")
        _same_recorded(current[key], expected[key], key)
    if "service_area" in expected and "service_area" not in current:
        raise ArithmeticError("original service-residence observation is unavailable on replay")
    return current, audit


def replay(path, workers=2, *, observer_path=DEFAULT_DLL):
    """Replay ALL rows of one executed tag on official and passive DLLs.

    This function advances both engines and must be explicitly invoked through
    the project's main entry point. It never loads weights, samples a policy,
    adds periods, selects candidate deployments, or restores snapshots.
    Returns a new evidence directory beneath <run>/<tag>/.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datetime import datetime, timezone
    import copy
    import secrets
    import subprocess
    from threading import Event, Lock
    import time

    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 through 16")
    source = validate_recorded_file(path)
    path, rows = source["path"], source["rows"]
    if sha(CURRENT_ENGINE) != OFFICIAL_SHA:
        raise RuntimeError("official physical engine hash mismatch")
    observer_path = Path(observer_path).resolve()
    build_path, no_step_path = observer_path.with_name("build.json"), observer_path.with_name("no-step.json")
    build, no_step = json.loads(build_path.read_bytes()), json.loads(no_step_path.read_bytes())
    observer_sha = sha(observer_path)
    if (build["observer_sha256"] != observer_sha or no_step["observer_sha256"] != observer_sha
            or no_step["official_engine_sha256"] != OFFICIAL_SHA or no_step["engine_step_calls"] != 0):
        raise RuntimeError("observer build/no-step verification identity mismatch")
    for name, expected in build["source"].items():
        if sha(ROOT/"simulation/native"/name) != expected:
            raise RuntimeError(f"observer source no longer matches its build: {name}")
    training_status = json.loads((path.parent/"status.json").read_bytes())
    if training_status.get("version", {}).get("engine") != OFFICIAL_SHA:
        raise RuntimeError("recorded training run used an unregistered physical engine")
    observer, baseline = LatencyObserver(observer_path), load_library()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")+"-"+secrets.token_hex(3)
    output = path.parent/path.stem/("latency-replay-"+stamp)
    output.mkdir(parents=True, exist_ok=False)
    lock, aborted = Lock(), Event()
    results = [dict(index=i, seed=int(row["seed"]), draw=int(row.get("draw", row.get("rep", 0))),
                    state="pending", original_status=row["status"], original_calls=len(row["steps"]),
                    official_attempts=0, observer_attempts=0, verified_steps=[])
               for i, row in enumerate(rows)]
    histograms = [None]*len(rows)
    started = time.monotonic()
    manifest = dict(kind="All-row replay of actually executed matrices; no policy or candidate selection",
                    source=str(path), source_sha256=source["sha256"], original_accounting=source["accounting"],
                    source_training_commit=training_status.get("version", {}).get("commit"),
                    replay_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    helper_sha256=sha(__file__), official_engine_sha256=OFFICIAL_SHA,
                    observer_sha256=observer_sha, observer_build=build, schema=SCHEMA,
                    workers=workers, source_rows=len(rows), planned_native_calls=2*source["recorded_calls"],
                    snapshot_restores=0, state="running", rows=results)

    def write_json(target, data):
        temporary = target.with_suffix(target.suffix+".tmp")
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        temporary.replace(target)

    def publish(index, result):
        with lock:
            results[index] = copy.deepcopy(result)
            manifest["elapsed_seconds"] = time.monotonic()-started
            manifest["official_call_attempts"] = sum(r["official_attempts"] for r in results)
            manifest["observer_call_attempts"] = sum(r["observer_attempts"] for r in results)
            write_json(output/f"row-{index:03d}.json", result)
            write_json(output/"status.json", manifest)

    write_json(output/"status.json", manifest)

    def run_row(index):
        row = rows[index]
        result = copy.deepcopy(results[index])
        try:
            if aborted.is_set():
                raise InterruptedError("another row failed verification; no additional replay begun")
            with Environment(baseline, int(row["seed"]), 168, occupancy=True) as original, Environment(
                    observer.dll, int(row["seed"]), 168, occupancy=True) as observed:
                assert_bitwise_equal(original, observed)
                previous = [original.audit(), observed.audit()]
                result["state"] = "running"
                publish(index, result)
                for period, recorded in enumerate(row["steps"]):
                    if aborted.is_set():
                        raise InterruptedError("another row failed verification; retaining this verified prefix")
                    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(recorded["packed"]), np.uint8)).reshape(22, 32)
                    matrix.flags.writeable = False
                    # No cancellation between the paired calls: complete both
                    # sides of an already-started comparison before aborting.
                    result["official_attempts"] += 1
                    publish(index, result)
                    first, previous[0] = _capture_recorded_step(original, matrix, recorded, period, previous[0])
                    result["observer_attempts"] += 1
                    publish(index, result)
                    second, previous[1] = _capture_recorded_step(observed, matrix, recorded, period, previous[1])
                    _same_recorded(second, first, "paired replay audit")
                    fields = assert_bitwise_equal(original, observed)
                    before = physical_bytes(observed)
                    histogram = observer.read(observed)
                    if physical_bytes(observed) != before:
                        raise ArithmeticError("histogram read changed physical state")
                    histograms[index] = histogram
                    result["verified_steps"].append(dict(period=period, source_matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                                                        simulated_seconds=first["report"]["time"],
                                                        common_bitwise_fields=fields, report=first["report"], risk=first["risk"],
                                                        fingerprint=first["fingerprint"], latency=histogram.summary()))
                    temporary = output/f"row-{index:03d}-histogram.tmp.npz"
                    np.savez_compressed(temporary, schema=np.array(SCHEMA, np.int64), counts=histogram.counts,
                                        completed=histogram.completed, source_sha256=source["sha256"])
                    temporary.replace(output/f"row-{index:03d}-histogram.npz")
                    publish(index, result)
                result["state"] = "verified"
                result["latency"] = histogram.summary()
                publish(index, result)
                return result
        except BaseException as exc:
            aborted.set()
            result.update(state="interrupted" if isinstance(exc, InterruptedError) else "failed", error=repr(exc))
            publish(index, result)
            raise

    failures = []
    with ThreadPoolExecutor(max_workers=min(workers, len(rows)), thread_name_prefix="latency-replay") as pool:
        futures = [pool.submit(run_row, i) for i in range(len(rows))]
        for future in as_completed(futures):
            try:
                future.result()
            except BaseException as exc:
                failures.append(repr(exc))
    all_verified = all(r["state"] == "verified" for r in results)
    available = [h for h in histograms if h is not None]
    combined = None
    if available:
        counts = np.sum([h.counts for h in available], axis=0, dtype=np.uint64)
        completed = np.sum([h.completed for h in available], axis=0, dtype=np.uint64)
        total = Histogram(counts, completed, sum(h.updates for h in available), sum(h.invalid for h in available),
                          sum(h.pending for h in available), all_verified and all(h.naturally_settled for h in available))
        combined = total.summary()
        combined["scope"] = "all recorded rows" if all_verified else "verified prefixes only; missing rows/tails remain unknown"
        combined["source_rows_without_verified_histogram"] = [i for i, h in enumerate(histograms) if h is None]
        np.savez_compressed(output/"merged-histogram.npz", schema=np.array(SCHEMA, np.int64), counts=counts,
                            completed=completed, source_sha256=source["sha256"], all_source_rows_verified=all_verified)
    if sha(path) != source["sha256"] or sha(CURRENT_ENGINE) != OFFICIAL_SHA or sha(observer_path) != observer_sha:
        failures.append("A frozen source file or DLL changed during replay")
        all_verified = False
        if combined is not None:
            combined["all_arrivals_quantile_bounds_s"] = None
            combined["scope"] = "invalidated: frozen source/DLL identity changed"
    manifest.update(state="verified" if all_verified else "failed", all_source_rows_verified=all_verified,
                    elapsed_seconds=time.monotonic()-started, merged_latency=combined, failures=failures)
    write_json(output/"status.json", manifest)
    write_json(output/"results.json", manifest)
    if not all_verified:
        raise RuntimeError(f"recorded-action replay verification failed; all partial evidence retained at {output}")
    return output


def verify_no_step(path=DEFAULT_DLL):
    if sha(CURRENT_ENGINE) != OFFICIAL_SHA:
        raise RuntimeError("official engine hash changed; refusing comparison")
    baseline = load_library()
    observer = LatencyObserver(path)
    for field in ("nodes", "stages", "links"):
        if getattr(read_catalog(baseline), field).tobytes() != getattr(read_catalog(observer.dll), field).tobytes():
            raise ArithmeticError(f"catalog mismatch: {field}")
    if read_routes(baseline).tobytes() != read_routes(observer.dll).tobytes():
        raise ArithmeticError("route mismatch")
    checked = []
    for seed in (160990001, 160990002, 160990003):
        with Environment(baseline, seed, 168, occupancy=True) as reference, Environment(observer.dll, seed, 168, occupancy=True) as observed:
            fields = assert_bitwise_equal(reference, observed)
            before = physical_bytes(observed)
            first, second = observer.read(observed), observer.read(observed)
            if (first.counts.any() or second.counts.any() or first.updates or physical_bytes(observed) != before
                    or observed.report().time != 0 or reference.report().time != 0):
                raise ArithmeticError("time-zero histogram read changed state")
            checked.append(dict(seed=seed, time=0., matched_fields=fields, histogram_updates=first.updates))
    # Every finite bin edge and its adjacent representable values are checked
    # through the compiled classifier; this does not create or step an engine.
    bucket_cases = 0
    for b in range(1, SCHEMA[3]-1):
        low, high = interval(b)
        for value, expected in ((low, b), (np.nextafter(high, low), b),
                                (np.nextafter(low, 0.), b-1), (high, b+1)):
            actual = observer.dll.rebuild160_latency_bucket(float(value))
            if actual != expected:
                raise ArithmeticError(f"latency bin edge mismatch: {b}, {value}, {actual}, {expected}")
            bucket_cases += 1
    for value, expected in ((0., 0), (-1., -1), (float("nan"), -1), (float("inf"), -1)):
        if observer.dll.rebuild160_latency_bucket(value) != expected:
            raise ArithmeticError("latency exceptional-value classification mismatch")
        bucket_cases += 1
    if sha(CURRENT_ENGINE) != OFFICIAL_SHA:
        raise ArithmeticError("official engine changed during read-only verification")
    return dict(schema=SCHEMA, official_engine_sha256=OFFICIAL_SHA, observer_sha256=sha(path),
                engine_step_calls=0, snapshot_restores=0, classifier_cases=bucket_cases, scenes=checked,
                histogram_bytes=SCHEMA[2]*SCHEMA[3]*8,
                outcome="Time-zero/common-buffer and bucket-boundary checks passed. Executed-trajectory equivalence is not yet verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, default=DEFAULT_DLL)
    parser.add_argument("--verify-no-step", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"runs/results/REBUILD160/observer/no-step.json")
    arguments = parser.parse_args()
    result = verify_no_step(arguments.dll)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(arguments.output), step_calls=0, classifier_cases=result["classifier_cases"],
                          observer_sha256=result["observer_sha256"])))
