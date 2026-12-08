"""Check every archived cycle record against the matching prefix after continuation."""
import argparse
import hashlib
import json
from pathlib import Path


def checksum(rows):
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def rows(path, cycle):
    # A live training writer may be appending the next, unrelated record.
    records = [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
    return [r for r in records if r.get("cycle", cycle) == cycle]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", required=True, type=Path)
    p.add_argument("--resumed", required=True, type=Path)
    p.add_argument("--cycle", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    streams = ["updates.jsonl", "dispatch_pairs.jsonl"] + [
        f"{stem}.{a.cycle}.jsonl" for stem in ("timing", "successors", "pairs")]
    results = {}
    for stream in streams:
        old = rows(a.original / stream, a.cycle)
        new = rows(a.resumed / stream, a.cycle)[:len(old)]
        if not old or len(new) != len(old):
            raise ValueError(f"The continuation has not covered the archived {stream}")
        discrepancies = [dict(position=i+1,
                              keys=[k for k in sorted(set(x)|set(y)) if x.get(k) != y.get(k)])
                         for i,(x,y) in enumerate(zip(old, new, strict=True)) if x != y]
        results[stream] = dict(records=len(old), complete_records_equal=(old == new),
                               archived_canonical_sha256=checksum(old), resumed_canonical_sha256=checksum(new),
                               first_discrepancies=discrepancies[:3])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(cycle=a.cycle, streams=results), indent=2), encoding="utf-8")
    if not all(s["complete_records_equal"] for s in results.values()):
        raise RuntimeError("Continuation differs from the archived training prefix")
    print("Verified every archived optimizer, dispatch and physical record", flush=True)


if __name__ == "__main__":
    main()
