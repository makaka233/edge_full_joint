"""Narrow H3 evaluation compatibility proof. Reads fixed Git blobs as bytes only.

No checkout, imports from Git, checkpoint deserialization, inference or writes.
The source of truth is the recorded file content, even when the launch HEAD
was a different commit. A changed H3 dependency is an error by default.
"""
import difflib
import json
from pathlib import Path
import subprocess

import numpy as np

from .paired_runs import digest, folder, read, require, system


ROOT = Path(__file__).resolve().parents[2]
TRAIN = "9160fe63db8c875736fe51c89efb7e7624a9cba2"
SNAP = "618de45de4d147457a35d37c34d51718886e401d"
SCALE = "e2ae860750911b20ce017b22167f0fd6eed17dd6"
FILES = ("agent192.py", "learn192.py", "validate192.py")
OLD = ("a6bddcf87a1d61e40cc01e4b78648a6fbeab813fb2de71f03687ca23875b6649",
       "4a74fa3b4e1669a38d909493264061d7dac8f6a0265f9af7c9398024aed6a140",
       "ef8adb9001836487d7ad352d75f4ff12ce75674c61ad54393da16bab9364b8d0")
HASHES = {
    TRAIN: OLD,
    SNAP: (*OLD[:2], "cbefc2ce49059ff04aa308e7090bc7103f9651ddce18cc4f87b6e55a9befb61d"),
    SCALE: ("209f959801d6fde05fc7a2ad4aef392289621ff7df98047008f3d67d0ba297ac",
            "a15ca603a5a0f4f7c15d652bf2067a6a2142b4cebc28431e5094dc54116726b2",
            "6828ccf4f2a73797f322a21f31d35443fbe03ddcfce44e514e4cc20f24b5e139"),
}
# Existing run192 entry point or the later census, crossed and speed commands.
# None of these dispatch branches is selected by study192 validate.
RUNNERS = {"74a82277c3b06e97998470210271a26fc10e74b1ad21f52a2bef92e3e4e2369e",
           "325917475f2e71bbde38ec11b59693d891887104345b9e17fbe42fc052599fa4",
           "9bc74b6cc1a1590df007e8f0ca1a272f37d5e40bba0ec7fabf5e4958b1c69d0c",
           "d9664f92e758c6b6e746177e83355fe533080bc7fc7839f4d8ac29c7b00c59b5"}
TRAIN_MANIFEST = "8dc78993a8968eee177ee0b71f798ee2d339947398f2013eccdf6815b91475f8"
WEIGHTS = "06ecb9b33574b72f63cde26725fa46d7abfac65a1f9af7a31a6927a97b2cf4b7"
REPLAY = "8c2fa8f6892f23d3c36a3d35a930711e69e86ccc8b4577d3d895635be3b1a825"
SUMMARY = "2b4dce2e172190b405309d9a2bfb6c82e78dc7a6632fdf4b03d768b529c83969"
LABEL = "h3_duration-96-base"
KEYS = set("history x frames hist pulls resources pairs exposure paths logp count rates load measured offered".split())
TIMING = {"engine_s", "actor_s", "wall_s"}


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def version(train, run):
    require(train["revision"] == TRAIN and digest(canonical(train["hashes"])) == TRAIN_MANIFEST
            and train["dll"] == run["dll"] == "9a84bd4bcb3fb0518a67.dll", "wrong H3 source or native library")
    require(train["argv"][1:] == ["study192", "learn", "--run", "h3_duration", "--seed", "192941",
            "--steps", "12", "--pairs", "2", "--updates", "1536", "--workers", "4",
            "--metered", "--context", "--extend"], "expected original H3 invocation without --scale")
    require(run["argv"][1:3] == ["study192", "validate"]
            and not any(a.startswith("--scale") for a in run["argv"]), "unexpected evaluation flag")
    for name, sha in train["hashes"].items():
        if name not in FILES and name != "run192.py":
            require(run["hashes"].get(name) == sha, f"changed H3 dependency {name}")
    require(run["hashes"]["run192.py"] in RUNNERS, "unknown command dispatcher")
    triple = tuple(run["hashes"].get(k) for k in FILES)
    for rev, expected in HASHES.items():
        if triple == expected:
            return rev
    raise ValueError("unrecognized H3 evaluator file hashes")


def git_proof():
    blobs = {}
    for rev, values in HASHES.items():
        for name, sha in zip(FILES, values):
            data = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob",
                                            f"{rev}:training/{name}"], cwd=ROOT)
            require(digest(data) == sha, f"unverified Git source {rev} {name}")
            blobs[rev, name] = data.splitlines(keepends=True)
    def changes(a, b, name):
        sm = difflib.SequenceMatcher(None, blobs[a, name], blobs[b, name], autojunk=False)
        return [(i, j, k, l) for op, i, j, k, l in sm.get_opcodes() if op != "equal"]
    # Half-open, zero-based line ranges. The old validator added atomic
    # snapshot admission + checkpoint identity checks *before* the scale flag.
    snapshot = changes(TRAIN, SNAP, FILES[-1])
    require(snapshot == [(28,29,28,29), (32,33,32,41), (34,35,42,46),
                         (64,64,75,76), (71,72,83,84)], "unrecognized snapshot changes")
    additions = {k:changes(SNAP, SCALE, k) for k in FILES}
    require(additions == {
        "agent192.py": [(181,181,181,182), (223,223,224,237)],
        "learn192.py": [(181,181,181,182), (183,183,184,185), (195,195,197,198)],
        "validate192.py": [(52,52,52,53)]}, "unrecognized scale diff")
    require(blobs[SCALE, FILES[0]][181].strip() == b"if getattr(model,'scale',False):d=rescale(d,mask)"
            and blobs[SCALE, FILES[2]][52].strip() == b"resp.scale='--scale' in meta['argv']",
            "scale is not optional")
    return dict(sha256={rev:dict(zip(FILES, shas)) for rev, shas in HASHES.items()},
                training=TRAIN, before_scale=SNAP, after_scale=SCALE,
                changed_lines_zero_based_half_open=dict(snapshot_validator=snapshot, scale_only=additions))


def identical_arrays(a, b):
    hashes = {}
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        require(len(x.files) == len(y.files) == len(KEYS) and set(x.files) == set(y.files) == KEYS,
                "missing, duplicate or unexpected NPZ keys")
        for k in sorted(KEYS):
            left, right = x[k], y[k]
            require(left.dtype.str == right.dtype.str and left.shape == right.shape
                    and left.dtype.kind in "iuf" and np.isfinite(left).all()
                    and left.tobytes() == right.tobytes(), f"NPZ bit mismatch {a.name} {k}")
            hashes[k] = [left.dtype.str, list(left.shape), digest(left.tobytes())]
    return digest(canonical(hashes))


def row_bytes(row):
    require(TIMING <= row.keys(), "missing evaluation timers")
    return canonical({k:v for k,v in row.items() if k not in TIMING})


def replay_proof(train):
    checkpoint = folder("h3_duration") / "w00096.pt"
    require(digest(checkpoint.read_bytes()) == WEIGHTS, "wrong H3 witness checkpoint SHA")
    paths = (folder("h3_dev_0_96"), folder("h3_compat_96"))
    launches = {}
    for p, rev in zip(paths, (SNAP, SCALE)):
        info = read(p / "run.json")
        require(version(train, info) == rev, f"wrong witness evaluator: {p.name}")
        args = info["argv"]
        require(args[3:] == ["--snapshot", "--run", p.name, "--first", "0", "--systems", "12",
                "--steps", "12", "--workers", args[args.index("--workers")+1],
                "--groups", "h3_duration:96:base"], "invalid replay command")
        require(read(p/"sources.json") == {LABEL:WEIGHTS}, "witness checkpoint SHA mismatch")
        summary = read(p/"summary.json")
        require(set(summary) == {"results", "wall"} and digest(canonical(summary["results"])) == SUMMARY,
                "witness summary mismatch")
        require({q.name for q in p.glob("*.npz")} == {f"{i}_{LABEL}_0.npz" for i in range(12)}
                and {q.name for q in p.glob("*.json") if q.stem.isdecimal()} ==
                {f"{i}.json" for i in range(12)}, "incomplete or extra witness systems")
        launches[p.name] = dict(recorded_head=info["revision"], file_version=rev,
                                run_sha256=digest((p/"run.json").read_bytes()))
    details = []
    for i in range(12):
        ledgers = [read(p/f"{i}.json") for p in paths]
        require(all(set(l) == {LABEL} and len(l[LABEL]) == 1 for l in ledgers), "wrong arm count")
        left, right = [l[LABEL][0] for l in ledgers]
        require(left["index"] == i and left["steps"] == 12 and left["split"] == "dev"
                and left["update"] is None and left["arm"] == 0 and row_bytes(left) == row_bytes(right),
                f"non-timing replay mismatch: system {i}")
        files = [p/f"{i}_{LABEL}_0.npz" for p in paths]
        arrays = identical_arrays(*files)
        # Reuse the independent inventory, natural drain and histogram checks.
        system([left], files[:1])
        details.append([digest(row_bytes(left)), arrays])
    require(digest(canonical(details)) == REPLAY, "changed witness records")
    return dict(checkpoint_sha256=WEIGHTS, launch=launches, systems=12, keys=sorted(KEYS),
                per_system_ledger_array_sha256=details, combined_sha256=REPLAY,
                results_sha256=SUMMARY, excluded_timers=sorted(TIMING | {"wall"}))


def proof(train):
    return dict(script_sha256=digest(Path(__file__).read_bytes()), git=git_proof(),
                replay=replay_proof(train), h3_scale=False)
