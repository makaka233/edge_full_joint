"""REBUILD174 project entry. No old agent imports, artifacts or warm starts."""
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import re
import subprocess
import uuid


def add_commands(commands):
    for cmd in ("joint174", "verify174", "evaluate174"):
        p = commands.add_parser(cmd)
        p.add_argument("--run", required=True)
        if cmd != "evaluate174":
            p.add_argument("--seed", type=int, default=174001)
            p.add_argument("--variant", choices=["F", "L", "S", "J"], default="F")
        if cmd == "joint174":
            p.add_argument("--updates", type=int, default=120)
            p.add_argument("--seconds", type=int, default=2400)
            p.add_argument("--resume", action="store_true")
        if cmd == "evaluate174":
            p.add_argument("--seeds", type=int, nargs="+", required=True)
            p.add_argument("--initial", action="store_true")
            p.add_argument("--audit", action="store_true")
            p.add_argument("--label", required=True)


def path_id(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
        raise ValueError("invalid run identifier")
    return name


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def sources(root):
    files = [*root.glob("agents/*174.py"), *root.glob("training/*174.py"),
             root/"training"/"deployment.py", root/"training"/"environment.py",
             root/"simulation"/"agentd_env.py", root/"simulation"/"agentd174_env.py"]
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(files)
            if p.name not in {"evaluate174.py", "diagnose174.py"}}


def save_checkpoint(root, learner, streams, rng, step, elapsed, meta):
    import torch
    directory = root / f"u{step:04d}_{uuid.uuid4().hex[:8]}"
    directory.mkdir()
    streams_state = streams.save(directory)
    torch.save(dict(learner=learner.state(), streams=streams_state, step=step, elapsed=elapsed,
                    numpy=rng.bit_generator.state, torch=torch.get_rng_state(),
                    meta=meta), directory/"state.pt")
    bundle = {p.name: digest(p) for p in sorted(directory.iterdir())}
    pointer = dict(folder=directory.name, files=bundle, step=step, utc=utc())
    publish(directory/"integrity.json", pointer)
    publish(root/"latest.json", pointer)
    return directory


def restore(root, learner, streams, rng, meta):
    import torch
    p = json.loads((root/"latest.json").read_text("utf8"))
    folder = root / path_id(p["folder"])
    for name, sha in p["files"].items():
        if Path(name).name != name or digest(folder/name) != sha:
            raise ValueError("damaged checkpoint")
    # Only local snapshots created by this run after the manifest check.
    data = torch.load(folder/"state.pt", weights_only=False, map_location="cpu")
    if data["meta"] != meta or p["step"] != data["step"]:
        raise ValueError("checkpoint metadata differs")
    learner.restore(data["learner"])
    if streams is not None:
        streams.restore(folder, data["streams"])
        torch.set_rng_state(data["torch"])
        rng.bit_generator.state = data["numpy"]
    return data["step"], data["elapsed"]


def snapshot_hash(learner, streams, rng):
    import torch
    import numpy as np
    h = hashlib.sha256()

    def add(v):
        if torch.is_tensor(v):
            h.update(v.detach().contiguous().numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(v.tobytes())
        elif isinstance(v, dict):
            for k, item in v.items():
                add(k)
                add(item)
        elif isinstance(v, (list, tuple)) or hasattr(v, "maxlen"):
            for item in v:
                add(item)
        else:
            h.update(repr(v).encode())
    add(learner.state())
    add([e.fingerprint() for e in streams.env])
    add(streams.count)
    add(streams.prev)
    add(rng.bit_generator.state)
    add(torch.get_rng_state())
    return h.hexdigest()


def cycle(learner, streams, rng, root, index, session, verify):
    import numpy as np
    from training.streams174 import measure
    start = perf_counter()
    lanes, pair, split, log = streams.collect(learner, rng, verify)
    stats, raw = measure(learner, lanes, pair)
    log.update(stats)
    log.update(learner.update(lanes, pair, split, rng))
    raw.update(values=np.array([t.low for lane in lanes for t in lane]),
               targets=np.array([t.target for lane in lanes for t in lane]))
    name = f"trace_{session}_{index:04d}.npz"
    with (root/name).open("xb") as fp:
        np.savez(fp, **raw)
    log.update(step=index, trace=name, seconds=perf_counter()-start, utc=utc(),
               session=session, fingerprints=[e.fingerprint() for e in streams.env])
    return log


def run(args):
    import numpy as np
    import torch
    from simulation.agentd174_env import OUTPUT, build_engine
    from training.learn174 import Learner
    from training.streams174 import Streams
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    base = Path(__file__).resolve().parents[1]
    root = OUTPUT / path_id(args.run)
    dll = build_engine()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=base).strip()
    evaluating = args.command == "evaluate174"
    verifying = args.command == "verify174"
    resuming = getattr(args, "resume", False)
    if resuming or evaluating:
        meta = json.loads((root/"run.json").read_text("utf8"))
        if meta["command"] != "joint174" or meta["dll"] != digest(dll) or meta["source"] != sources(base):
            raise ValueError("resume requires identical training sources, simulator and a genuine joint174 run")
        if resuming and (meta["seed"], meta["variant"]) != (args.seed, args.variant):
            raise ValueError("seed/variant mismatch")
    else:
        root.mkdir(parents=False, exist_ok=False)
        meta = dict(command=args.command, seed=args.seed, variant=args.variant, start=utc(),
                    source=sources(base), commit=revision, dll=digest(dll), torch=str(torch.__version__),
                    numpy=str(np.__version__), threads=1, settings=vars(args))
        publish(root/"run.json", meta)
    torch.manual_seed(meta["seed"])
    rng = np.random.default_rng(meta["seed"])
    learner = Learner(meta["variant"])
    if evaluating:
        from training.evaluate174 import evaluate
        where = root / path_id(args.label)
        where.mkdir(exist_ok=False)
        step = 0 if args.initial else restore(root, learner, None, None, meta)[0]
        publish(where/"evaluation.json", dict(step=step, seeds=args.seeds, commit=revision,
                                              audit=args.audit, started=utc()))
        result = evaluate(dll, learner, args.seeds, where, audit=args.audit)
        publish(where/"summary.json", result)
        print(result["mean_delay_s"], flush=True)
        return
    streams = Streams(dll, meta["seed"])
    session = uuid.uuid4().hex[:8]
    def emit(event):
        encoded = json.dumps(event, allow_nan=False)
        with (root/"updates.jsonl").open("a", encoding="utf8") as fh:
            fh.write(encoded+"\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(encoded, flush=True)
    try:
        n, previous = restore(root, learner, streams, rng, meta) if resuming else (0, 0.)
        if verifying:
            emit(cycle(learner, streams, rng, root, 1, session, True))
            save_checkpoint(root, learner, streams, rng, 1, 0., meta)
            reference = snapshot_hash(learner, streams, rng)
            one = cycle(learner, streams, rng, root, 2, session, True)
            expected = snapshot_hash(learner, streams, rng)
            restore(root, learner, streams, rng, meta)
            if snapshot_hash(learner, streams, rng) != reference:
                raise AssertionError("state reload mismatch")
            two = cycle(learner, streams, rng, root, 2, "repeat", True)
            if expected != snapshot_hash(learner, streams, rng):
                raise AssertionError("next optimizer step not deterministic")
            with np.load(root/one["trace"]) as a, np.load(root/two["trace"]) as b:
                if not all(np.array_equal(a[key], b[key]) for key in a.files):
                    raise AssertionError("next trace differs after restore")
            emit(one)
            emit(two)
            publish(root/"verified.json", dict(before=reference, after=expected,
                                                seconds=perf_counter()-start, utc=utc()))
            return
        # Wall budget applies to the entire run, including all resumed sessions.
        if args.updates < n or args.seconds <= 0:
            raise ValueError("invalid cumulative run budget")
        duration = 0.
        saved = n
        while n < args.updates:
            elapsed = previous + perf_counter()-start
            if elapsed+max(25., duration*1.25) > args.seconds or (root/"pause").exists():
                break
            n += 1
            event = cycle(learner, streams, rng, root, n, session, n == 1 or n % 20 == 0)
            duration = event["seconds"]
            if n == 1 or n % 5 == 0 or n == args.updates:
                save_checkpoint(root, learner, streams, rng, n, previous+perf_counter()-start, meta)
                saved = n
            event.update(total_seconds=previous+perf_counter()-start, saved=saved)
            emit(event)
        if saved != n:
            save_checkpoint(root, learner, streams, rng, n, previous+perf_counter()-start, meta)
        publish(root/f"end_{session}.json",
                dict(step=n, seconds=previous+perf_counter()-start, utc=utc(),
                     status="complete" if n == args.updates else "paused"))
    finally:
        streams.close()
