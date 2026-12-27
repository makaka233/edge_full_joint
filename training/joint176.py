"""REBUILD176 project entry. Independent latent policies, always initialized from scratch."""
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess
import uuid


def add_commands(commands):
    for cmd in ("joint176", "verify176", "evaluate176"):
        p = commands.add_parser(cmd)
        p.add_argument("--run", required=True)
        if cmd != "evaluate176":
            p.add_argument("--seed", type=int, default=176001)
            p.add_argument("--variant", choices=["F", "A"], default="F")
            p.add_argument("--size",type=int,default=16)
        if cmd == "joint176":
            p.add_argument("--updates", type=int, default=84)
            p.add_argument("--seconds", type=int, default=3500)
            p.add_argument("--resume", action="store_true")
        if cmd == "evaluate176":
            p.add_argument("--seeds", type=int, nargs="+", required=True)
            p.add_argument("--initial", action="store_true")
            p.add_argument("--audit", action="store_true")
            p.add_argument("--label", required=True)


from training.joint175 import (
    path_id,utc,digest,publish,save_checkpoint,restore,snapshot_hash,sources as shared_sources)


def sources(root):
    out = shared_sources(root)
    for folder in ("agents","training"):
        for path in (root/folder).glob("*176.py"):
            out[path.relative_to(root).as_posix()] = digest(path)
    return out


def cycle(learner, streams, rng, root, index, session, verify):
    import numpy as np
    from training.streams176 import measure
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
    from simulation.agentd175_env import OUTPUT as PREVIOUS, build_engine
    OUTPUT = PREVIOUS.parent / "REBUILD176"
    from training.learn176 import Learner
    from training.streams176 import Streams
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    base = Path(__file__).resolve().parents[1]
    root = OUTPUT / path_id(args.run)
    dll = build_engine(OUTPUT)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=base).strip()
    evaluating = args.command == "evaluate176"
    verifying = args.command == "verify176"
    resuming = getattr(args, "resume", False)
    if resuming or evaluating:
        meta = json.loads((root/"run.json").read_text("utf8"))
        if meta["command"] != "joint176" or meta["dll"] != digest(dll) or meta["source"] != sources(base):
            raise ValueError("resume requires identical training sources, simulator and a genuine joint176 run")
        if resuming and args.size!=meta["settings"]["size"]:
            raise ValueError("latent size mismatch")
        if resuming and (meta["seed"], meta["variant"]) != (args.seed, args.variant):
            raise ValueError("seed/variant mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        meta = dict(command=args.command, seed=args.seed, variant=args.variant, start=utc(),
                    source=sources(base), commit=revision, dll=digest(dll), torch=str(torch.__version__),
                    numpy=str(np.__version__), threads=1, settings=vars(args))
        publish(root/"run.json", meta)
    torch.manual_seed(meta["seed"])
    rng = np.random.default_rng(meta["seed"])
    learner = Learner(meta["variant"],meta["settings"]["size"])
    if not resuming and not evaluating:
        publish(root/"architecture.json", {k:sum(p.numel() for p in getattr(learner, k).parameters())
                                            for k in ("physics","policy","critic")})
    if evaluating:
        from training.evaluate176 import evaluate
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
        if resuming:
            publish(root/f"resume_{session}.json", dict(step=n, elapsed=previous, utc=utc()))
        while n < args.updates:
            elapsed = previous + perf_counter()-start
            if elapsed+max(30., duration*1.3) > args.seconds or (root/"pause").exists():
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
