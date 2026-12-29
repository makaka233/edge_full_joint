"""Exact frozen H8 prefix diagnostics. See research/REBUILD192/LATEROW.md."""
import argparse
import json
import math
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.special import logsumexp
import torch

from research.REBUILD192 import balanced_audit as audit, compatibility as compat
from research.REBUILD192.paired_runs import digest, folder, read, require
from simulation.catalog192 import BUS, draw, provision
from simulation.world192 import STEP
from training import stagebalance192 as h8
from training.run192 import start, write
from training.weighttest192 import probabilities

NAMES = ("static", "counts", "empty_wire", "covered_cpu", "covered_wire")
BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1
WINDOW_SHA = "35718213dae46f18fa0651c8e7affe5890fe126c374ed6094168430673f36988"


def decompose(values):
    """All subsets. The value at the empty set is the support-count term."""
    result = {"support": float(values[0])}
    for i, name in enumerate(NAMES):
        result[name] = math.fsum((values[j+(1 << i)]-values[j])/(5*math.comb(4, j.bit_count()))
                                 for j in range(32) if not j & (1 << i))
    np.testing.assert_allclose(math.fsum(result.values()), values[-1], rtol=1.e-10, atol=1.e-8)
    return result


def masses(b, terms, mask, entered):
    """Compute H8 row logits for 32 coalitions. Full scores still determine within-row odds."""
    cpu = terms[:, :, [3, 5, 7, 9]].sum(-1)
    wire = terms[:, :, [4, 6, 8, 10]].sum(-1)
    seen = entered[:, None]
    parts = np.stack([b, terms[:, :, :3].sum(-1), wire*~seen, cpu*seen, wire*seen])
    full = b+terms.sum(-1)
    logits = (BITS @ parts.reshape(5, -1)).reshape(32, *mask.shape)
    logits[:, ~mask] = -np.inf
    return logsumexp(logits, axis=2), full


def row_at_prefix(stage, mask, mass, full, actual):
    sizes = mask.sum(1)
    nodes = np.flatnonzero(mask[stage])
    live = np.flatnonzero(sizes)
    require(len(nodes) and np.isfinite(mass[:, live]).all(), "unreachable uncovered row")
    other = live[live != stage]
    lp = mass[:, stage]-logsumexp(mass[:, live], axis=1)
    conditional = full[stage, nodes]-logsumexp(full[stage, nodes])
    np.testing.assert_allclose(lp[-1]+conditional, actual[stage, nodes], rtol=0., atol=1.e-7)
    averaged = mass[-1, live]-np.log(sizes[live])
    mean_lp = mass[-1, stage]-np.log(sizes[stage])-logsumexp(averaged)
    odds, attribution = None, None
    if len(other):
        values = mass[:, stage]-logsumexp(mass[:, other], axis=1)
        odds, attribution = float(values[-1]), decompose(values)
    return dict(support=len(nodes), live=live, sizes=sizes[live], logmass=mass[-1, live],
                logp=lp[-1], probability=np.exp(lp[-1]), nodes=nodes,
                conditional_logp=conditional, conditional=np.exp(conditional), log_odds=odds,
                components=attribution, support_averaged_logp=mean_lp, no_response_logp=lp[3],
                omit_logp={k: lp[31-(1 << j)] for j, k in enumerate(NAMES)})


@torch.no_grad()
def profiles(trace, actor, stages):
    m, n = trace.x.shape
    b, c = (v.numpy()[:-1] for v in actor(trace.z))
    b = b.reshape(m, n)
    first = {i: int(np.flatnonzero(trace.ids//n == i)[0]) for i in stages}
    records = {i: [] for i in stages}
    _, replay = trace.replay(actor)
    for t in range(max(first.values(), default=-1)+1):
        mask = trace.mask[t, :-1].reshape(m, n)
        require(not trace.mask[t, -1], "STOP before full coverage")
        counts = np.bincount(trace.ids[:t]//n, minlength=m)
        d = trace.dynamic[t, :-1].reshape(m, n, 11)
        np.testing.assert_allclose(d[:, :, 0][mask], np.broadcast_to(np.log1p(counts[:, None]), mask.shape)[mask],
                                   rtol=1.e-12, atol=1.e-13)
        mass, full = masses(b, d*c.reshape(m, n, 11), mask, counts > 0)
        actual = replay[t, :-1].numpy().reshape(m, n)
        np.testing.assert_allclose(mass[-1]-logsumexp(mass[-1]), logsumexp(actual, axis=1),
                                   rtol=0., atol=1.e-7)
        for i in stages:
            if t <= first[i]:
                records[i].append(dict(prefix=t, chosen=int(trace.ids[t]),
                                       **row_at_prefix(i, mask, mass, full, actual)))
    return records


def attribution(records):
    free = [p["components"] for p in records if p["components"] is not None]
    return dict(prefixes=len(records), competing=len(free),
                mean_components={k: np.mean([d[k] for d in free]) for k in free[0]} if free else None,
                mean_p=np.mean([p["probability"] for p in records]),
                mean_logp=np.mean([p["logp"] for p in records]),
                mean_no_response_logp=np.mean([p["no_response_logp"] for p in records]),
                mean_support_averaged_logp=np.mean([p["support_averaged_logp"] for p in records]),
                first_support=records[0]["support"], at_choice_support=records[-1]["support"])


def diagnose(ep, s, caps, actor):
    a = ep.tape
    t = int(np.flatnonzero(a["frames"][:, 4] > 10000)[0]//STEP)
    trace = ep.traces[t]
    n = s.n
    area = a["exposure"][t]
    node = int(np.argmax(area[:n]))
    work = trace.x*s.work*a["rates"][t].sum(0)[BUS, None]/trace.x.sum(1, keepdims=True)
    np.testing.assert_allclose(work.sum(0)/caps[STEP*t, :n], trace.load[:n], rtol=1.e-10, atol=1.e-12)
    stages = [int(x) for x in np.flatnonzero(trace.x[:, node])]
    paths = profiles(trace, actor, stages)
    parts = {}
    total = float(work[:, node].sum())
    for i in stages:
        p = paths[i]
        parts[i] = dict(stage=i, business=int(BUS[i]), sites=np.flatnonzero(trace.x[i]),
                        work=work[i, node], share=work[i, node]/total if total > 0 else None,
                        first_1based=len(p), first_node=p[-1]["chosen"] % n, **attribution(p))
    channels = dict(cpu=area[:n].sum(), wire=area[n:-33].sum(), radio=area[-33:-1].sum(), startup=area[-1])
    return dict(step=t, cold=t == 0, copies=int(trace.x.sum()), node=node,
                dominant=max(channels, key=channels.get), max_resource=int(area.argmax()),
                fractions={k: v/area.sum() for k, v in channels.items()}, node_fraction=area[node]/area.sum(),
                peak_load_node=int(a["measured"][t, :n].argmax()), measured=a["measured"][t, node],
                predicted=trace.load[node], dominant_stage=int(work[:, node].argmax()) if total > 0 else None,
                stages=parts), paths


def check_tape(got, saved):
    require(got.keys() == saved.keys(), "wrong tape fields")
    for k in got:
        a, b = np.asarray(got[k]), saved[k]
        require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                "archive drift "+k)


@torch.no_grad()
def replay(row):
    u, i, arm = (row[k] for k in ("update", "index", "arm"))
    model, weight = h8.frozen(audit.H8, u-1)
    s = provision(draw("fit", i))
    stream = s.exogenous(STEP*row["steps"])
    ep = h8.run(s, stream, *model, u, arm, argparse.Namespace(seed=row["seed"], steps=row["steps"]))
    native = json.loads(json.dumps(ep.row, allow_nan=False, default=lambda x: x.tolist()))
    require(compat.row_bytes(native) == compat.row_bytes(row), "different ledger")
    path = folder(audit.H8)/f"e{u:05d}_{i}_{arm}.npz"
    # H8 shares H7's logged opening schema.
    saved = audit.prior.tape(path, audit.H7, row)
    check_tape(ep.tape, saved)
    audit.history.market_check(saved, row, model[3])
    error = probabilities(model[0], ep.traces)
    doc, paths = diagnose(ep, s, stream[1], model[0])
    doc.update(update=u, index=i, arm=arm, weight_sha=weight, archive_sha=digest(path.read_bytes()),
               requests=row["requests"], total=row["total"], delay=row["delay"], peak=row["backlog"],
               decisions=len(ep.tape["paths"]), max_error=error)
    return doc, paths


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--first", type=int, default=513)
    cli.add_argument("--through", type=int, default=752)
    cli.add_argument("--workers", type=int, default=1, choices=(1,))
    args = cli.parse_args(argv)
    require(1 <= args.first <= args.through <= audit.BUDGET, "invalid window")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    meta, locked, anchor, proof = audit.sources()
    source = folder(audit.H8)
    prefix = audit.field.prefix(source, args.through)
    window = prefix["episodes"][4*(args.first-1):]
    cases = [r for r in window if r["backlog"] > 10000]
    if (args.first, args.through) == (513, 752):
        with (source/"episodes.jsonl").open("rb") as f:
            lines = [f.readline() for _ in range(4*752)]
        require(digest(b"".join(lines[4*512:])) == WINDOW_SHA and len(cases) == 9, "H8 window drift")
    out = start(args)
    cfg = read(out/"run.json")
    version = audit.prior.version(meta, locked, audit.H8, cfg)
    audit.check_version(version, cfg["hashes"], anchor)
    require(cfg["argv"][1:3] == ["study192", "laterow"] and "laterow" in version["added_commands"],
            "use registered command")
    write(out/"inputs.json", dict(first=args.first, through=args.through, protocol=digest(
          Path(audit.__file__).with_name("LATEROW.md").read_bytes()), source=proof, version=version,
          prefix=prefix["info"], cases=cases, episodes=len(window)))
    results = []
    for row in cases:
        label = f"{row['update']}_{row['index']}_{row['arm']}.json"
        try:
            doc, paths = replay(row)
            write(out/label, dict(case=doc, profiles=paths))
            results.append(dict(**doc, file=label, sha=digest((out/label).read_bytes())))
            print(label, doc["dominant"], doc["dominant_stage"], "elapsed",
                  round(time.perf_counter()-tick, 1), flush=True)
        except Exception as exc:
            write(out/"error.json", dict(file=label, error=repr(exc)))
            raise
    write(out/"summary.json", dict(episodes=len(window), severe=len(cases), deployments=12*len(cases),
          by_cost={k: [r["file"] for r in results if r["dominant"] == k]
                   for k in ("cpu", "wire", "radio", "startup")}, cases=results,
          inputs_sha=digest((out/"inputs.json").read_bytes()), seconds=time.perf_counter()-tick))
