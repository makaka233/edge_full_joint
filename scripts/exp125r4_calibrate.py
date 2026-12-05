"""Sealed 78-GS physical calibration. No training entry point in this module."""
import argparse
from copy import deepcopy
from pathlib import Path
import time
import traceback

import cloudpickle
import numpy as np
import torch

from scripts import exp124_train as engine
from scripts import exp125_train as joint
from scripts.exp124_diagnostics import _pressure, _selected_result
from edge_joint.core_deployment import CoordinatedPlacementPolicy
from edge_joint.core_value import deployment_capacity_features

ROOT = Path("runs/results/EXP125R4")
OLD = Path("runs/results/EXP124")
DOC = Path("research/EXP125R4/PROTOCOL.md")
PERIODS = (9, 85, 129)
HORIZONS = (1, 4, 12)
BASE = "6db1707c889977f219b0dcb4d081114d2b7198e1"


def snapshot(period):
    return OLD / "diagnostic_snapshots" / f"eval.test.C.20320111.gs336.p{period}.pt"


def load(period):
    path = snapshot(period)
    identity = engine.read(path.with_suffix(".json"))
    assert engine.sha(path) == identity["snapshot_sha256"]
    stored = torch.load(path, map_location="cpu", weights_only=False)
    assert stored["period"] == period
    assert engine.sha(stored["source_checkpoint"]) == stored["checkpoint_sha256"] == identity["checkpoint_sha256"]
    saved = cloudpickle.loads(stored["physical"])
    s = saved["state"]
    assert s["sim"].scheduler is None and s["sim"]._system_agent is None
    assert engine.fingerprints.physical_fingerprint(s["e"], s["sim"], {}) == saved["fingerprint"]
    learner = engine.Learners(stored["learning"]["seed"], "C")
    # Restore the archived scheduler, T and RNG only. The legacy D does not
    # sample or decode any candidate in this experiment.
    learner.restore(stored["learning"])
    engine.restore_random(saved["rng"])
    return s, learner, saved["fingerprint"]


def predecision(s):
    s["e"].w.t = (s["period"] - 1) * 24
    s["e"].old = s["sim"].deployment.copy()
    s["sim"].refresh_pressure()
    return joint.state_at(s)


def candidate(period, actor):
    s, learner, fingerprint = load(period)
    state = predecision(s)
    old = s["sim"].deployment.copy()
    with torch.no_grad():
        draw = actor.sample(state, np.random.default_rng(12540000 + period), deterministic=False)
        layout = actor.decode(draw, state, time_limit=30.)
        matrix = layout.matrix
        e = s["e"]
        assert matrix.shape == (28,32) and matrix.any(1).all()
        assert np.all(matrix.T @ e.spec <= e.capacity + 1e-8)
        q = learner.value.q_values(state, matrix)
        def account(x):
            used = x.T @ e.spec
            holding = e.cost["holding_weight"] * (used/e.capacity).sum()/e.N * e.cost["resource_normalizer"]
            return dict(matrix=x, copies=int(x.sum()), holding=holding, used=used,
                        cpu_bounds=np.expm1(deployment_capacity_features(state,x).numpy()[:2]))
        return dict(period=period, snapshot_sha256=engine.sha(snapshot(period)), fingerprint=fingerprint,
            seed=12540000+period, decoder=actor.decoder_version, legacy_q=list(q),
            S_sha256=learner.hashes()["S"], old=account(old), candidate=account(matrix),
            changed_bits=int((matrix!=old).sum()), initial_pressure=_pressure(s["sim"]),
            requests_per_second=float(e.w.node_demand().sum()),
            pending_requests=int(s["sim"].active_requests))


def seal():
    if (ROOT/"protocol.json").exists():
        raise FileExistsError("The preregistered attempt already exists")
    actor = CoordinatedPlacementPolicy(engine.stable_seed(joint.NAMESPACE,20320111,"D"))
    records = {}
    for p in PERIODS:
        try:
            records[str(p)] = candidate(p,actor)
        except Exception:
            records[str(p)] = dict(period=p, failure=traceback.format_exc())
    doc = dict(experiment="EXP125R4", base=BASE, document_sha256=engine.sha(DOC),
               hard_cap_gs=78, job_caps={f"p{p}.{a}":13 for p in PERIODS for a in ("KEEP","REDEPLOY")},
               D_sha256=engine.tensor_hash(actor.state_dict()), candidates=records)
    engine.write(ROOT/"protocol.json", doc)
    seal_execution()
    print(f"Sealed {sum(r.get('changed_bits',0)>0 for r in records.values())} nontrivial candidates.",flush=True)


def seal_execution():
    assert not (ROOT/"physical_budget.json").exists()
    target = ROOT/"execution_seal.json"
    if target.exists():
        old = ROOT/f"execution_seal_preflight.{engine.sha(target)[:12]}.json"
        assert not old.exists()
        target.rename(old)
    sources = [Path(__file__), DOC, Path(joint.__file__), Path(engine.__file__)]
    sources += list(Path("edge_d/_engine").rglob("*.py"))
    sources += list(Path("edge_joint").glob("*.py"))
    engine.write(target,dict(protocol_sha256=engine.sha(ROOT/"protocol.json"),
        files={p.as_posix():engine.sha(p) for p in sources}))


def finite_summary(s, start, n, pressures):
    result = _selected_result(s,start,start+n-1)
    rows = result["rows"]
    completed = [d for row in rows for d in row["completed_delays"]]
    penalized = [d for row in rows for d in row["penalized_delays"]]
    return dict(reward=sum(r["reward_raw"] for r in rows),
        discounted_reward=sum(engine.GAMMA**i*r["reward_raw"] for i,r in enumerate(rows)),
        e2e=float(np.mean(completed)) if completed else None,
        penalty_e2e=float(np.mean(penalized)) if penalized else None,
        p95=float(np.percentile(penalized,95)) if penalized else None,
        p99=float(np.percentile(penalized,99)) if penalized else None,
        censored=sum(r["censored"] for r in rows), holding=sum(r["holding_cost"] for r in rows),
        switch=sum(r["switch_cost"] for r in rows), pressure=pressures[n-1],
        offered_requests=sum(r["requests"] for r in rows))


def branch(job, record, action):
    p = record["period"]
    assert engine.sha(snapshot(p)) == record["snapshot_sha256"]
    s, learner, fingerprint = load(p)
    assert fingerprint == record["fingerprint"] and learner.hashes()["S"] == record["S_sha256"]
    before_policy = (learner.hashes(), learner.s.version, learner.s.updates)
    matrix = np.asarray(record["candidate"]["matrix"],dtype=bool)
    pressures, trace = [], []
    old = np.asarray(record["old"]["matrix"], dtype=bool)
    assert np.array_equal(s["sim"].deployment,old)
    tick = time.perf_counter()
    for offset in range(13):
        state = predecision(s)
        prepared = dict(candidate=matrix, state=state, action=action if offset==0 else 0,
            probability=1., epsilon=0., q=record["legacy_q"], latent=torch.empty(0),
            mean=[], logp=0., baseline=0., D_version=-1, S_version=learner.s.version,
            T_version=learner.value.updates, solve_seconds=0., demand=s["e"].w.node_demand().copy())
        row = engine.physical_step(s,learner,prepared,job,False)
        pressures.append(_pressure(s["sim"]))
        trace.append(row["trace_sha256"])
        assert np.array_equal(s["sim"].deployment,matrix if action else old)
    assert (learner.hashes(), learner.s.version, learner.s.updates) == before_policy
    result = _selected_result(s,p,p+11)
    assert not result["true_terminal"]
    out = dict(job=job, physical_GS=13, seconds=time.perf_counter()-tick,
               fingerprints=fingerprint, trace=trace, request_identity=result["request_identity"],
               rows=result["rows"], ledger=result["ledger"], initial_pressure=record["initial_pressure"],
               pressures=pressures, horizons={str(n):finite_summary(s,p,n,pressures) for n in HORIZONS})
    engine.write(ROOT/"jobs"/(job+".json"), out)
    return out


def contrasts(left, right):
    assert left["trace"] == right["trace"] and left["request_identity"] == right["request_identity"]
    return {str(n):{k:(v-left["horizons"][str(n)][k]) for k,v in right["horizons"][str(n)].items()
                    if isinstance(v,(int,float)) and left["horizons"][str(n)][k] is not None}
            for n in HORIZONS}


def run():
    engine.verify_execution()
    if (ROOT/"physical_budget.json").exists():
        raise FileExistsError("Refusing to retry previously attempted physical work")
    protocol = engine.read(ROOT/"protocol.json")
    outcomes = {}
    for p in PERIODS:
        row = protocol["candidates"][str(p)]
        if not row.get("changed_bits"):
            outcomes[str(p)] = dict(valid=False, reason=row.get("failure","identical layout"))
            continue
        try:
            keep = branch(f"p{p}.KEEP",row,0)
            deploy = branch(f"p{p}.REDEPLOY",row,1)
            outcomes[str(p)] = dict(valid=True, difference=contrasts(keep,deploy),
                legacy_q_difference=row["legacy_q"][1]-row["legacy_q"][0])
            print(f"Completed pair {p}: {keep['seconds'] + deploy['seconds']:.1f}s",flush=True)
        except Exception:
            outcomes[str(p)] = dict(valid=False, reason=traceback.format_exc())
        engine.write(ROOT/"calibration_progress.json",outcomes)
    budget = engine.read(ROOT/"physical_budget.json") if (ROOT/"physical_budget.json").exists() else {}
    complete = len(outcomes)==3 and all(r["valid"] for r in outcomes.values())
    engine.write(ROOT/"calibration.json",dict(passed=complete, outcomes=outcomes,budget=budget))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("seal","seal-execution","run"))
    args=parser.parse_args()
    engine.ROOT=ROOT
    engine.configure()
    with engine.worker_lock():
        engine.write_guard()
        if args.phase=="seal":
            seal()
        elif args.phase=="seal-execution":
            seal_execution()
        else:
            run()
