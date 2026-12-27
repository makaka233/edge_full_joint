"""Frozen-policy evaluation and blind paired physical interventions for REBUILD176.

Only the 168 main deployments and their settlement contribute to reported
delay. Audit arms are two-period counterfactuals; their areas are *not*
completed-cohort delays. Their probabilities condition on a common node order.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from math import fsum, isclose
from operator import index
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import hashlib
import json
import os

import numpy as np
import torch

from agents.rank176 import sample
from training.learn175 import AREA, batch, pack
from agents.legal174 import Legal
from simulation.agentd175_env import AgentDEnv
from training.diagnose174 import interventions, contrast

PERIODS = 168
AUDIT_STEPS = (40, 120)  # zero-based, decided independently of observed outcomes


def _rng(seed, t, stream):
    # Domain separate policy, blind layout, scoring order, and continuation.
    # No stream depends on completion order, model version, or another seed.
    return np.random.default_rng(np.random.SeedSequence([176, seed, t, stream]))


def _layout(x):
    return np.packbits(x, bitorder="little").tobytes().hex()


def _record(log, event, **fields):
    log.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")
    log.flush()


def _blind(obs, rng):
    """Uniform conditional set draws give an actor-independent audit anchor."""
    order = rng.permutation(32)
    legal = Legal(obs["nodes"], obs["stages"], order)
    x = np.zeros((22, 32), dtype=np.uint8)
    covered = 0
    for k, j in enumerate(order):
        masks, rows, valid = legal.candidates(k, covered)
        i = rng.choice(np.flatnonzero(valid))
        x[:, j] = rows[i]
        covered |= int(masks[i])
    return x


@torch.no_grad()
def layout_score(learner, state, obs, reference, x):
    """Substitute only the first latent draw and hold the other paths fixed.
    Return the path likelihood, its selector logit and its combined log mass
    for execution at index zero. This is conditional on the sampled order.
    """
    bank = reference.bundle
    legal = Legal(obs["nodes"],obs["stages"],bank.order)
    ids = bank.ids.copy()
    if x.shape!=(22,32) or not np.isin(x,(0,1)).all():
        raise ValueError("invalid audit layout")
    bits = (1 << np.arange(22)) @ x.astype(np.int64)
    covered = 0
    for k,j in enumerate(bank.order):
        masks,_,valid = legal.candidates(k,covered)
        i = int(np.searchsorted(masks,bits[j]))
        if i==len(masks) or masks[i]!=bits[j] or not valid[i]:
            raise ValueError("illegal audit layout")
        ids[k,0] = i
        covered |= int(masks[i])
    forced = SimpleNamespace(index=0,bundle=SimpleNamespace(order=bank.order,ids=ids))
    chosen = sample(learner.policy,state,obs,np.random.default_rng(0),forced)
    if not np.array_equal(chosen.x,x) or not np.array_equal(chosen.bundle.x[1:],bank.x[1:]):
        raise AssertionError("counterfactual changed an unrelated draw")
    return dict(proposal=float(chosen.bundle.logp[0]),selector=float(chosen.logits[0]),
                augmented=chosen.logp)


def _audit(env, learner, seed, t, state, obs, log):
    original = env.fingerprint()
    anchor = _blind(obs, _rng(seed, t, 1))
    arms = interventions(obs, anchor, _rng(seed, t, 2))
    reference = sample(learner.policy,state,obs,_rng(seed,t,3))
    labels = {k: _layout(x) for k, x in arms.items()}
    _record(log, "audit_plan", step=t, fingerprint=original,
            score_type="first latent draw with other proposals fixed",layouts=labels,
            order=reference.order.tolist(),others=[_layout(x) for x in reference.bundle.x[1:]])
    by_matrix = {}
    external = None
    horizon = {}
    # Extend only a preselected resource-equivalent identity pair. Do not
    # search for a large observed difference before choosing the two arms.
    extend = t + 8 < PERIODS and "swap" in arms
    continuation_stream = []
    for name, x in arms.items():
        key = labels[name]
        if key in by_matrix:
            continue
        scores = layout_score(learner, state, obs, reference, x)
        with closing(env.fork()) as child:
            if child.fingerprint() != original:
                raise RuntimeError("audit initial state mismatch")
            a = child.step(x)
            first = child.fingerprint()[0]
            next_obs = child.observe()
            next_state = pack(next_obs, a["feedback"], "F")
            # The same policy uniforms act on each branch's *own* next state.
            nxt = sample(learner.policy, next_state, next_obs,
                         _rng(seed, t, 4))
            b = child.step(nxt.x)
            stream = first, child.fingerprint()[0]
            if external is not None and stream != external:
                raise RuntimeError("external demand differs between interventions")
            external = stream
            item = dict(cost=float(a["cost"] + b["cost"]), **scores,
                        cost_first=float(a["cost"]), cost_second=float(b["cost"]),
                        pending_first=int(a["pending"]), pending_second=int(b["pending"]),
                        next_layout=_layout(nxt.x), demand=stream)
            if extend and key in (labels["base"], labels["swap"]):
                area, current = item["cost"], b
                history = {}
                exo = []
                for depth in range(2, 9):
                    obs_d = child.observe()
                    s = pack(obs_d, current["feedback"], "F")
                    if depth in (2, 4, 8):
                        value = AREA * float(learner.critic(batch([s]))[0])
                        history[depth] = dict(area=area, value=value, bootstrap=area+value)
                    if depth != 8:
                        action = sample(learner.policy, s, obs_d,
                                        _rng(seed, t, 10+depth))
                        current = child.step(action.x)
                        area += current["cost"]
                        exo.append(child.fingerprint()[0])
                if continuation_stream and continuation_stream != exo:
                    raise ArithmeticError("continuation demand differs")
                continuation_stream = exo
                horizon[key] = item["continuation"] = history
            _record(log, "audit_arm", step=t, name=name, **item)
            by_matrix[key] = item
    if env.fingerprint() != original:
        raise RuntimeError("audit mutated the evaluation environment")
    costs = {k: by_matrix[v]["cost"] for k, v in labels.items()}
    logp = {k: by_matrix[v]["selector"] for k, v in labels.items()}
    masses = {k:by_matrix[v]["augmented"] for k,v in labels.items()}
    props = {k:by_matrix[v]["proposal"] for k,v in labels.items()}
    gaps = {d: {k: horizon[labels["swap"]][d][k]-horizon[labels["base"]][d][k]
                for k in ("area", "value", "bootstrap")} for d in (2, 4, 8)} if extend else {}
    result = dict(step=t, extra_periods=2 * len(by_matrix) + 6 * len(horizon),
                  swap_vs_base_by_depth=gaps,
                  delta_cost={k: v - costs["base"] for k, v in costs.items()},
                  delta_proposal={k:v-props["base"] for k,v in props.items()},
                  delta_augmented={k:v-masses["base"] for k,v in masses.items()},
                  iabc_augmented=contrast(masses) if "cube111" in masses else None,
                  delta_selector={k: v - logp["base"] for k, v in logp.items()},
                  iabc_cost=contrast(costs) if "cube111" in costs else None,
                  iabc_selector=contrast(logp) if "cube111" in logp else None)
    _record(log, "audit_result", **result)
    return result


@torch.no_grad()
def _one(dll, learner, seed, log, audit):
    started = perf_counter()
    _record(log, "begin", seed=seed, variant=learner.variant, periods=PERIODS,
            audit_steps=list(AUDIT_STEPS) if audit else [], layout_encoding="row-major, little bit order")
    costs, audits = [], []
    previous = np.zeros(3296)
    peak = 0
    with closing(AgentDEnv(dll, seed, periods=PERIODS)) as env:
        for t in range(PERIODS):
            obs = env.observe()
            state = pack(obs, previous, "F")
            if audit and t in AUDIT_STEPS:
                audits.append(_audit(env, learner, seed, t, state, obs, log))
            path = sample(learner.policy, state, obs,
                          _rng(seed, t, 0))
            step = env.step(path.x)
            previous = step["feedback"]
            costs.append(float(step["cost"]))
            peak = max(peak, int(step["boundary_pending"]))
            _record(log, "step", step=t, layout=_layout(path.x), order=path.order.tolist(),
                    joint_path_logp=float(path.logp), chosen=path.index,
                    latent_layouts=[_layout(x) for x in path.bundle.x],
                    logits=path.logits.tolist(), latent_lp=path.bundle.logp.tolist(), cost=costs[-1], tail=float(step["tail"]),
                    boundary_pending=int(step["boundary_pending"]), pending=int(step["pending"]),
                    arrived=int(step["arrived"]), completed=int(step["completed"]),
                    elapsed_s=perf_counter() - started, fingerprint=env.fingerprint(),
                    feedback_sha256=hashlib.sha256(previous.tobytes()).hexdigest())
            if (t + 1) % 8 == 0:
                os.fsync(log.fileno())
    arrived = int(step["arrived"])  # cumulative original cohort, excludes background
    if not step["done"] or step["pending"] or step["completed"] != arrived or arrived <= 0:
        raise RuntimeError("unsettled evaluation cohort")
    area = fsum(costs)
    if not isclose(area, step["delay"], rel_tol=1.e-7, abs_tol=1.e-5):
        raise ArithmeticError("integrated area does not match settled delay")
    result = dict(seed=seed, arrived=arrived, cost=area, mean_delay_s=area / arrived,
                  peak_boundary_pending=peak, tail=float(step["tail"]), audits=audits,
                  elapsed_s=perf_counter() - started, evidence=Path(log.name).name)
    _record(log, "complete", **result)
    os.fsync(log.fileno())
    return result


def evaluate(dll, learner, seeds, output, audit=False):
    """Run frozen snapshots only. output is a unique model/checkpoint directory.

    Each seed owns an exclusive JSONL file; incomplete files stay available
    on failure. Caller sets torch's CPU threads and must not update the learner
    concurrently. Branches are serial inside each worker, never a nested pool.
    """
    if learner.variant != learner.policy.variant:
        raise ValueError("observation and actor variants must match")
    seeds = [index(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**64 for s in seeds):
        raise ValueError("expected distinct uint64 scenario seeds")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = [output / f"eval_{learner.variant}_{s}.jsonl" for s in seeds]
    for path in names:
        if path.exists():
            raise FileExistsError(path)
    start = perf_counter()
    with ExitStack() as stack:
        logs = [stack.enter_context(path.open("x", encoding="utf8")) for path in names]
        with ThreadPoolExecutor(max_workers=min(8, len(seeds))) as pool:
            jobs = [pool.submit(_one, dll, learner, s, log, audit)
                    for s, log in zip(seeds, logs)]
            results = [job.result() for job in jobs]
    total = sum(r["arrived"] for r in results)
    area = fsum(r["cost"] for r in results)
    return dict(variant=learner.variant, results=results, cost=area, total_arrived=total,
                mean_delay_s=area / total, elapsed_s=perf_counter() - start,
                extra_periods=sum(a["extra_periods"] for r in results for a in r["audits"]))
