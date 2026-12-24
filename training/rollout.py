"""Simulation boundary, conservation checks and paired evaluation."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import math
import numpy as np
import torch

from agents.deployment.actor import State
from agents.deployment.distribution import Action, sample
from training.environment import Environment
from training.learning import reward, AREA_LIMIT
from training.deployment_feedback import outcome, PERIODS


def unpack(x):
    return np.unpackbits(np.frombuffer(bytes.fromhex(x), dtype=np.uint8)).reshape(22, 32)


def advance(env, act, period, previous):
    raw = act.action.tobytes()
    before = env.resource_times()
    if period < PERIODS:
        env.validate_layout(act.action)
    if act.action.tobytes()!=raw:
        raise ArithmeticError("action changed before execution")
    done = env.step(act.action)
    if act.action.tobytes()!=raw:
        raise ArithmeticError("action changed during execution")
    u, f, a = env.report(), env.risk(), env.audit()
    if (done != u.done or a["marks"] != sum(a["counts"]) or a["marks"] != u.arrived
            or not math.isclose(sum(a["delay"]), u.delay, rel_tol=1e-8, abs_tol=1e-5)):
        raise ArithmeticError("request conservation failure")
    if (u.arrived != u.completed + u.pending or u.pending != f["pending"]
            or u.arrived < previous[0] or f["area"] < previous[1]
            or not math.isclose(u.area, f["area"], rel_tol=1e-8, abs_tol=1e-6)
            or (done and (u.pending or f["reason"] or period < PERIODS-1))
            or (period >= PERIODS and u.arrived != previous[0])):
        raise ArithmeticError("inconsistent counters or termination")
    if f["reason"] & 1:
        np.testing.assert_allclose(f["area"], 4436208000, rtol=1e-8)
    if f["reason"] & 2:
        np.testing.assert_allclose(f["high"], 3600, atol=1e-5)
    s = dict(report=asdict(u), risk=f, fingerprint=a["fingerprint"])
    times = env.resource_times() - before
    if not np.isfinite(times).all():
        raise ArithmeticError("invalid resource audit")
    for name, loads in (("cpu", times[:, :32]), ("links", times[:, 32:])):
        s[name] = dict(busiest=int(loads[0].argmax()), busy=float(loads[0].max()),
                       shared=float(loads[1].max()))
    if period < PERIODS:
        s.update(packed=np.packbits(act.action).tobytes().hex(), lp=act.logp)
        if not done and not f["reason"]:
            obs, valid = env.observe()
            s["service_area"] = (900*obs[7016:9064].reshape(-1,8).sum(0)).tolist()
            assert valid == min(24, (period+1)*8)
            np.testing.assert_array_equal(obs[6144:6848].reshape(22, 32), act.action)
            assert round(900*sum(obs[:2048])) == u.arrived-previous[0]
            np.testing.assert_allclose(900*sum(obs[7016:9064]), f["area"]-previous[1],
                                       rtol=1e-7, atol=.001)
    return s


def stamp(obs,valid,frame):
    return hashlib.sha256(frame.tobytes()+obs[:valid*256].tobytes()).hexdigest()


def pairing(steps):
    # Compare every same endpoint, including when the first lane failed earlier.
    frames,requests = {},{}
    for seed,trace in steps:
        for j,v in enumerate(trace):
            assert frames.setdefault((seed,j),v["stamp"])==v["stamp"]
            r = v["report"]
            evidence = (v["fingerprint"],r["arrived"])
            assert requests.setdefault((seed,r["time"]),evidence)==evidence


def summarize(seed,rep,steps,horizon):
    z = outcome(steps,horizon)
    return dict(seed=seed,rep=rep,status=z.status,failed=z.failure,arrivals=z.arrivals,
                area=z.area,delay=z.delay,pending=z.pending,reason=z.reason,
                peak_pending=max(s["report"]["pending"] for s in steps),
                seconds=steps[-1]["report"]["time"],
                sum_s=z.area/z.arrivals if z.arrivals else None,
                severe=bool(z.failure or z.area>=10*z.arrivals),steps=steps)


def progress_between(previous, current):
    """Paired diagnostics, never a training signal or online selection rule."""
    if [r["seed"] for r in previous] != [r["seed"] for r in current]:
        raise ValueError("mismatched development scenes")
    pairing([(r["seed"], r["steps"]) for r in previous+current])
    pairs = [(a, b) for a, b in zip(previous, current)
             if a["status"] == b["status"] == "window"]
    ordinary = [(a, b) for a, b in pairs if max(a["sum_s"], b["sum_s"]) < 1]
    def compare(rows):
        gains = [1000*(a["sum_s"]-b["sum_s"]) for a, b in rows]
        changes, moves = [], []
        for a, b in rows:
            for x, y in zip(a["steps"], b["steps"], strict=True):
                left, right = unpack(x["packed"]), unpack(y["packed"])
                flips = np.count_nonzero(left != right, axis=1)
                counts = np.abs(left.astype(int).sum(1)-right.astype(int).sum(1))
                changes.append(int(counts.sum()))
                moves.append(int((flips-counts).sum()//2))
        return dict(pairs=len(rows), faster=sum(g > 0 for g in gains),
                    median_gain_ms=float(np.median(gains)) if gains else None,
                    mean_count_change=float(np.mean(changes)) if changes else None,
                    mean_relocated=float(np.mean(moves)) if moves else None)
    return dict(full=compare(pairs), both_under_one=compare(ordinary),
                excluded=len(previous)-len(pairs))


def observe(env):
    obs, valid = env.observe()
    return State.read(obs, valid, env.resources())


def traffic_rates(before, after):
    """One physical decision interval, excluding any subsequent settlement call."""
    dt = after[0]-before[0]
    if not 0 < dt <= 7200.000001:
        raise ArithmeticError("invalid observed duration")
    dispatch, hops, shared = (y-x for x, y in zip(before[1:], after[1:]))
    if (not all(np.isfinite(a).all() for a in (dispatch, hops, shared))
            or min(dispatch.min(), hops.min()) < 0 or shared.min() < -1e-6
            or shared.max() > dt+1e-6):
        raise ArithmeticError("invalid traffic counters")
    return dispatch/dt, hops/dt, np.clip(shared/dt, 0, 1)


class Streams:
    """Independent episodes. Each risk stop ends its lane's episode immediately."""
    def __init__(self, dll, pool, cfg, reserve):
        self.dll, self.pool, self.reserve = dll, pool, reserve
        self.next_seed = cfg["train_start"]
        self.lanes = [None]*cfg["lanes"]
        self.clocks = torch.zeros(cfg["lanes"],4)

    def __enter__(self):
        try:
            for i in range(len(self.lanes)):
                self.reset(i)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for lane in self.lanes:
            if lane is not None:
                lane[0].__exit__(*exc)

    def reset(self, i):
        if self.lanes[i] is not None:
            self.lanes[i][0].__exit__(None, None, None)
            self.lanes[i] = None
        env = Environment(self.dll, self.next_seed, PERIODS, occupancy=True)
        self.clocks[i].zero_()
        self.lanes[i] = (env, self.next_seed, 0, (0, 0.))
        self.next_seed += 1

    def states(self):
        return [observe(lane[0]) for lane in self.lanes]

    def collect(self, model):
        keys = [[14801, seed, t] for _, seed, t, _ in self.lanes]
        # Privileged summaries from the previous report are critic-only.
        clock = self.clocks.clone()
        actions, decision = sample(model, self.states(), keys, clock)
        if decision.forecast is not None:
            prior = [lane[0].traffic_totals() for lane in self.lanes]
            decision.targets = []
        self.reserve(len(actions))
        jobs = [self.pool.submit(advance, env, action, t, before)
                for (env, _, t, before), action in zip(self.lanes, actions, strict=True)]
        # Do not destroy native handles while another thread is using them.
        wait(jobs)
        records = []
        for i, job in enumerate(jobs):
            env, seed, period, before = self.lanes[i]
            step = job.result()
            action = actions[i]
            np.testing.assert_array_equal(action.action,decision.matrix[i].numpy())
            if decision.forecast is not None:
                target = traffic_rates(prior[i], env.traffic_totals())
                if (target[0][action.action == 0] != 0).any():
                    raise ArithmeticError("dispatch outside executed layout")
                decision.targets.append(target)
            tails = 0
            for _ in range(3):
                if period != PERIODS-1 or step["report"]["done"] or step["risk"]["reason"]:
                    break
                self.reserve(1)
                tails += 1
                previous = (step["report"]["arrived"], step["risk"]["area"])
                step = advance(env, action, PERIODS, previous)
            r, f = step["report"], step["risk"]
            done = bool(r["done"] or f["reason"])
            if period == PERIODS-1 and not done:
                raise ArithmeticError("unsettled training episode")
            delta = f["area"]-before[1]
            records.append(dict(seed=seed, period=period+1, terminal=done, risk=bool(f["reason"]),
                                reason=f["reason"], settled=bool(r["done"]), pending=r["pending"],
                                arrivals=r["arrived"]-before[0], delta=delta,
                                reward=reward(delta, f["reason"]), copies=action.action.sum(1).tolist(),
                                packed=np.packbits(action.action).tobytes().hex(),
                                support=decision.available[i].tolist(),tail_calls=tails,
                                clock_before=clock[i].tolist(),
                                sha256=hashlib.sha256(action.action.tobytes()).hexdigest(),
                                logp=[float(v[i].detach()) for v in
                                      (decision.coverage, decision.quantity, decision.placement)]))
            if done:
                self.reset(i)
            else:
                self.clocks[i] = torch.tensor([math.log1p(r["pending"]),f["area"]/AREA_LIMIT,
                                               f["high"]/3600,(period+1)/PERIODS])
                self.lanes[i] = (env, seed, period+1, (r["arrived"], f["area"]))
        return decision, records


@torch.no_grad()
def rollout(dll, pool, model, seeds, horizon, stream, reserve):
    """Evaluate each scene once. Same external draws across evaluation points."""
    logs = [[] for _ in seeds]
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, s, PERIODS, occupancy=True)) for s in seeds]
        ids = list(range(len(seeds)))
        for j in range(horizon+(3 if horizon == PERIODS else 0)):
            if not ids:
                break
            stamps = {}
            if j < PERIODS:
                states = []
                for i in ids:
                    obs, valid = envs[i].observe()
                    frame = envs[i].resources()
                    if valid != min(j*8, 24):
                        raise ArithmeticError("history length mismatch")
                    stamps[i] = stamp(obs, valid, frame)
                    states.append(State.read(obs, valid, frame))
                actions, decision = sample(model, states, [[stream, seeds[i], j] for i in ids])
                if decision.forecast is not None:
                    before_shared = {i: envs[i].resource_times()[1] for i in ids}
            else:
                actions = [Action(unpack(logs[i][PERIODS-1]["packed"]), None) for i in ids]
                stamps = dict.fromkeys(ids, "tail")
            reserve(len(ids))
            jobs = []
            for i, action in zip(ids, actions, strict=True):
                last = logs[i][-1] if j else None
                previous = (last["report"]["arrived"], last["risk"]["area"]) if j else (0, 0.)
                jobs.append(pool.submit(advance, envs[i], action, j, previous))
            wait(jobs)
            for local, (i, action, job) in enumerate(zip(ids, actions, jobs, strict=True)):
                step = job.result()
                step["stamp"] = stamps[i]
                if j < PERIODS:
                    np.testing.assert_array_equal(action.action,decision.matrix[local].numpy())
                    step["domain"] = np.packbits(decision.domain[local].numpy()).tobytes().hex()
                    step["support"] = decision.available[local].tolist()
                    step["copies"] = action.action.sum(1).tolist()
                    if decision.forecast is not None:
                        duration = step["report"]["time"] - j*7200
                        measured = (envs[i].resource_times()[1]-before_shared[i])/duration
                        predicted = decision.forecast.shared[local].detach().numpy()
                        if not (np.isfinite(predicted).all() and np.isfinite(measured).all()):
                            raise ArithmeticError("nonfinite sharing diagnostic")
                        error = np.abs(measured-predicted)
                        step["peak_link"] = dict(predicted=int(predicted[32:].argmax()),
                                                 actual=int(measured[32:].argmax()),
                                                 shared=float(measured[32:].max()),
                                                 predicted_at_peak=float(predicted[32+measured[32:].argmax()]))
                        step["shared_mae"] = dict(cpu=float(error[:32].mean()), link=float(error[32:].mean()))
                logs[i].append(step)
            ids = [i for i in ids if not (logs[i][-1]["report"]["done"] or logs[i][-1]["risk"]["reason"])]
    return [summarize(s, 0, t, horizon) for s, t in zip(seeds, logs)]


def assess(initial,final,seeds):
    if [r["seed"] for r in initial]!=seeds or [r["seed"] for r in final]!=seeds:
        raise ValueError("incorrect acceptance seeds")
    pairing([(r["seed"],r["steps"]) for r in initial+final])
    def summary(rows):
        completed = [r for r in rows if r["status"]=="settled"]
        return dict(settled=len(completed),risk=sum(r["status"]=="risk" for r in rows),
                    interrupted=sum(r["status"]=="interrupted" for r in rows),
                    delay=sum(r["area"] for r in completed)/sum(r["arrivals"] for r in completed)
                    if len(completed)==8 else None)
    a,b = summary(initial),summary(final)
    pairs = [(x["delay"],y["delay"]) for x,y in zip(initial,final)
             if x["status"]==y["status"]=="settled"]
    wins = sum(y<x for x,y in pairs)
    worse = sum(y>1.1*x for x,y in pairs)
    gain = 1-b["delay"]/a["delay"] if len(pairs)==8 else None
    capacity = b["settled"]==8 and b["delay"]<1
    verdict = "interrupted" if b["interrupted"] else "failed" if not capacity else ("incomplete_pairs" if gain is None else
               ("passed" if gain>=.05 and wins>=6 and worse<=1 else "failed"))
    return dict(initial=a,final=b,pairs=len(pairs),faster=wins,worse10=worse,
                gain=gain,capacity=capacity,verdict=verdict)


def screen(rows):
    full = [r for r in rows if r["status"] in ("window","settled")]
    n = sum(r["arrivals"] for r in full)
    ordinary = [r for r in full if r["sum_s"]<1]
    return dict(episodes=len(rows),risk=sum(r["status"]=="risk" for r in rows),
                severe=sum(r["severe"] for r in rows),finished=len(full),
                weighted_s=sum(r["area"] for r in full)/n if n else None,
                under_one=len(ordinary),conditional_s=sum(r["area"] for r in ordinary)/
                sum(r["arrivals"] for r in ordinary) if ordinary else None,
                peak_pending=max(r["peak_pending"] for r in rows))


def block_rollout(dll, model, seeds, horizon, stream, *, frozen=False, workers=1):
    """One proposal per active lane and period; illegal proposals end the lane.

    The native environment always retains the 168-period physical definition.
    Shorter horizons are observation windows, not natural settlement. Decisions
    retain their graphs for the caller's update; this function never optimizes.
    Independent environments may advance concurrently; sampling and audits
    precede submission, and records retain their original lane order.
    """
    from agents.deployment.distribution import block_sample

    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= PERIODS:
        raise ValueError("block horizon must be between 1 and 168")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("block workers must be a positive integer")
    seeds = list(seeds)
    if not seeds:
        raise ValueError("block rollout requires at least one seed")
    need = model.need.detach().cpu().numpy() if isinstance(model.need, torch.Tensor) else np.asarray(model.need)
    if need.shape != (22, 2) or not np.isfinite(need).all() or (need < 0).any():
        raise ValueError("invalid stage resource requirements")
    decisions = []
    records = [dict(seed=int(seed), steps=[], decision_refs=[], proposal_packed=[],
                    status="window" if horizon < PERIODS else "interrupted",
                    area=0., arrivals=0, pending=0, seconds=0., cost=0.,
                    illegal_violation=0., calls=0, reason=0, terminal=False)
               for seed in seeds]
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, int(seed), PERIODS, occupancy=True)) for seed in seeds]
        # LIFO exit waits for every submitted job before releasing any handle,
        # including when another lane's worker or result audit raises.
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers, thread_name_prefix="block-rollout"))
        active = list(range(len(seeds)))
        last_actions = [None] * len(seeds)
        for period in range(horizon):
            if not active:
                break
            states = [observe(envs[i]) for i in active]
            keys = [[stream, int(seeds[i]), period] for i in active]
            actions, decision = block_sample(model, states, keys, frozen=frozen)
            if len(actions) != len(active):
                raise ArithmeticError("sampler returned the wrong number of proposals")
            d_index = len(decisions)
            decisions.append(decision)
            prepared = []
            for local, (i, action, state) in enumerate(zip(active, actions, states, strict=True)):
                row, env = records[i], envs[i]
                matrix = action.action
                if (matrix.shape != (22, 32) or matrix.dtype != np.uint8
                        or not matrix.flags.c_contiguous or (matrix > 1).any()):
                    raise ValueError("malformed block action")
                raw = matrix.tobytes()
                row["decision_refs"].append((d_index, local))
                row["proposal_packed"].append(np.packbits(matrix).tobytes().hex())
                quota = np.asarray(state.caps)
                if quota.shape != (32, 2) or not np.isfinite(quota).all() or (quota <= 0).any():
                    raise ValueError("invalid observed node quotas")
                use = matrix.astype(np.int64).T @ need
                violation = float((matrix.sum(1) == 0).sum() + np.maximum(use / quota - 1, 0).sum())
                before_audit = env.report()
                rejected = None
                try:
                    env.validate_layout(matrix)
                except RuntimeError as exc:
                    rejected = exc
                if matrix.tobytes() != raw or env.report() != before_audit:
                    raise ArithmeticError("legality audit changed the action or physical state")
                if rejected is not None:
                    if violation <= 0:
                        raise rejected
                    row.update(status="illegal", illegal_violation=violation, terminal=True)
                    continue
                if violation > 0:
                    raise ArithmeticError("native audit accepted a resource or coverage violation")
                prepared.append((i, action, raw))
            jobs = [pool.submit(advance, envs[i], action, period,
                                (records[i]["arrivals"], records[i]["area"]))
                    for i, action, _ in prepared]
            wait(jobs)
            following = []
            for (i, action, raw), job in zip(prepared, jobs, strict=True):
                row = records[i]
                step = job.result()
                if action.action.tobytes() != raw:
                    raise ArithmeticError("block action changed during execution")
                row["steps"].append(step)
                row["calls"] += 1
                last_actions[i] = action
                report, risk = step["report"], step["risk"]
                row.update(area=risk["area"], arrivals=report["arrived"], pending=report["pending"],
                           seconds=report["time"], reason=risk["reason"])
                if risk["reason"]:
                    row.update(status="risk", terminal=True)
                elif report["done"]:
                    row.update(status="settled", terminal=True)
                else:
                    following.append(i)
            active = following
        if horizon == PERIODS:
            for _ in range(3):
                if not active:
                    break
                prepared = [(i, last_actions[i], last_actions[i].action.tobytes()) for i in active]
                jobs = [pool.submit(advance, envs[i], action, PERIODS,
                                    (records[i]["arrivals"], records[i]["area"]))
                        for i, action, _ in prepared]
                wait(jobs)
                following = []
                for (i, action, raw), job in zip(prepared, jobs, strict=True):
                    row = records[i]
                    step = job.result()
                    if action.action.tobytes() != raw:
                        raise ArithmeticError("block tail action changed during execution")
                    row["steps"].append(step)
                    row["calls"] += 1
                    report, risk = step["report"], step["risk"]
                    row.update(area=risk["area"], arrivals=report["arrived"], pending=report["pending"],
                               seconds=report["time"], reason=risk["reason"])
                    if risk["reason"] or report["done"]:
                        row.update(status="risk" if risk["reason"] else "settled", terminal=True)
                    else:
                        following.append(i)
                active = following
        for row in records:
            if row["status"] == "illegal":
                row["cost"] = 2. + row["illegal_violation"]
            elif row["status"] == "risk":
                row["cost"] = 2. - min(row["seconds"] / (7200 * horizon), 1.)
            elif row["status"] == "interrupted":
                row["cost"] = None
            else:
                row["cost"] = row["area"] / AREA_LIMIT
    return decisions, records


def solver_rollout159(dll, pool, model, seeds, horizon, stream, reserve, time_limit=3., draw=0, progress=None):
    """Execute one solver action per period with persistent native queues.

    The engine always retains its 168-period arrival definition. Shorter runs
    are observation windows. Every visited action receives the same negative
    complete-episode cost as its reward (gamma=1); an unsettled suffix has return=None and
    must not be supplied to an optimizer. No terminal sample is filtered out.
    The caller owns pool; all submitted jobs finish before handles are closed.
    """
    from agents.deployment.distribution import solver_sample159

    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= PERIODS:
        raise ValueError("solver horizon must be between 1 and 168")
    if isinstance(draw, bool) or not isinstance(draw, (int, np.integer)) or draw < 0:
        raise ValueError("draw must be a nonnegative integer")
    if not callable(reserve) or not hasattr(pool, "submit"):
        raise ValueError("solver rollout requires a worker pool and reserve callback")
    seeds = list(seeds)
    if not seeds:
        raise ValueError("solver rollout requires at least one scenario")
    rows = [dict(seed=int(seed), draw=int(draw), horizon=horizon, steps=[], proposal_packed=[], transition_indices=[],
                 status="interrupted", terminal=False,
                 area=0., delay=0., arrivals=0, completed=0, pending=0, seconds=0.,
                 calls=0, solver_calls=0, history_decisions=0, reason=0, cost=None)
            for seed in seeds]
    transitions = []

    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, int(seed), PERIODS, occupancy=True)) for seed in seeds]
        last_actions = [None]*len(seeds)
        selected_proposals = []

        def advance_batch(prepared, engine_period):
            reserve(len(prepared))
            jobs = []
            try:
                for i, action, _ in prepared:
                    jobs.append(pool.submit(advance, envs[i], action, engine_period,
                                            (rows[i]["arrivals"], rows[i]["area"])))
            finally:
                if jobs:
                    wait(jobs)
            errors = [job.exception() for job in jobs if job.exception() is not None]
            if errors:
                for (i,action,original),job in zip(prepared,jobs,strict=True):
                    if job.exception() is None:
                        record(i,action,original,job.result(),engine_period)
                    else:
                        rows[i]['execution_error'] = repr(job.exception())
                if progress:
                    progress(dict(phase='engine_failure',rows=rows,error=repr(errors[0]),
                                  proposals=selected_proposals,complete=False))
                raise errors[0]
            return [job.result() for job in jobs]

        def record(i, action, original, step, recorded_period):
            if action.action.tobytes() != original:
                raise ArithmeticError("solver deployment changed during execution")
            row = rows[i]
            step["period"] = recorded_period
            row["steps"].append(step)
            row["calls"] += 1
            report, risk = step["report"], step["risk"]
            row.update(area=float(risk["area"]), delay=float(report["delay"]),
                       arrivals=int(report["arrived"]), completed=int(report["completed"]),
                       pending=int(report["pending"]), seconds=float(report["time"]),
                       reason=int(risk["reason"]))
            if risk["reason"]:
                row.update(status="risk", terminal=True)
            elif report["done"]:
                row.update(status="settled", terminal=True)
            return not row["terminal"]

        active = list(range(len(seeds)))
        for period in range(horizon):
            if not active:
                break
            states = [observe(envs[i]) for i in active]
            if any(state.valid != min(8*period, 24) for state in states):
                raise ArithmeticError("solver rollout history length mismatch")
            keys = [[stream, int(seeds[i]), period, int(draw)] for i in active]
            try:
                actions, decision = solver_sample159(model, states, keys, time_limit=time_limit, pool=pool)
            except BaseException as exc:
                for i in active:
                    rows[i]['termination_reason'] = 'solver_failure_no_action'
                if progress:
                    progress(dict(phase='solver_failure',rows=rows,error=repr(exc),
                                  evidence=getattr(exc,'solver_evidence',None),complete=False))
                raise
            if len(actions) != len(active):
                raise ArithmeticError("solver sampler returned the wrong number of actions")
            prepared = []
            for local, (i, action, state) in enumerate(zip(active, actions, states, strict=True)):
                row, env = rows[i], envs[i]
                matrix = action.action
                if (matrix.shape != (22, 32) or matrix.dtype != np.uint8 or not matrix.flags.c_contiguous
                        or matrix.flags.writeable or (matrix > 1).any()):
                    raise ValueError("malformed solver deployment")
                if not np.array_equal(matrix, decision["matrix"][local].detach().cpu().numpy()):
                    raise ArithmeticError("solver action differs from saved decision")
                raw_bytes, before = matrix.tobytes(), env.report()
                env.validate_layout(matrix)
                if matrix.tobytes() != raw_bytes or env.report() != before:
                    raise ArithmeticError("solver legality audit changed action or physical state")
                row["proposal_packed"].append(np.packbits(matrix).tobytes().hex())
                row["solver_calls"] += 1
                row["history_decisions"] += int(state.valid > 0)
                row["transition_indices"].append(len(transitions))
                transitions.append(dict(state=state, raw=decision["raw"][local].detach().clone(),
                                        old_mean=decision["means"][local].detach().clone(),
                                        old_logp=float(decision["logp"][local]),
                                        old_value=float(decision["value"][local]),
                                        seed=int(seeds[i]), episode=int(seeds[i]), period=period,
                                        **{"return": None}))
                prepared.append((i, action, raw_bytes))
                last_actions[i] = action
            selected_proposals = [dict(seed=seeds[i],raw=decision['raw'][j].cpu().tolist(),
                                              means=decision['means'][j].cpu().tolist(),solver=decision['metadata'][j],
                                              packed=rows[i]['proposal_packed'][-1])
                                         for j,i in enumerate(active)]
            if progress:
                progress(dict(phase='selected_before_execution',rows=rows,complete=False,proposals=selected_proposals))
            steps = advance_batch(prepared, period)
            following = []
            for local, ((i, action, original), step) in enumerate(zip(prepared, steps, strict=True)):
                step.update(solver=decision["metadata"][local],
                            raw=decision["raw"][local].detach().cpu().tolist(),
                            means=decision["means"][local].detach().cpu().tolist(),
                            old_logp=float(decision["logp"][local]),
                            old_value=float(decision["value"][local]),
                            history_valid=int(states[local].valid),
                            copies=action.action.sum(1).astype(int).tolist(),
                            packed=rows[i]["proposal_packed"][-1], latent_decision=True)
                if record(i, action, original, step, period):
                    if period == horizon-1 and horizon < PERIODS:
                        rows[i]['status'] = 'window'
                    following.append(i)
            active = following

            if progress:
                progress(dict(phase='period_completed',rows=rows,complete=False))

        if horizon == PERIODS:
            for tail in range(3):
                if not active:
                    break
                prepared = [(i, last_actions[i], last_actions[i].action.tobytes()) for i in active]
                steps = advance_batch(prepared, PERIODS)
                following = []
                for (i, action, original), step in zip(prepared, steps, strict=True):
                    step.update(latent_decision=False, held_from_period=PERIODS-1)
                    if record(i, action, original, step, PERIODS+tail):
                        following.append(i)
                active = following

                if progress:
                    progress(dict(phase='tail_completed',rows=rows,complete=False))

        for row in rows:
            if row["status"] == "risk":
                row["cost"] = 2.-min(row["seconds"]/(7200*horizon), 1.)
            elif row["status"] == "interrupted":
                row["cost"] = None
            else:
                if row["area"] < 0 or (row["arrivals"] == 0 and row["area"] != 0):
                    raise ArithmeticError("invalid solver rollout residence accounting")
                log_residence = math.log1p(row["area"]/max(row["arrivals"], 1))
                row["cost"] = log_residence/(1+log_residence)
            row["trainable"] = row["cost"] is not None
            row["return"] = None if row["cost"] is None else -row["cost"]
            row["sum_s"] = row["area"]/row["arrivals"] if row["arrivals"] else None
            row["severe"] = bool(row["status"] == "risk" or row["area"] >= 10*row["arrivals"])
            row["peak_pending"] = max(step["report"]["pending"] for step in row["steps"])
            for index in row["transition_indices"]:
                transitions[index]["return"] = row["return"]
        if progress:
            progress(dict(phase='rollout_completed',rows=rows,complete=True))
    return rows, transitions
