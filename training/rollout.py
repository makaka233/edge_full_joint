"""Simulation boundary, conservation checks and paired evaluation."""
from concurrent.futures import wait
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import math
import numpy as np
import torch

from agents.deployment.actor import State
from agents.deployment.distribution import Action, generate
from training.environment import Environment
from training.learning import feedback, AREA_LIMIT
from training.deployment_feedback import outcome, PERIODS


def unpack(x):
    return np.unpackbits(np.frombuffer(bytes.fromhex(x), dtype=np.uint8)).reshape(22, 32)


def advance(env, act, period, previous):
    original = act.action.tobytes()
    if period < PERIODS and original != act.original:
        raise ArithmeticError("matrix changed before step")
    before = env.resource_times()
    if period < PERIODS:
        env.validate_layout(act.action)
    if act.action.tobytes()!=original:
        raise ArithmeticError("validation changed matrix")
    done = env.step(act.action)
    if act.action.tobytes()!=original:
        raise ArithmeticError("action modified across engine boundary")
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
        np.testing.assert_allclose(f["area"], AREA_LIMIT, rtol=1e-8)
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
        s.update(packed=np.packbits(act.action).tobytes().hex(), action_sha256=hashlib.sha256(original).hexdigest())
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


class Streams:
    """Independent episodes. Each risk stop ends its lane's episode immediately."""
    def __init__(self, dll, pool, cfg, reserve):
        self.dll, self.pool, self.reserve = dll, pool, reserve
        self.next_seed = cfg["train_start"]
        self.lanes = [None]*cfg["lanes"]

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
        self.lanes[i] = (env, self.next_seed, 0, (0, 0.))
        self.next_seed += 1

    def states(self):
        return [observe(lane[0]) for lane in self.lanes]

    def context(self):
        # Only counters already available at this boundary, never the outcome.
        rows = []
        for env, _, t, _ in self.lanes:
            f = env.risk()
            rows.append([math.log1p(f["pending"]), f["high"]/3600,
                         f["area"]/AREA_LIMIT, t/PERIODS])
        return torch.tensor(rows,dtype=torch.float32)

    def collect(self, model):
        keys = [[14801, seed, t] for _, seed, t, _ in self.lanes]
        states = self.states()
        clock = self.context()
        actions, decision = generate(model, states, keys, clock)
        prior = [(lane[0].report(),lane[0].resource_times()[1]) for lane in self.lanes]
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
            digest = hashlib.sha256(decision.matrix[i].numpy().tobytes()).hexdigest()
            if digest != step["action_sha256"]:
                raise ArithmeticError("actor and executed graph differ")
            elapsed = step["report"]["time"] - prior[i][0].time
            if elapsed <= 0:
                raise ArithmeticError("nonpositive physical interval")
            shared = (env.resource_times()[1]-prior[i][1])/elapsed
            if not np.isfinite(shared).all() or shared.min() < -1e-6 or shared.max() > 1+1e-6:
                raise ArithmeticError("invalid sharing label")
            for _ in range(3):
                if period != PERIODS-1 or step["report"]["done"] or step["risk"]["reason"]:
                    break
                self.reserve(1)
                previous = (step["report"]["arrived"], step["risk"]["area"])
                step = advance(env, action, PERIODS, previous)
            r, f = step["report"], step["risk"]
            done = bool(r["done"] or f["reason"])
            if period == PERIODS-1 and not done:
                raise ArithmeticError("unsettled training episode")
            delta = f["area"]-before[1]
            costs = feedback(delta, f['area'], period+1, f['reason'])
            records.append(dict(seed=seed, period=period+1, terminal=done, risk=bool(f["reason"]),
                                pending_before=prior[i][0].pending, reason=f["reason"],
                                high_seconds_before=float(clock[i,1])*3600,
                                predicted_risk=float(decision.values[i,0,1].detach().sigmoid()),
                                settled=bool(r["done"]), pending=r["pending"],
                                arrivals=r["arrived"]-before[0], delta=delta,
                                costs=costs, reward=-sum(costs), action_sha256=digest, copies=action.action.sum(1).tolist(),
                                packed=np.packbits(action.action).tobytes().hex(),
                                shared=shared.tolist(),
                                available=decision.available[i].sum(1).tolist()))
            if done:
                self.reset(i)
            else:
                self.lanes[i] = (env, seed, period+1, (r["arrived"], f["area"]))
        return decision, records


@torch.no_grad()
def rollout(dll, pool, model, seeds, horizon, stream, reserve, *, stochastic=False):
    """Evaluate each scene once. Fixed decoder unless explicitly running the paired exploration check."""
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
                keys = [[stream, seeds[i], j] for i in ids] if stochastic else None
                actions, decision = generate(model, states, keys)
            else:
                actions = [Action(unpack(logs[i][PERIODS-1]["packed"]),None) for i in ids]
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
                    if step["action_sha256"] != hashlib.sha256(decision.matrix[local].numpy().tobytes()).hexdigest():
                        raise ArithmeticError("evaluation action changed")
                    step["available"] = decision.available[local].sum(1).tolist()
                    step["copies"] = action.action.sum(1).tolist()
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
    all_n = sum(r["arrivals"] for r in rows)
    return dict(observed_s=sum(r["area"] for r in rows)/all_n if all_n else None,
                episodes=len(rows),risk=sum(r["status"]=="risk" for r in rows),
                severe=sum(r["severe"] for r in rows),finished=len(full),
                weighted_s=sum(r["area"] for r in full)/n if n else None,
                under_one=len(ordinary),conditional_s=sum(r["area"] for r in ordinary)/
                sum(r["arrivals"] for r in ordinary) if ordinary else None,
                peak_pending=max(r["peak_pending"] for r in rows))
