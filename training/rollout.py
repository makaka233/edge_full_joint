"""Simulation boundary, conservation checks and paired evaluation."""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import math
import numpy as np

from agents.deployment.actor import State
from agents.deployment.distribution import Action, sample
from training.environment import Environment
from training.deployment_feedback import outcome, PERIODS


def unpack(x):
    return np.unpackbits(np.frombuffer(bytes.fromhex(x), dtype=np.uint8)).reshape(22, 32)


def advance(env, act, period, previous):
    before = env.resource_times()
    if period < PERIODS:
        env.validate_layout(act.action)
    done = env.step(act.action)
    u, f, a = env.report(), env.risk(), env.audit()
    if (done != u.done or a["marks"] != sum(a["counts"]) or a["marks"] != u.arrived
            or not math.isclose(sum(a["delay"]), u.delay, rel_tol=1e-8, abs_tol=1e-5)):
        raise ArithmeticError("request conservation failure")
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


def active(step):
    return not (step["report"]["done"] or step["risk"]["reason"])


def rollout(dll,pool,model,seeds,n,horizon,stream,reserve,record=False,progress=None,
            on_block=None):
    """A fixed caller outside the policy. Never re-query after risk or during clearance."""
    keys = [(s,i) for s in seeds for i in range(n)]
    logs = [[] for _ in keys]
    records = []

    limit = horizon+(3 if horizon==PERIODS else 0)
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll,s,PERIODS,occupancy=True)) for s,_ in keys]
        ids = list(range(len(keys)))
        for j in range(limit):
            if not ids:
                break
            stamps = {}
            if j<PERIODS:
                states,rng = [],[]
                for i in ids:
                    obs,valid = envs[i].observe()
                    frame = envs[i].resources()
                    assert valid==min(j*8,24)
                    stamps[i] = stamp(obs,valid,frame)
                    states.append(State.read(obs,valid,frame))
                    rng.append([stream,*keys[i],j])
                actions,tape = sample(model,states,rng,record)
                if record:
                    records.append((ids,tape))
            else:
                actions = [Action(action=unpack(logs[i][PERIODS-1]["packed"]),logp=None)
                           for i in ids]
                stamps = dict.fromkeys(ids,"tail")
            reserve(len(ids))
            jobs = []
            for i,a in zip(ids,actions,strict=True):
                last = logs[i][-1] if j else None
                previous = (last["report"]["arrived"],last["risk"]["area"]) if j else (0,0.)
                jobs.append(pool.submit(advance,envs[i],a,j,previous))
            for i,a,job in zip(ids,actions,jobs,strict=True):
                v = job.result()
                v["stamp"] = stamps[i]
                if j<PERIODS:
                    v["copies"] = a.action.sum(1).tolist()
                logs[i].append(v)
                outcome(logs[i],horizon)
            pairing([(keys[i][0],[logs[i][-1]]) for i in ids])
            ids = [i for i in ids if active(logs[i][-1])]
            if on_block is not None and records and (len(records)==2 or not ids):
                on_block(logs, keys, records, j+1-len(records))
                records = []
            if progress:
                progress(j+1,logs)
    rows = [summarize(*k,t,horizon) for k,t in zip(keys,logs)]
    assert all(r["failed"] is not None for r in rows) or horizon==PERIODS
    return rows,records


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
