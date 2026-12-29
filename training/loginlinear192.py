"""H7 shared-coefficient control. Launch via study192 loginlinear learn or validate.

The H7 driver has no actor factory. Keep its batch schedule explicit here,
without altering the sealed driver or rebinding any of its global names.
Only training can initialize parameters for learning. The checkpoint reader
is exclusively for immutable evaluation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from simulation.catalog192 import draw, key, provision
from simulation.world192 import OUT, STEP
from training.agent192 import Forecast, Response
from training.compact192 import initial
from training.linear192 import LinearActor
from training.admission192 import (run, weights, optimize, forecast_step, learn_response,
                                      add_json, check_finite, vector, start, write)


VARIANT = "H7_linear"


def checkpoint(u, actor, forecast, opt, resp, seed, counts, pop):
    if type(actor) is not LinearActor or sum(p.numel() for p in actor.parameters()) != 30:
        raise ValueError("expected 30 shared actor parameters")
    return dict(actor=actor.state_dict(), forecast=forecast.state_dict(), optimizer=opt.state_dict(),
                response=resp.state(), seed=seed, update=u, torch_rng=torch.get_rng_state(),
                counts=torch.from_numpy(counts), variant=VARIANT, population=torch.from_numpy(pop))


def save(folder, u, actor, forecast, opt, resp, seed, counts, pop):
    tmp = folder/f"w{u:05d}.tmp"
    torch.save(checkpoint(u, actor, forecast, opt, resp, seed, counts, pop), tmp)
    tmp.rename(tmp.with_suffix(".pt"))


# The same order as admission192.training, including save-before-publish.
# A structural comparison in the tests protects this small scheduling loop.
def training(args):
    folder=start(args)
    t0=time.perf_counter()
    actor,forecast,opt,resp=initial(args.seed)
    counts=np.empty((0,8),dtype=np.int64)
    pop=np.empty((0,8,2),dtype=np.int64)
    save(folder,0,actor,forecast,opt,resp,args.seed,counts,pop)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in range(1,args.updates+1):
            t=time.perf_counter()
            beta=weights(pop,counts)
            jobs=[]
            for i in range(args.pairs):
                s=provision(draw('fit',key('fit',args.seed,('estate',u,i))))
                tape=s.exogenous(STEP*args.steps)
                for arm in (0,1):
                    jobs.append(pool.submit(run,s,tape,actor,forecast,resp,counts,beta,u,arm,args))
            episodes=[j.result() for j in jobs]
            for e in episodes:
                suffix=f"{u:05d}_{e.row['index']}_{e.row['arm']}"
                np.savez_compressed(folder/f'e{suffix}.npz',**e.tape)
                add_json(folder/'episodes.jsonl',e.row)
            forward=time.perf_counter()-t
            direction,stats=optimize(actor,episodes)
            before=vector(actor)
            vector_to_parameters(before-.04*direction,actor.parameters())
            check_finite(vector(actor))
            stats['delta']=float((before-vector(actor)).norm())
            stats['physics_loss']=learn_response(resp,episodes,True)
            stats['demand_loss']=forecast_step(forecast,opt,episodes,4)
            new=np.stack([e.tape['history'][:STEP].sum((0,1)) for e in episodes[::2]])
            counts=np.concatenate((counts,new),axis=0)
            if counts.shape!=(u*args.pairs,8):
                raise ArithmeticError('history')
            incoming=np.stack([e.tape['opening'].sum(0) for e in episodes[::2]])
            for a,b in zip(episodes[::2],episodes[1::2]):
                np.testing.assert_array_equal(a.tape['opening'],b.tape['opening'])
            pop=np.concatenate((pop,incoming),axis=0)
            save(folder,u,actor,forecast,opt,resp,args.seed,counts,pop)
            delay=sum(e.row['total'] for e in episodes)/sum(e.row['requests'] for e in episodes)
            stats.update(update=u,delay=delay,mean_reward=np.mean([e.row['reward'] for e in episodes]),
                  peak=max(e.row['backlog'] for e in episodes),copies=np.mean([e.row['copies'] for e in episodes]),
                  rates=np.mean([e.rate.sum((1,2)) for e in episodes]),seconds=time.perf_counter()-t,
                  rollouts=forward,cumulative=time.perf_counter()-t0)
            add_json(folder/'updates.jsonl',stats)
            print(u,'cost %.5g peak %d reward %.3f copies %.1f wall %.2f'%
                    (delay,stats['peak'],stats['mean_reward'],stats['copies'],stats['seconds']),flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-t0,updates=args.updates,
          episodes=args.updates*args.pairs*2,deployments=args.updates*args.pairs*2*args.steps))


def _source(meta, name, u):
    argv = meta["argv"]
    if argv[1:4] != ["study192", "loginlinear", "learn"]:
        raise ValueError("not an H7 linear training run")
    args = parse(argv[3:])
    if args.run != name or not 0 <= u <= args.updates:
        raise ValueError("wrong source or checkpoint")
    return args.seed


def _committed(stream, u):
    for i in range(1, u+1):
        line = stream.readline()
        if not line.endswith(b"\n") or json.loads(line)["update"] != i:
            raise ValueError("uncommitted checkpoint")


def _schema(values, expected):
    if values.keys() != expected.keys():
        raise ValueError("unexpected checkpoint fields")
    for k, ref in expected.items():
        data = values[k]
        if (not isinstance(data, torch.Tensor) or data.dtype != ref.dtype or data.shape != ref.shape
                or not torch.isfinite(data).all()):
            raise ValueError(f"invalid checkpoint tensor {k}")


def restore(raw, u, seed):
    """Only reconstruct inference state. Never load optimizer or random state."""
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state.get("variant") != VARIANT or state["seed"] != seed or state["update"] != u:
        raise ValueError("wrong checkpoint identity")
    counts, pop = state["counts"].numpy(), state["population"].numpy()
    if (u < 0 or counts.shape != (2*u, 8) or pop.shape != (2*u, 8, 2)
            or counts.dtype != np.int64 or pop.dtype != np.int64
            or np.any(counts < 0) or np.any(pop < 0)):
        raise ValueError("invalid or incomplete opening history")
    # Constructing the modules must not advance a caller's CPU random stream.
    with torch.random.fork_rng(devices=[]):
        actor, fore = LinearActor(), Forecast()
    response = Response()
    response.extend = response.work = True
    response.unit = response.scale = False
    _schema(state["actor"], actor.state_dict())
    _schema(state["forecast"], fore.state_dict())
    _schema(state["response"], response.state())
    actor.load_state_dict(state["actor"])
    fore.load_state_dict(state["forecast"])
    for k, v in state["response"].items():
        setattr(response, k, v.numpy())
    response.refresh()
    np.testing.assert_array_equal(response.table, state["response"]["table"].numpy())
    np.testing.assert_array_equal(response.coef, state["response"]["coef"].numpy())
    params = (actor.eval(), fore.eval(), response, counts, weights(pop, counts))
    return params, sha256(raw).hexdigest()


def frozen(name, u):
    if not name.isidentifier() or u < 0:
        raise ValueError("invalid source")
    path = OUT/name
    seed = _source(json.loads((path/"run.json").read_bytes()), name, u)
    with (path/"updates.jsonl").open("rb") as stream:
        _committed(stream, u)
    return restore((path/f"w{u:05d}.pt").read_bytes(), u, seed)


def _version(train, current):
    required = {"loginlinear192.py", "linear192.py", "compact192.py", "ensemble192.py",
                "session192.py", "mixture192.py", "bracket192.py",
                "admission192.py", "agent192.py", "learn192.py", "catalog192.py", "world192.py"}
    if (train["dll"] != current["dll"] or not required <= train["hashes"].keys()
            or train.get("world_dll") or current.get("world_dll")
            or any(current["hashes"].get(k) != v for k, v in train["hashes"].items())):
        raise ValueError("changed H7 control source or physical binary")


def _aggregate(rows):
    n = sum(r["requests"] for r in rows)
    if not rows or any(r["requests"] <= 0 or not np.isfinite(r["total"]) for r in rows):
        raise ValueError("missing or invalid physical result")
    return dict(requests=n, delay=sum(r["total"] for r in rows)/n,
                median=np.median([r["delay"] for r in rows]), peak=max(r["backlog"] for r in rows),
                severe=sum(r["backlog"] > 10000 for r in rows),
                copies=np.mean([r["copies"] for r in rows]), cases=len(rows))


def validate(args):
    groups = {f"{args.source}-{u}-base": frozen(args.source, u) for u in args.at}
    folder = start(args)
    _version(json.loads((OUT/args.source/"run.json").read_bytes()), json.loads((folder/"run.json").read_bytes()))
    write(folder/"sources.json", {k: pair[1] for k, pair in groups.items()})
    tick = time.perf_counter()

    def case(ix):
        s = provision(draw("dev", ix))
        external = s.exogenous(args.steps*STEP)
        opts = SimpleNamespace(seed=key("dev", ix, "eval"), steps=args.steps)
        rows, common = {}, None
        for tag, (params, _) in groups.items():
            e = run(s, external, *params, None, 0, opts)
            stamp = (e.row["index"], e.row["requests"], e.row["hash"],
                     sha256(e.tape["history"].tobytes()).digest(), sha256(e.tape["opening"].tobytes()).digest())
            if ix != stamp[0] or (common is not None and common != stamp):
                raise ValueError("different exogenous input")
            common = stamp
            rows[tag] = [e.row]
            np.savez_compressed(folder/f"{ix}_{tag}_0.npz", **e.tape)
        write(folder/f"{ix}.json", rows)
        return rows

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(case, range(args.first, args.first+args.systems)))
    results = {g: _aggregate([r[g][0] for r in rows]) for g in groups}
    for tag, metrics in results.items():
        print(tag, metrics, flush=True)
    write(folder/"summary.json", dict(wall=time.perf_counter()-tick, results=results))


def parse(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    modes = p.add_subparsers(dest="task", required=True)
    for mode in ("learn", "validate"):
        sub = modes.add_parser(mode, allow_abbrev=False)
        sub.add_argument("--run", required=True)
        flags = ("seed", "pairs", "updates") if mode == "learn" else ("first", "systems")
        for flag in ("steps", "workers", *flags):
            sub.add_argument("--"+flag, type=int, required=True)
        if mode == "validate":
            sub.add_argument("--source", required=True)
            sub.add_argument("--at", type=int, nargs="+", required=True)
    args = p.parse_args(argv)
    if not args.run.isidentifier() or not 1 <= args.steps <= 336 or args.workers < 1:
        raise ValueError("invalid run or physical budget")
    if args.task == "learn":
        if args.pairs != 2 or args.updates < 1:
            raise ValueError("wrong training budget")
    elif (args.first < 0 or args.systems < 1 or not args.source.isidentifier() or args.run == args.source
          or min(args.at) < 0 or len(set(args.at)) != len(args.at)):
        raise ValueError("invalid development panel")
    return args


def main(argv):
    args = parse(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.task == "learn":
        training(args)
    else:
        validate(args)
