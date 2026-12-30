"""H10. Four independent deployments per common system. No initialization from past runs."""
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

from simulation.catalog192 import provision, draw, key
from simulation.world192 import OUT, STEP
from training.admission192 import weights, run
from training.field192 import initial
from training.four192 import score
from training.learn192 import add_json, check_finite, vector, learn_response, forecast_step
from training.run192 import start, write
from research.REBUILD192.four_variance import PAIRS, pairing
from research.REBUILD192.paired_runs import require


def direction_for(scores, areas, severe, errors):
    """Six signed gradients and their equal-weight unit mean. All are costs."""
    h = pairing(scores, areas).reshape(6, -1)
    if severe.shape != areas.shape or severe.dtype != bool or len(errors) != 4:
        raise ValueError("shape")
    norms = np.linalg.norm(h, axis=1)
    normalized = h/(norms[:, None]+1.e-12)
    direction = normalized.mean(0)
    raw = h.mean(0)
    records = []
    for k, (a,b) in enumerate(pair for split in PAIRS for pair in split):
        inc = areas[a]-areas[b]
        prefix = np.cumsum((scores[a]-scores[b])*.5, axis=0)
        parts = inc[:, None]*prefix
        np.testing.assert_allclose(parts.sum(0), h[k], rtol=1.e-8, atol=1.e-5)
        lengths = np.linalg.norm(parts, axis=1)
        bad = severe[a] | severe[b]
        records.append(dict(arms=[a,b], max_error=max(errors[a],errors[b]), norm=norms[k],
                            source_area_gap=inc, severe=bad, contribution_norm=lengths,
                            largest_part=lengths.max()/(lengths.sum()+1.e-20),
                            severe_part=lengths[bad].sum()/(lengths.sum()+1.e-20)))
    rn, dn = np.linalg.norm(raw), np.linalg.norm(direction)
    if not np.isfinite(rn+dn) or max(errors)>1.e-7:
        raise ArithmeticError("invalid direction")
    return torch.from_numpy(direction), dict(pair=records, raw_norm=rn, direction_norm=dn,
        cosine=raw@direction/((rn+1.e-12)*(dn+1.e-12)))


def update_data(actor, episodes):
    require(len(episodes) == 4, "four arms")
    scores, errors, areas, severe = [], [], [], []
    for a, e in enumerate(episodes):
        require(e.row["arm"] == a and e.row["hash"] == episodes[0].row["hash"] and
                e.row["requests"] == e.tape["hist"].sum() == e.tape["history"].sum(), "arms")
        for k in ("opening","history","rates","indices","market"):
            np.testing.assert_array_equal(e.tape[k], episodes[0].tape[k])
        s, err = score(actor, e)
        scores.append(s)
        errors.append(err)
        area = e.tape["exposure"].sum(1)
        np.testing.assert_allclose(area, e.tape["frames"][:,3].reshape(12,STEP).sum(1), rtol=2.e-8)
        np.testing.assert_allclose(area.sum(),e.row["total"],rtol=2.e-8)
        areas.append(area)
        severe.append(e.tape["frames"][:,4].reshape(12,STEP).max(1)>10000)
    return dict(scores=np.stack(scores), areas=np.stack(areas), severe=np.stack(severe), errors=np.array(errors))


def save(folder,u,actor,fore,opt,resp,seed,counts,pop):
    tmp = folder/f"w{u:05d}.tmp"
    torch.save(dict(actor=actor.state_dict(), forecast=fore.state_dict(), response=resp.state(),
                    optimizer=opt.state_dict(), seed=seed, update=u, torch_rng=torch.get_rng_state(),
                    variant="H10", counts=torch.from_numpy(counts), population=torch.from_numpy(pop)), tmp)
    tmp.rename(tmp.with_suffix(".pt"))


def training(args):
    folder = start(args)
    tick = time.perf_counter()
    actor, fore, opt, resp = initial(args.seed)
    counts = np.empty((0,8),dtype=np.int64)
    pop = np.empty((0,8,2),dtype=np.int64)
    save(folder,0,actor,fore,opt,resp,args.seed,counts,pop)
    changed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in range(1,args.updates+1):
            t = time.perf_counter()
            beta = weights(pop,counts)
            s = provision(draw("fit",key("fit",args.seed,("estate",u,0))))
            tape = s.exogenous(12*STEP)
            jobs = [pool.submit(run,s,tape,actor,fore,resp,counts,beta,u,arm,args) for arm in range(4)]
            batch = [f.result() for f in jobs]
            for e in batch:
                e.row.update(area_return=-e.row["total"],source_count=1)
                np.savez_compressed(folder/f"e{u:05d}_{s.index}_{e.row['arm']}.npz", **e.tape)
                add_json(folder/"episodes.jsonl",e.row)
            forward = time.perf_counter()-t
            data = update_data(actor,batch)
            direction,stats = direction_for(**data)
            np.savez_compressed(folder/f"score_{u:05d}.npz", **data)
            before = vector(actor)
            vector_to_parameters(before-.04*direction,actor.parameters())
            after = vector(actor)
            check_finite(after)
            stats["delta"] = (before-after).norm().item()
            changed += int(stats["delta"]>0.)
            stats["physics_loss"] = learn_response(resp,batch,True)
            # A single independent observed stream. Do not train four times on duplicates.
            stats["demand_loss"] = forecast_step(fore,opt,batch[:1],4)
            counts = np.concatenate([counts,batch[0].tape["history"][:STEP].sum((0,1))[None]],axis=0)
            pop = np.concatenate([pop,batch[0].tape["opening"].sum(0)[None]],axis=0)
            save(folder,u,actor,fore,opt,resp,args.seed,counts,pop)
            delay = sum(e.row["total"] for e in batch)/sum(e.row["requests"] for e in batch)
            stats.update(update=u,delay=delay,mean_reward=np.mean([e.row["reward"] for e in batch]),
                area_return=np.mean([e.row["area_return"] for e in batch]),changed=changed,
                peak=max(e.row["backlog"] for e in batch),copies=np.mean([e.row["copies"] for e in batch]),
                rates=np.mean([e.rate.sum((1,2)) for e in batch]),seconds=time.perf_counter()-t,
                rollouts=forward,cumulative=time.perf_counter()-tick)
            add_json(folder/"updates.jsonl",stats)
            print(u, "delay %.5g peak %d copies %.1f wall %.2f"%
                  (delay,stats["peak"],stats["copies"],stats["seconds"]),flush=True)
    write(folder/"summary.json",dict(wall=time.perf_counter()-tick,updates=args.updates,
          episodes=args.updates*4,deployments=args.updates*48,changed=changed,systems=args.updates))


def frozen(name,u):
    if not name.isidentifier() or u<0:
        raise ValueError("invalid source")
    folder = OUT/name
    argv = json.loads((folder/"run.json").read_bytes())["argv"]
    require(argv[1:4] == ["study192","quartet","learn"], "wrong execution")
    with (folder/"updates.jsonl").open("rb") as f:
        for i in range(1,u+1):
            row = f.readline()
            require(row.endswith(b"\n") and json.loads(row)["update"] == i, "uncommitted update")
    raw = (folder/f"w{u:05d}.pt").read_bytes()
    state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    counts, pop = (state[k].numpy() for k in ("counts","population"))
    require(state["variant"]=="H10" and state["update"]==u and
            state["seed"]==int(argv[argv.index("--seed")+1]) and counts.shape==(u,8)
            and pop.shape==(u,8,2) and counts.dtype==pop.dtype==np.int64 and
            np.all(pop>=0) and np.all(counts>=0), "invalid checkpoint")
    actor,fore,_,resp = initial(state["seed"])
    actor.load_state_dict(state["actor"])
    fore.load_state_dict(state["forecast"])
    for k,v in state["response"].items():
        setattr(resp,k,v.numpy())
    original = resp.table.copy()
    resp.refresh()
    np.testing.assert_array_equal(resp.table,original)
    return (actor.eval(),fore.eval(),resp,counts,weights(pop,counts)),sha256(raw).hexdigest()


def validate(args):
    groups={f'{args.source}-{u}-base':frozen(args.source,u) for u in args.at}
    folder=start(args)
    info=json.loads((folder/'run.json').read_bytes())
    meta=json.loads((OUT/args.source/'run.json').read_bytes())
    if meta['dll']!=info['dll'] or any(info['hashes'].get(k)!=v for k,v in meta['hashes'].items()):
        raise ValueError('changed source')
    write(folder/'sources.json',{g:v[-1] for g,v in groups.items()})
    before=time.perf_counter()
    def case(ix):
        s=provision(draw('dev',ix))
        tape=s.exogenous(args.steps*STEP)
        result={}
        for g,(params,_) in groups.items():
            options=SimpleNamespace(seed=key('dev',ix,'eval'),steps=args.steps)
            e=run(s,tape,*params,None,0,options)
            result[g]=[e.row]
            np.savez_compressed(folder/f'{ix}_{g}_0.npz',**e.tape)
        if len({r[0]['hash'] for r in result.values()})!=1:
            raise ValueError('incoming requests')
        write(folder/f'{ix}.json',result)
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(case,range(args.first,args.first+args.systems)))
    results={}
    for g in groups:
        r=[y[g][0] for y in rows]
        n=sum(x['requests'] for x in r)
        results[g]=dict(requests=n,delay=sum(x['total'] for x in r)/n,median=np.median([x['delay'] for x in r]),
            peak=max(x['backlog'] for x in r),severe=sum(x['backlog']>10000 for x in r),
            copies=np.mean([x['copies'] for x in r]),cases=len(r))
        print(g,results[g],flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-before,results=results))


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cmd=cli.add_subparsers(dest='task',required=True)
    for name in ('learn','validate'):
        sub=cmd.add_parser(name,allow_abbrev=False)
        sub.add_argument('--run',required=True)
        for k in ('steps','workers')+(('pairs','updates','seed') if name=='learn' else ('first','systems')):
            sub.add_argument('--'+k,required=True,type=int)
        if name=='validate':
            sub.add_argument('--source',required=True)
            sub.add_argument('--at',nargs='+',required=True,type=int)
    args=cli.parse_args(argv)
    if not 1<=args.steps<=336 or args.workers<1:
        raise ValueError('physical horizon')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.task=='learn':
        if args.pairs!=2 or args.updates<1 or args.steps!=12:
            raise ValueError('training budget')
        training(args)
    else:
        if args.systems<1 or args.first<0 or len(set(args.at))!=len(args.at):
            raise ValueError('validation panels')
        validate(args)
