"""REBUILD177 main entry. Scored windows end only after natural settlement."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch
from training.bridge177 import ROOT, Stream, build
from training.learn177 import Learner


def write(path, entry, append=False):
    line = json.dumps(entry, allow_nan=False, ensure_ascii=False)
    if append:
        with path.open("a", encoding="utf8") as f:
            f.write(line+"\n")
    else:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(line+"\n", encoding="utf8")
        os.replace(tmp,path)


def save(path, obj):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp,path)


def read(path):
    return torch.load(path, map_location='cpu',weights_only=False)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def collect(learner, dll, seed, step, horizon, lanes):
    # Independent policy noise on the same exogenous scenario. No path draws
    # depend on another trajectory's actions or observations.
    records = [[] for _ in range(lanes)]
    with contextlib.ExitStack() as stack:
        simulators = [stack.enter_context(Stream(dll, seed, horizon)) for _ in records]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=lanes))
        for k in range(horizon):
            jobs = []
            for a, sim in enumerate(simulators):
                draw = np.random.SeedSequence([177,seed,step,a,k]).generate_state(1)[0]
                r = learner.draw(sim.observe(),draw,horizon-k)
                records[a].append(r)
                jobs.append(pool.submit(sim.step, r['path']['x'][0]))
            for i, f in enumerate(jobs):
                records[i][-1]['y'] = f.result()
                records[i][-1]['fingerprint'] = simulators[i].fingerprint()
            if len({r[-1]['y']['arrived'] for r in records})!=1:
                raise RuntimeError("different exogenous arrival counts")
    return records


def summarize(lanes):
    items = sum(lanes, [])
    def stack(key):
        return np.stack([r['y'][key] for r in items])
    od = stack("od")
    p = np.stack([r["prob"] for r in items])
    n = od.sum(3)
    multi = np.stack([r['path']['x'][0].sum(1)>1 for r in items])[:,:,None]
    miss = np.abs(p*n[:,:,:,None]-od).sum(-1)
    tv = float((miss*multi).sum()/(2*max((n*multi).sum(),1)))
    final = [lane[-1]['y'] for lane in lanes]
    if not all(q['done'] and not q['pending'] for q in final):
        raise RuntimeError("incomplete counted cohort")
    arrivals = sum(int(q['arrived']) for q in final)
    delay = float(stack('cost').sum()/arrivals)
    truth = stack("boundary_dwell")
    pred = np.stack([r["pred"] for r in items])
    true_g = np.array([r['return'] for r in items])
    values = np.array([r['value'] for r in items])
    row = dict(arrivals=arrivals, mean_s=delay, completed=arrivals,
               boundary_pending=stack('boundary_pending').tolist(),
               tail=float(stack('tail').sum()), tv=tv, goal_mean=float(true_g.mean()),
               v_mean=float(values.mean()), v_mae=float(abs(true_g-values).mean()),
               entropy=float(np.mean([float(r['path']['entropy'][0].sum()) for r in items])),
               replicas=float(np.mean([r['path']['x'][0].sum() for r in items])),
               settlement_s=[float(q['delay']/q['arrived']) for q in final])
    if len(lanes)>1:
        j = len(lanes[0])
        # Only the first period has exactly matching initial physical conditions.
        change = pred[0]-pred[j]
        actual = truth[0]-truth[j]
        row.update(real_pair=float(actual.sum()), model_pair=float(change.sum()),
                   cpu_pair=[float(actual[:704].sum()),float(change[:704].sum())],
                   wire_pair=[float(actual[704:2992].sum()),float(change[704:2992].sum())],
                   true_long_pair=float(true_g[0]-true_g[j]),
                   est_long_pair=float(items[0]['m'][0]-items[j]['m'][0]))
    return row


def evidence(path, lanes):
    entries = sum(lanes, [])
    data = {}
    for field in ('s','y','path'):
        for k in entries[0][field]:
            if k in ('kl','p3'):
                continue
            a = np.stack([r[field][k] for r in entries])
            if k=='routes':
                a = a[0].astype(np.uint8)
            data[field+'_'+k] = a
    for k in ('value','features','future','pred','od','prob','costs','m','return',
              'adv','co','fingerprint','seed'):
        data[k] = np.stack([r[k] for r in entries])
    with path.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f, **data)
    os.replace(path.with_suffix('.part'),path)


def signature(dll):
    names=['agents/'+k+'177.py' for k in ('actor','legal','physical')]
    names += ['training/'+k+'177.py' for k in ('learn','bridge','joint')]
    return {str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in [*names,dll]}


def compare_state(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:
            compare_state(a[k],b[k])
    elif torch.is_tensor(a):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    else:
        assert a==b


def verify(args, folder, dll):
    first = Learner(args.seed)
    lane = collect(first,dll,args.seed,1,8,2)
    row = first.update(lane)
    row.update(summarize(lane))
    save(folder/'test.pt', first.snapshot())
    other = Learner(args.seed+1)
    other.restore(read(folder/'test.pt'))
    # New genuine paired trajectories after restoring the optimizer.
    live = collect(first,dll,args.seed+1,2,2,2)
    replay = collect(other,dll,args.seed+1,2,2,2)
    for x,y in zip(sum(live,[]),sum(replay,[])):
        for k in ('x','ids','lp','forks','order'):
            np.testing.assert_array_equal(x['path'][k],y['path'][k])
        for k in ('cost','od','dwell','feedback'):
            np.testing.assert_array_equal(x['y'][k], y['y'][k])
        assert x['fingerprint']==y['fingerprint']
    if len(first.samples) != 16 or first.samples != other.samples:
        raise RuntimeError('coefficient history not restored')
    check = first.update(live)
    other.update(replay)
    compare_state(first.snapshot(),other.snapshot())
    row.update(restored=check, status='mechanism_only', seed=args.seed)
    write(folder/'verified.json',row)
    print(json.dumps(row),flush=True)


def train(args,folder,dll):
    start = monotonic()
    learner = Learner(args.seed)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    key = dict(seed=args.seed,lanes=args.lanes,horizon=args.periods,
               threads=args.threads,signature=signature(dll), torch=str(torch.__version__))
    elapsed = 0.
    if args.resume:
        last = json.loads((folder/'latest.json').read_text('utf8'))
        if key!=last['key']:
            raise RuntimeError("resume settings or executable changed")
        learner.restore(read(folder/last['file']))
        elapsed = last['elapsed']
    else:
        save(folder/'init.pt',learner.snapshot())
        write(folder/'run.json',dict(start=stamp(),key=key,commit=sha,args=vars(args),
                parameters={k:sum(p.numel() for p in getattr(learner,k).parameters())
                            for k in ['actor','model','value']}))
    while learner.step < args.steps:
        if elapsed+monotonic()-start>=args.seconds or (folder/'pause').is_file():
            print("Budget/pause boundary",flush=True)
            break
        tick = monotonic()
        step = learner.step+1
        seed = int(np.random.SeedSequence([args.seed,step,177]).generate_state(1)[0])
        lanes = collect(learner,dll,seed,step,args.periods,args.lanes)
        t1 = monotonic()
        row = learner.update(lanes)
        row.update(summarize(lanes))
        t2 = monotonic()
        trace = f"trace_{step:04d}.npz"
        evidence(folder/trace,lanes)
        name = f"step_{step:04d}.pt"
        save(folder/name,learner.snapshot())
        row.update(commit=sha,seed=seed,step=step,utc=stamp(),trace=trace,
                   collect_s=t1-tick, update_s=t2-t1, seconds=monotonic()-tick,
                   elapsed=elapsed+monotonic()-start)
        write(folder/'latest.json',dict(file=name,elapsed=row['elapsed'],key=key,step=step,row=row))
        write(folder/'updates.jsonl', row, append=True)
        print(json.dumps({k:row[k] for k in ('step','mean_s','tv','alpha','joint_kl',
            'paired_logodds','v_mae','replicas','elapsed')}),flush=True)
    write(folder/'stop.json',dict(step=learner.step,elapsed=elapsed+monotonic()-start,
                                   target=args.steps,utc=stamp()))


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=['joint177','verify177','evaluate177'])
    p.add_argument("--run",required=True)
    p.add_argument("--seed",type=int,default=177001)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--lanes",type=int,default=2)
    p.add_argument("--periods",type=int)
    p.add_argument("--seconds",type=int,default=7200)
    p.add_argument("--resume",action='store_true')
    p.add_argument("--source")
    p.add_argument("--step",type=int)
    p.add_argument("--seeds",nargs='+',type=int)
    p.add_argument("--variant",choices=['both','initial','trained'],default='both')
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args(argv)
    if not a.run or (ROOT/a.run).resolve().parent!=ROOT.resolve():
        p.error('run must be a unique child name')
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    if a.command=='evaluate177':
        if not a.source or not a.seeds or a.step is None or (ROOT/a.source).resolve().parent!=ROOT.resolve():
            p.error("specify --source, --seeds, --step")
        from training.frozen177 import evaluate
        a.periods = a.periods or 168
        return evaluate(a)
    a.periods = a.periods or 8
    if min(a.lanes,a.periods,a.seconds,a.steps)<=0:
        p.error("nonpositive training dimensions")
    dll = build()
    folder = ROOT/a.run
    folder.mkdir(exist_ok=a.resume and a.command=='joint177')
    if a.command=='verify177':
        return verify(a,folder,dll)
    return train(a,folder,dll)
