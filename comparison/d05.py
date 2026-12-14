"""D05. Inspect the parallel policy and train isolated cold/continuation roles."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from agents.deployment.actor import D05Actor
from agents.deployment.parallel import VotePlacement
from comparison.d01 import initial_state, require
from comparison.d02 import save
from comparison.d03 import (H, INITS, TRAIN, Trial, Tape, build, fingerprint, generator,
                            restore_check, static_control)
from simulation.environment import LIB, SCB, TCB, Runner, RUNTIME_IDENTITY
from simulation.native.paths import PROJECT, RESULTS
from simulation.reward import legal
from simulation.topology import placement_state
from training.deployment import DeploymentUpdate, physical_contrast, vote_pair

VALID = (95151, 95152, 95153, 95154)
STEPS = (0, 1, 3, 6, 12)
VARIANTS = {
    'original': dict(vote=False, separate=False),
    'level': dict(vote=False, separate=True),
    'vote': dict(vote=True, separate=False),
    'joint': dict(),
    'bias': dict(vote_bias=True),
    'free': dict(),
}


def policy(init, variant):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init)
        return D05Actor(**VARIANTS[variant])


def support_latent(matrices):
    """Construct one exact latent per legal target, solely for offline checks."""
    x = np.asarray(matrices, bool)
    u = np.full(x.shape, -2.)
    np.put_along_axis(u, x.argmax(-1, keepdims=True), 2., axis=-1)
    zeros = np.zeros((*x.shape[:-2], sum(x.shape[-2:])))
    return torch.from_numpy(np.concatenate([u.reshape(*x.shape[:-2], -1), zeros,
                         np.where(x, 2., -2.).reshape(*x.shape[:-2], -1)], axis=-1))


@torch.no_grad()
def probe(actor, obs, init):
    base = actor.anchor(obs)
    z = actor(obs, base)
    dec = actor.decode
    x = dec(z)
    eps = torch.randn(128, z.numel(), generator=generator(5, init, 0))
    w, _ = dec._scores(z)
    u = z[:896].reshape(28, 32).double()
    if isinstance(dec, VotePlacement):
        locks = int(dec._locks(u).sum())
    else:
        locks = int((w & (w.sum(0) > 1)).sum())
    def describe(scale):
        q = z + scale*eps
        xs = dec(q)
        require(all(legal(v) for v in xs.numpy()), 'Invalid exploratory action')
        return dict(changed_witnesses=float((w != dec._scores(q)[0]).any(-1).float().sum(-1).mean()),
                    mean_bits=float((x != xs).float().sum((-1,-2)).mean()),
                    unique=len(torch.unique(xs, dim=0)), minimum=int((xs.sum((-1,-2)) == 28).sum()),
                    changed_stages=float((xs.sum(-1)!=x.sum(-1)).float().sum(-1).mean()))
    scale = actor.scales(base)
    return dict(copies=int(x.sum()), locks=locks, fallback=28-locks,
                coordinate_norm=float(actor.coordinates(obs, base).norm()),
                level=float(actor.level), v_mean=float(z[-896:].mean()),
                matrix=fingerprint(x.numpy().tobytes()),
                sigma=[float(scale[k]) for k in (0,896,924,956)],
                fixed=describe(.5), calibrated=describe(scale))


def checks(empty):
    with np.load(RESULTS/'D_TRANSFER_20261214/run02/actions.npz') as prior:
        xs = np.unique(np.stack(list(prior.values())), axis=0).astype(bool)
    decoder = VotePlacement()
    require(all(legal(x) for x in xs), 'Bad regression inputs')
    np.testing.assert_array_equal(decoder(support_latent(xs)).numpy(), xs)
    table = {}
    for i in INITS:
        for v in ('original','level','vote','joint','bias'):
            table[f'{i}-{v}'] = probe(policy(i, v).eval(), empty, i)
    return dict(restored=len(xs),rows=table)


class ObservedTrial(Trial):
    """The D03 engine and exact same completion records without a Python GIL per request."""
    def __init__(self, lib, tape, snapshot=None):
        super().__init__(SCB(('load_aware', lib)), tape, True, snapshot)
        self.lib = lib
        lib.observe_buffer(self.finish.ctypes.data, len(self.finish))
        self.done = TCB(('observe_finish', lib))
        self.attach()

    def close(self):
        self.lib.observe_buffer(None, 0)
        super().close()


def bind(lib):
    lib.observe_buffer.argtypes = [C.c_void_p, C.c_int]
    lib.observe_buffer.restype = None
    LIB.fast_use_callback24.restype = None
    LIB.fast_set_callbacks.restype = None


@dataclass
class Request:
    name: str
    seed: int
    x: np.ndarray
    warm: D05Actor | None
    rng: torch.Generator | None
    training: bool = False
    pair: object = None


class Experiment:
    """Execute each distinct root and continuation once within a batch."""
    def __init__(self, out, pool, lib, tapes):
        self.out, self.pool, self.lib, self.tapes = out, pool, lib, tapes
        self.seconds, self.replayed = 0., False
        self.masks = {}

    def prefix(self, info):
        name, seed, x = info
        t = self.tapes[seed]
        trial = ObservedTrial(self.lib, t)
        try:
            first = trial.period(0, x)
            if first['passed'] != 240:
                return first, None, None
            obs = placement_state(trial.runner, x, t.history())
            snapshot = trial.snapshot(self.out/'snapshots'/f'{name}.bin')
            return first, obs, snapshot
        finally:
            trial.close()

    def continuation(self, task):
        seed, snapshot, x, y = task
        trial = ObservedTrial(self.lib, self.tapes[seed], snapshot)
        try:
            tail = trial.period(1, y)
            result = trial.settle([x,y]) if tail['passed'] == 240 else None
            return dict(second=tail, complete=result, passed=240+tail['passed'],
                        bits=int((x!=y).sum()), seconds=trial.runner.time-H)
        finally:
            trial.close()

    @torch.no_grad()
    def run(self, requests, label):
        groups = {}
        for req in requests:
            self.masks[req.name+'-0'] = req.x
            groups.setdefault((req.seed, req.x.tobytes()), []).append(req)
        # Bound the number of retained request-completion arrays.
        rows, blocks = {}, list(groups.values())
        for start in range(0, len(blocks), 12):
            batch = blocks[start:start+12]
            inputs = [(g[0].name, g[0].seed, g[0].x) for g in batch]
            prefixes = list(self.pool.map(self.prefix, inputs))
            pending, targets = {}, []
            for group, (first, obs, snapshot) in zip(batch, prefixes):
                self.seconds += first['elapsed']
                seed = group[0].seed
                if snapshot and first['pending'][0] and not self.replayed:
                    check = restore_check(SCB(('load_aware',self.lib)), self.tapes[seed], snapshot)
                    save(self.out/f'replay-{label}.json', check)
                    self.seconds += check['seconds']
                    self.replayed = True
                for req in group:
                    row = dict(seed=seed, prefix=first, prefix_owner=group[0].name, outcomes={})
                    rows[req.name] = row
                    choices = {'hold': req.x}
                    if req.warm is not None:
                        if req.training:
                            req.pair = vote_pair(req.warm, obs, req.rng) if snapshot else None
                            for key in ('positive','negative'):
                                choices[key] = getattr(req.pair, key).numpy() if snapshot else None
                        else:
                            choices['dynamic'] = (req.warm.propose(obs, generator=req.rng).numpy()
                                                  if snapshot else None)
                    for key, action in choices.items():
                        if not snapshot:
                            row['outcomes'][key] = dict(passed=first['passed'], complete=None,
                                                       second=None, seconds=0.)
                            continue
                        row['boundary'] = snapshot['state']
                        name = req.name+'-'+key
                        self.masks[name] = action
                        ident = (group[0].name, action.tobytes())
                        if ident not in pending:
                            pending[ident] = (name, (seed, snapshot, req.x, action))
                        targets.append((row, key, ident, name))
            tails = dict(zip(pending, self.pool.map(self.continuation, (t for _,t in pending.values()))))
            self.seconds += sum(t['seconds'] for t in tails.values())
            for row, key, ident, name in targets:
                primary = pending[ident][0]
                value = dict(tails[ident], owner=primary)
                if primary != name:
                    value['seconds'] = 0.
                row['outcomes'][key] = value
            for row in rows.values():
                if 'dynamic' in row['outcomes']:
                    hold, d = [row['outcomes'][k]['complete'] for k in ('hold','dynamic')]
                    if d and hold:
                        row.update(net=d['reward']-hold['reward'],
                                   quality=d['reward']+d['switch']-hold['reward'])
        save(self.out/f'{label}.json', rows)
        return rows


PRIMARY = ('joint','bias')


def rates(group, action):
    results = [r['outcomes'][action] for r in group]
    valid = [x['complete'] for x in results if x['complete'] is not None]
    all_ok = len(valid) == len(results)
    return dict(n=len(group), reached=sum(v['second'] is not None for v in results),
                settled=len(valid), progress=float(np.mean([v['passed']/480 for v in results])),
                weighted_ms=(float(np.average([x['e2e_ms'] for x in valid],
                              weights=[sum(x['counts']) for x in valid])) if all_ok else None),
                reward=(float(np.mean([x['reward'] for x in valid])) if all_ok else None))


def train(out, ex, empty):
    models, cold_opt, warm_opt = {}, {}, {}
    for i in INITS:
        for v in VARIANTS:
            name = f'{i}-{v}'
            cold, warm = (policy(i,v).eval() for _ in range(2))
            models[name] = (cold, warm)
            limits = dict(radius=1e8, total=1e8) if v=='free' else {}
            cold_opt[name] = DeploymentUpdate(cold, **limits)
            warm_opt[name] = DeploymentUpdate(warm, **limits)
    records = []
    for step in range(STEPS[-1]+1):
        active = [n for n in models if step<=3 or n.split('-')[1] in PRIMARY]
        meta = {n:{} for n in active}
        if step:
            seeds = [TRAIN[(step-1)%2], TRAIN[2+((step-1)//2)%2]]
            requests, inputs = [], {n:[] for n in active}
            for name in active:
                cold, warm = models[name]
                init = int(name.split('-')[0])
                for seed in seeds:
                    pair = vote_pair(cold, empty, generator(5,init,step,seed,0))
                    arms = []
                    for j,x in enumerate((pair.positive,pair.negative)):
                        req = Request(f'train-{name}-{step}-{seed}-{j}',seed,x.numpy(),warm,
                                      generator(5,init,step,seed,1+j),True)
                        requests.append(req)
                        arms.append(req)
                    inputs[name].append((pair,arms))
            rows = ex.run(requests, f'train-{step:02}')
            for name in active:
                cold_batch, warm_batch = [], []
                contrasts = []
                for pair, arms in inputs[name]:
                    holds = [rows[a.name]['outcomes']['hold'] for a in arms]
                    score = physical_contrast(*holds)
                    cold_batch.append((pair,score['weight']))
                    contrasts.append(dict(cold=score,seed=arms[0].seed,warm=[]))
                    for a in arms:
                        if a.pair is not None:
                            r = rows[a.name]['outcomes']
                            score = physical_contrast(r['positive'],r['negative'],r['hold'])
                            warm_batch.append((a.pair, score['weight']))
                            contrasts[-1]['warm'].append(dict(name=a.name,**score))
                meta[name].update(cold=cold_opt[name].update(cold_batch),
                                  warm=warm_opt[name].update(warm_batch),contrasts=contrasts)
        for name in active:
            cold,warm = models[name]
            if step in STEPS:
                for role, actor in [('cold',cold),('warm',warm)]:
                    torch.save(actor.state_dict(), out/f'{name}-{step}-{role}.pt')
                meta[name]['probe'] = probe(cold,empty,int(name.split('-')[0]))
            meta[name]['copies'] = int(cold.propose(empty).sum())
        records.append(dict(step=step,policies=meta))
        save(out/f'updates-{step:02}.json', records[-1])
        print('round',step, 'seconds',ex.seconds,
              [(n,m['copies'],m.get('warm',{}).get('pairs',0)) for n,m in meta.items()],flush=True)
    return records


def validate(out, ex, empty, control):
    entries = []
    requests = [Request(f'static-{s}',s,control,None,None) for s in VALID]
    for i in INITS:
        for v in VARIANTS:
            name = f'{i}-{v}'
            for k in STEPS:
                if k>3 and v not in PRIMARY:
                    continue
                cold, warm = policy(i,v).eval(), policy(i,v).eval()
                for role, actor in [('cold',cold),('warm',warm)]:
                    actor.load_state_dict(torch.load(out/f'{name}-{k}-{role}.pt',weights_only=True))
                modes = ['mean']
                if v in PRIMARY and k in (0,3,12):
                    modes += ['sample','common']
                for mode in modes:
                    label = f'{name}-{k}-{mode}'
                    entries.append(dict(init=i,variant=v,step=k,mode=mode,label=label))
                    for s in VALID:
                        rng = generator(5,i,s,201) if mode=='sample' else None
                        first = control if mode=='common' else cold.propose(empty,generator=rng).numpy()
                        other = generator(5,i,s,202) if mode=='sample' else None
                        requests.append(Request(f'{label}-{s}',s,first,warm,other))
    rows = ex.run(requests,'validation')
    fixed = rates([rows[f'static-{s}'] for s in VALID],'hold')
    for entry in entries:
        subset = [rows[entry['label']+'-'+str(s)] for s in VALID]
        entry.update(copies=[r['prefix']['copies'] for r in subset],keep=rates(subset,'hold'),
                     dynamic=rates(subset,'dynamic'),matched=sum('net' in r for r in subset),
                     gains=sum(r.get('net',0)>0 for r in subset))
        print(entry['label'],entry['dynamic']['settled'],entry['keep']['settled'],flush=True)
    return dict(fixed=fixed,checks=entries,requested_roots=len(rows))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--physical',action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    require(out.is_relative_to(RESULTS.resolve()) and out != RESULTS.resolve(), 'Invalid output')
    def git(*a):
        return subprocess.check_output(['git',*a],cwd=PROJECT,text=True).strip()
    dirty = git('status','--porcelain','--','main.py','agents','simulation','training',
                'comparison','configs','research/D05','tests')
    require(not (dirty and args.physical), 'Commit D05 before running comparisons')
    require(not set(TRAIN).intersection(VALID), 'Overlapping demands')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.monotonic()
    sha = git('rev-parse','HEAD')
    save(out/'identity.json',dict(sha=sha,physical=args.physical,dirty=bool(dirty),
         runtime=RUNTIME_IDENTITY,torch=torch.__version__,numpy=np.__version__,
         init=INITS,steps=STEPS,train=TRAIN,validation=VALID,variants=VARIANTS))
    r = Runner()
    empty = initial_state(r)
    r.close()
    save(out/'checks.json',checks(empty))
    train_seconds = val_seconds = 0.
    if args.physical:
        lib, native = build(out)
        bind(lib)
        save(out/'diagnostic_build.json',native)
        with ThreadPoolExecutor(max_workers=8) as pool:
            ex = Experiment(out,pool,lib,{s:Tape(s) for s in TRAIN})
            save(out/'training_tapes.json',[t.identity for t in ex.tapes.values()])
            train(out,ex,empty)
            np.savez_compressed(out/'train.npz',**ex.masks)
            control = static_control(lib,ex.tapes)
            train_seconds = ex.seconds
            del ex
            ex = Experiment(out,pool,lib,{s:Tape(s) for s in VALID})
            save(out/'validation_tapes.json',[t.identity for t in ex.tapes.values()])
            summary = validate(out,ex,empty,control)
            np.savez_compressed(out/'validation.npz',**ex.masks)
            save(out/'summary.json',summary)
            val_seconds = ex.seconds
    files = {f.name:fingerprint(f.read_bytes()) for f in out.iterdir()
             if f.is_file() and f.suffix in ('.json','.npz','.pt')}
    save(out/'manifest.json',dict(sha=sha,files=files,training_seconds=train_seconds,
         validation_seconds=val_seconds,physical_seconds=train_seconds+val_seconds,
         wall_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
