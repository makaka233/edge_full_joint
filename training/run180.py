"""From-scratch Agent-D experiments. No training CLI for historical checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from agents.policy180 import Actor, FIELDS
from simulation.agentd175_env import build_engine
from training.run178 import returns, clock, json_data, uniform_seed
from training.flow179 import World
from training.run179 import rollout, archive
from training.assess178 import _check_action

ROOT = Path(__file__).resolve().parents[1]/'runs'/'results'/'REBUILD180'


def temperature(k):
    return .18 + .82*math.exp(-k/55.)


def snapshot_sources():
    return {n: hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in (
        'agents/policy180.py', 'agents/policy178.py', 'agents/reach178.py',
        'training/run180.py', 'training/flow179.py', 'training/run179.py', 'training/run178.py', 'training/flow178.py',
        'training/deployment.py', 'simulation/agentd175_env.py')}


class Trial:
    def __init__(self, seed, variant, factory=Actor):
        torch.manual_seed(seed)
        self.net = factory(variant)
        self.k = 0
        self.opt = torch.optim.Adam([
            dict(params=[self.net.base], lr=.16),
            dict(params=[p for p in self.net.parameters() if p is not self.net.base], lr=.0015)
        ], betas=(.78, .97), foreach=False)

    def checkpoint(self, directory):
        name = f'step_{self.k:04}.pt'
        tmp = directory/(name+'.tmp')
        torch.save(dict(net=self.net.state_dict(), optimizer=self.opt.state_dict(),
                        step=self.k, variant=self.net.variant), tmp)
        os.replace(tmp, directory/name)
        return name

    def learn(self, tracks, cohort):
        _, adv = returns(tracks)
        adv *= 1.e8 / cohort
        self.opt.zero_grad(set_to_none=True)
        n = len(tracks)
        error = 0.
        scores = []
        for i, h in enumerate(tracks):
            for t, item in enumerate(h):
                prev = item['prev']
                a = item['action']
                _check_action(a)
                b = self.net.draw(item['s'], item['seed'], prev, sign=item['sign'], record=a)
                error = max(error, abs(a['logz']-b['logz']), float(np.max(np.abs(a['logp']-b['logp']))))
                # Exact expectation of scores of absent features. In a cold
                # start with no demand these coefficients have no descendants.
                if not item['s']['valid'].any() and not item['s']['history'].any():
                    b['dz'][[3,5,6,10,23]] = 0.
                if not item['s']['previous'].any():
                    b['dz'][20] = 0.
                scores.append(b['dz'])
                (self.net.score(item['s'], prev, b)*float(adv[i,t].sum()/n)).backward()
        if error > 1e-7:
            raise RuntimeError('behavior replay error')
        delta = np.asarray(scores).T @ adv.reshape(-1, 3024)/n
        if np.linalg.norm(self.net.base.grad.numpy()-delta.sum(1)) > 1e-5*max(1., np.linalg.norm(delta)):
            raise ArithmeticError('resource score mismatch')
        before = [p.detach().clone() for p in self.net.parameters()]
        temp = float(self.net.temperature)
        norms = []
        # Adapt the optimizer input scale separately from the reward and the
        # raw score. Positive block scalings preserve the sampled descent axis,
        # not unbiasedness of the *step*. Nothing is normalized per replica.
        for group, lr in zip(self.opt.param_groups, (.16, .0015)):
            group['lr'] = lr * temp
            active = [p for p in group['params'] if p.grad is not None]
            norm = (torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in active]))
                    if active else torch.zeros(()))
            if not torch.isfinite(norm):
                raise FloatingPointError('invalid gradient')
            norms.append(float(norm))
            if norm > 0:
                for p in active:
                    p.grad.div_(norm)
        self.opt.step()
        self.k += 1
        self.net.set_temperature(temperature(self.k))
        with torch.no_grad():
            diff = torch.cat([(p-o).flatten() for p,o in zip(self.net.parameters(), before)])
            displacement = float(torch.linalg.vector_norm(diff))
            if not math.isfinite(displacement) or any(not torch.isfinite(v).all()
                    for d in self.opt.state.values() for v in d.values() if torch.is_tensor(v)):
                raise FloatingPointError('invalid parameters or optimizer')
            g = self.opt.param_groups[0]['params'][0]
            m = self.opt.state[g]['exp_avg']
            update_share = float(.22*g.grad.norm()/m.norm().clamp_min(1e-20))
        return delta, dict(temperature=temp, replay=error, raw_norm=norms, displacement=displacement,
                           current_m_ratio=update_share, adv_rms=float(np.sqrt(np.mean(adv.sum(-1)**2))))


HORIZON = 3
BLOCKS = 4


def iterate(trial, dll, folder, args, live=None, previous=None, *, world=World, experiment=180):
    start = monotonic()
    step = trial.k+1
    stream, offset = divmod(step-1, BLOCKS)
    scene = uniform_seed(experiment, args.seed, stream, 0)
    # A separate copy keeps running past the scored branch endpoint. Its
    # identity is chosen before the four paths, never by performance.
    block = dict(start=HORIZON*offset, limit=HORIZON*BLOCKS, h=HORIZON,
                 carrier=uniform_seed(experiment, args.seed, step, 1)%4 if offset+1<BLOCKS else None)
    if offset == 0:
        if live is not None or previous is not None:
            raise ValueError('old state at cold start')
        live = world(dll, scene, block['limit'])
    with live:
        tracks, nxt, carry, audit = rollout(trial.net, dll, args.seed, step, block, live, previous)
    collection = monotonic()-start
    src = audit['start_metrics']
    new = audit['arrivals']
    n = len(tracks)
    assert new % n == 0
    cohort = new//n + src['pending']
    totals = [h[-1]['y']['delay']-src['delay'] for h in tracks]
    delta, diag = trial.learn(tracks, cohort)
    name = f'episode_{step:04d}.npz'
    stats = archive(folder/name, tracks)
    cost = stats['request_s'] + n*src['age']
    if not math.isclose(cost, sum(totals), abs_tol=.001, rel_tol=3e-8):
        raise ArithmeticError('settlement accounting')
    mean = cost / (cohort*n)
    path = trial.checkpoint(folder)
    row = dict(**diag, **stats, reward=-mean, mean_s=mean, arrivals=n*cohort, completed=n*cohort,
               new_arrivals=new, inherited=n*src['pending'], inherited_age_s=n*src['age'],
               total_delay_s=cost, individual=[v/cohort for v in totals], length=HORIZON*n,
               mean_replicas=stats['mean_k'], stream=stream, block=block, check=audit,
               step=step, seed=scene, checkpoint=path, utc=clock(), collection=collection,
               periods=HORIZON, seconds=monotonic()-start)
    return row, nxt, carry


def verify(trial, dll, folder, args):
    first, nxt, carry = iterate(trial, dll, folder, args)
    replica = Trial(args.seed+1, args.variant)
    state = torch.load(folder/first['checkpoint'], weights_only=True, map_location='cpu')
    replica.net.load_state_dict(state['net'])
    replica.opt.load_state_dict(state['optimizer'])
    replica.k = state['step']
    replay = folder/'duplicate'
    replay.mkdir()
    copy = nxt.fork()
    a, na, _ = iterate(trial, dll, folder, args, nxt, carry)
    b, nb, _ = iterate(replica, dll, replay, args, copy, carry)
    with na, nb:
        assert na.metrics() == nb.metrics()
    with np.load(folder/a['trace']) as x, np.load(replay/b['trace']) as y:
        for key in x.files:
            np.testing.assert_array_equal(x[key], y[key])
    torch.testing.assert_close(trial.net.state_dict(), replica.net.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(trial.opt.state_dict(), replica.opt.state_dict(), rtol=0, atol=0)
    result = dict(exact=True, physical_replay=True, first=first, second=a)
    json_data(folder/'verified.json', result)
    print(json.dumps(result), flush=True)


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['train180', 'verify180', 'evaluate180'])
    p.add_argument('--run', required=True)
    p.add_argument('--variant', choices=['gat', 'plain'], default='gat')
    p.add_argument('--seed', type=int, default=180001)
    p.add_argument('--updates', type=int, default=512)
    p.add_argument('--lanes', type=int, default=4)
    p.add_argument('--source')
    p.add_argument('--steps', type=int, nargs='+')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--periods', type=int, default=168)
    p.add_argument('--ablate', choices=['none','history','memory'], default='none')
    p.add_argument('--temp', type=float)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == 'evaluate180':
        from training.eval180 import evaluate
        return evaluate(args)
    if args.source or args.steps or args.seeds or args.temp is not None or args.ablate != 'none':
        p.error('no warm start or evaluation switches during training')
    if args.updates <= 0 or args.lanes != 4 or args.seed < 0:
        p.error('invalid sample settings')
    from training.eval180 import _directory
    folder = _directory(ROOT, args.run)
    dll = build_engine(output_dir=ROOT, study179=True)
    folder.mkdir()
    trial = Trial(args.seed, args.variant)
    trial.checkpoint(folder)
    manifest = dict(config=vars(args), version=subprocess.check_output(
        ['git','rev-parse','HEAD'], text=True).strip(), sources=snapshot_sources(),
        dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
        parameters=sum(p.numel() for p in trial.net.parameters()),
        init='random', started=clock(), fields=FIELDS, torch=str(torch.__version__))
    json_data(folder/'run.json', manifest)
    if args.command == 'verify180':
        return verify(trial, dll, folder, args)
    start = monotonic()
    count = 0
    live = previous = None
    for k in range(1, args.updates+1):
        row, live, previous = iterate(trial, dll, folder, args, live, previous)
        count += row['length']
        row.update(elapsed=monotonic()-start, deployments=count)
        json_data(folder/'updates.jsonl', row, True)
        json_data(folder/'latest.json', row)
        print(k, row['mean_s'], row['pending_peak'], row['mean_replicas'],
              row['replay'], int(row['elapsed']), flush=True)
    if live is not None:
        live.close()
    json_data(folder/'complete.json', dict(steps=trial.k, deployments=count,
                                          elapsed=monotonic()-start, ended=clock()))
