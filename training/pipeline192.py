"""Isolated, paired timing of the unmodified H3 training loop.

Run with study192 speed pipeline. Solver, sampling and rollout functions
are the ordinary learn192 functions. Only this process injects a World and
an exclusive output directory, and records gradients without changing them.
"""
from collections import defaultdict
from contextlib import contextmanager
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from simulation import world192 as original
from simulation.world192 import OUT, ROOT, revision
from training import learn192 as train
from training.run192 import write
from training.speed192 import read, sha, sources


ORDER = ((192961, ('original', 'solo')), (192962, ('solo', 'original')))
UPDATES, PAIRS, STEPS, WORKERS = 6, 2, 12, 4
EPISODES = UPDATES*2*PAIRS
TIMERS = {'seconds', 'rollouts', 'cumulative', 'wall_s', 'actor_s', 'engine_s'}


def arguments(seed, mode):
    return ['--run', f'pipeline_{seed}_{mode}', '--seed', str(seed),
            '--steps', str(STEPS), '--pairs', str(PAIRS), '--updates', str(UPDATES),
            '--workers', str(WORKERS), '--metered', '--context', '--extend']


def libraries():
    """Only use existing, fingerprinted libraries. No compilation or restore."""
    known = read(OUT/'speed_solo_a'/'build.json')
    old = OUT/'native'/known['default']
    fast = OUT/known['solo']
    base = read(old.with_suffix('.json'))
    candidate = read(fast.parent/'manifest.json')
    inputs = sources()
    if (candidate != known['manifest'] or candidate['inputs']['files'] != inputs
            or base['source'] != {k: v for k, v in inputs.items() if '/' not in k}
            or sha(old) != base['sha'] or base['sha'] != known['default_sha']
            or sha(fast) != candidate['sha']):
        raise ArithmeticError('native inputs differ from the verified replay')
    spec = importlib.util.spec_from_file_location('_pipeline_world192', original.__file__)
    alternate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alternate)
    alternate.compile_lib = lambda: fast
    modules = dict(original=original, solo=alternate)
    builds = {}
    for name, path, manifest in (('original', old, base), ('solo', fast, candidate)):
        loaded = Path(modules[name].load()._name)
        if loaded.resolve() != path.resolve() or sha(loaded) != manifest['sha']:
            raise ArithmeticError('loaded library does not match manifest')
        builds[name] = dict(filename=path.relative_to(OUT).as_posix(), sha=manifest['sha'],
                            build=manifest)
    if original.load()._handle == alternate.load()._handle:
        raise ArithmeticError('shared handle')
    return modules, builds


def scripts():
    files = [ROOT/'training'/f'{name}.py' for name in
             ('deployment', 'run192', 'learn192', 'agent192', 'forecast192',
              'noise192', 'management192', 'speed192', 'pipeline192')]
    files += [ROOT/'simulation'/f'{name}.py' for name in ('world192', 'catalog192')]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


class Recorder:
    """Observe the actual tensors before returning them to the same caller."""
    def __init__(self):
        self.gradients = defaultdict(list)
        self.boundaries = {}

    def record(self, name, value):
        self.gradients[name].append(value.detach().clone())

    def world(self, engine):
        # Index the two arms without relying on thread scheduling. This
        # factory is called from each rollout under the original worker pool.
        from threading import local
        thread = local()
        rollout = train.rollout

        def tracked(estate, external, actor, fore, resp, update, arm, args):
            thread.key = f'{update:05d}_{estate.index}_{arm}'
            self.boundaries[thread.key] = []
            return rollout(estate, external, actor, fore, resp, update, arm, args)

        class Checked(engine.World):
            def advance(w, *args, **kwargs):
                if w.lib._handle != engine.load()._handle:
                    raise ArithmeticError('rollout used the wrong engine')
                result = super().advance(*args, **kwargs)
                # All normal ledger fields are already saved by learn192.
                # Hash additional transitory state at each deployment boundary.
                digest = hashlib.sha256()
                for a in (w.residual, w.pins, w.cached, w.digest, w.last[0], w.last[1]):
                    digest.update(a)
                self.boundaries[thread.key].append(digest.hexdigest())
                return result
        return Checked, tracked

    @contextmanager
    def inject(self, engine, start):
        """Scoped to a standalone benchmark. The worker pool closes before exit."""
        world, rollout = self.world(engine)
        score, paired, optimize, forecast = (train.grad, train.paired_gradient, train.optimize,
                                              train.forecast_step)

        def grad(actor):
            result = score(actor)
            self.record('policy_score', result)
            return result

        def pair(*args):
            result = paired(*args)
            self.record('pair_gradient', result[0])
            return result

        def direction(*args):
            result = optimize(*args)
            self.record('direction', result[0])
            return result

        def predict(net, opt, episodes, repeat):
            def observe(opt, args, kwargs):
                for name, p in net.named_parameters():
                    self.record('forecast_clipped_'+name, p.grad)
            handles = [opt.register_step_pre_hook(observe)]
            try:
                for name, p in net.named_parameters():
                    handles.append(p.register_hook(
                        lambda g, k=name: self.record('forecast_raw_'+k, g)))
                return forecast(net, opt, episodes, repeat)
            finally:
                for h in handles:
                    h.remove()

        with patch.multiple(train, World=world, rollout=rollout, start=start, grad=grad,
                            paired_gradient=pair, optimize=direction, forecast_step=predict):
            yield

    def save(self, folder):
        expected = dict(policy_score=UPDATES*PAIRS*STEPS, pair_gradient=UPDATES*PAIRS,
                        direction=UPDATES)
        names = {k[13:] for k in self.gradients if k.startswith('forecast_raw_')}
        if not names:
            raise ArithmeticError('forecast gradients absent')
        for name in names:
            for kind in ('raw', 'clipped'):
                expected[f'forecast_{kind}_{name}'] = UPDATES*4
        if {k: len(v) for k, v in self.gradients.items()} != expected:
            raise ArithmeticError('gradient count')
        if len(self.boundaries) != EPISODES or any(len(v) != STEPS for v in self.boundaries.values()):
            raise ArithmeticError('incomplete boundary capture')
        write(folder/'boundaries.json', self.boundaries)
        with (folder/'gradients.npz').open('xb') as f:
            np.savez(f, **{k: torch.stack(v).numpy() for k, v in self.gradients.items()})


def run_one(parent, seed, mode, engine, builds):
    folder = parent/f'{seed}_{mode}'
    folder.mkdir()
    argv = arguments(seed, mode)
    hashes = scripts()
    version = revision()
    dll = Path(engine.load()._name)
    if sha(dll) != builds[mode]['sha']:
        raise ArithmeticError('engine fingerprint')

    def begin(args):
        # Prefix masks and flow feature generation continue to use the default
        # binary. Only the continuous World is assigned the alternative build.
        write(folder/'run.json', dict(revision=version, argv=argv, launcher=sys.argv,
              parsed=vars(args), time=time.time(), scripts=hashes, kernel=mode,
              dll=dll.name, world=builds[mode], prefix_and_flow=builds['original'],
              torch_version=str(torch.__version__), numpy_version=np.__version__))
        return folder

    print('fresh pipeline', seed, mode, dll.name, flush=True)
    recorder = Recorder()
    with recorder.inject(engine, begin):
        train.main(argv)
    if train.World is not original.World or scripts() != hashes or sha(dll) != builds[mode]['sha']:
        raise ArithmeticError('unexpected driver or native change')
    recorder.save(folder)  # outside the ordinary training wall timer
    return folder


def digest(value):
    """Canonical tensor and field bytes, independent of ZIP container metadata."""
    state = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        if isinstance(x, np.ndarray):
            if x.dtype.kind not in 'buif' or not np.isfinite(x).all():
                raise ArithmeticError('nonfinite or unsupported array')
            state.update(repr((x.dtype.str, x.shape)).encode())
            state.update(x.tobytes())
        elif isinstance(x, dict):
            state.update(b'{')
            for k in sorted(x, key=repr):
                add(k)
                add(x[k])
            state.update(b'}')
        elif isinstance(x, (list, tuple)):
            state.update(b'[')
            for y in x:
                add(y)
            state.update(b']')
        else:
            state.update(json.dumps(x, allow_nan=False).encode()+b';')

    add(value)
    return state.hexdigest()


def rows(folder, name):
    return [json.loads(line) for line in (folder/(name+'.jsonl')).read_text('utf8').splitlines()]


def audit(folder, seed):
    episodes, updates = rows(folder, 'episodes'), rows(folder, 'updates')
    if len(episodes) != EPISODES or len(updates) != UPDATES:
        raise ArithmeticError('incomplete pipeline')
    if any(u['update'] != i or not u['delta'] > 0 for i, u in enumerate(updates, 1)):
        raise ArithmeticError('missing real update')
    def without_time(records):
        return [{k: v for k, v in r.items() if k not in TIMERS} for r in records]

    result = dict(episodes=digest(without_time(episodes)), updates=digest(without_time(updates)),
                  boundaries=digest(read(folder/'boundaries.json')), checkpoints={}, arrays={})
    for i in range(UPDATES+1):
        state = torch.load(folder/f'w{i:05d}.pt', weights_only=True, map_location='cpu')
        if state['seed'] != seed or state['update'] != i:
            raise ArithmeticError('wrong checkpoint')
        result['checkpoints'][str(i)] = {k: digest(v) for k, v in state.items()}
    files = ['gradients.npz']
    files.extend(f"e{r['update']:05d}_{r['index']}_{r['arm']}.npz" for r in episodes)
    if len(set(files)) != EPISODES+1:
        raise ArithmeticError('duplicate rollout')
    for filename in files:
        with np.load(folder/filename, allow_pickle=False) as data:
            result['arrays'][filename] = {k: digest(data[k]) for k in data.files}
    timing = dict(wall=read(folder/'summary.json')['wall'],
                  update_s=[r['seconds'] for r in updates],
                  rollout_s=[r['rollouts'] for r in updates],
                  thread_engine_s=sum(r['engine_s'] for r in episodes),
                  thread_actor_s=sum(r['actor_s'] for r in episodes),
                  requests=sum(r['requests'] for r in episodes),
                  peak=max(r['backlog'] for r in episodes))
    write(folder/'checksums.json', result)
    return result, timing


def compare(parent, seed, folders):
    checks, timing = {}, {}
    for mode, folder in folders.items():
        checks[mode], timing[mode] = audit(folder, seed)
    for k in checks['original']:
        if checks['original'][k] != checks['solo'][k]:
            raise ArithmeticError(f'{seed}: mismatch in {k}, inspect both checksums.json files')
    a, b = timing['original'], timing['solo']
    paired = dict(seed=seed, order=list(folders), matched=True, common_digest=digest(checks['solo']),
                  timing=timing, speedup=a['wall']/b['wall'], reduction=1.-b['wall']/a['wall'],
                  solo_faster=sum(x > y for x, y in zip(a['update_s'], b['update_s'])))
    write(parent/f'paired_{seed}.json', paired)
    return paired


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    if not args.run.startswith('pipeline_') or not args.run.isidentifier():
        parser.error('use a new pipeline_* identifier')
    if train.World is not original.World:
        raise RuntimeError('requires an isolated process using the default World')
    engines, builds = libraries()
    parent = OUT/args.run
    parent.mkdir()
    python_files = scripts()
    write(parent/'run.json', dict(revision=revision(), time=time.time(), argv=sys.argv,
          scripts=python_files, libraries=builds, order=ORDER, updates_per_unit=UPDATES,
          pairs=PAIRS, workers=WORKERS, steps=STEPS, timer='learn192 summary.wall',
          instrumentation='same boundary hashes and gradient copies in both arms'))
    old_threads = torch.get_num_threads()
    deterministic = torch.get_deterministic_debug_mode()
    paired = []
    try:
        with torch.random.fork_rng(devices=[]):
            for seed, order in ORDER:
                folders = {mode: run_one(parent, seed, mode, engines[mode], builds) for mode in order}
                paired.append(compare(parent, seed, folders))
                print('matched seed', seed, paired[-1]['speedup'], flush=True)
    finally:
        torch.set_num_threads(old_threads)
        torch.set_deterministic_debug_mode(deterministic)
    if scripts() != python_files or train.World is not original.World or libraries()[1] != builds:
        raise ArithmeticError('verification inputs changed')
    original_s, solo_s = [sum(p['timing'][k]['wall'] for p in paired) for k in ('original', 'solo')]
    summary = dict(original_s=original_s, solo_s=solo_s, speedup=original_s/solo_s,
                   reduction=1.-solo_s/original_s, matched=True, updates=UPDATES*len(paired)*2,
                   deployments=EPISODES*STEPS*len(paired)*2, solo_faster=sum(p['solo_faster'] for p in paired),
                   requests_per_mode=sum(p['timing']['original']['requests'] for p in paired))
    write(parent/'summary.json', dict(**summary, paired=paired))
    print('verified pipeline', summary, flush=True)
