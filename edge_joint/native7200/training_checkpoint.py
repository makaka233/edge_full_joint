"""Atomic training checkpoints and strict source/physical identity checks.

Extracted from run_formal without changing serialization or recovery order.
Checkpoints remain tied to the exact source files and native library that
created them; this module does not migrate or rewrite historical states.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch

from .formal_demand import H
from .native_bridge import Runner, NATIVE_LIBRARY_PATH, SAMPLE_DTYPE
from .training_records import replay_from_storage
from .paths import PROJECT
from .configuration import SOURCE_FILES, CONTRACT


ROOT = PROJECT
SCHEMA = 'EXP112-P7-P8-native-formal-flow-v4-registered-arrival-law'
SOURCES = [*SOURCE_FILES, CONTRACT]


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def code_identity():
    out = {name: digest(ROOT / name) for name in SOURCES}
    out['artifacts/' + NATIVE_LIBRARY_PATH.name] = digest(NATIVE_LIBRARY_PATH)
    return out


class _ReplayPickler(pickle.Pickler):
    """Keep the packed stage records out of the in-memory pickle stream."""
    def reducer_override(self, obj):
        if (type(obj) is np.ndarray and obj.dtype == SAMPLE_DTYPE and obj.ndim == 1
                and obj.flags.c_contiguous and obj.flags.writeable and obj.size):
            # StrictS already packed the records. Torch writes this same memory
            # as a binary storage member, with no second full replay copy here.
            storage = torch.from_numpy(obj.view(np.uint8))
            return replay_from_storage, (storage, obj.dtype, len(obj))
        return NotImplemented


class _CheckpointPickle:
    # Per-save adapter. Never change the process-wide pickle registry.
    Pickler = _ReplayPickler


def save_learner(state, destination):
    torch.save(state, destination, pickle_module=_CheckpointPickle)


def save_cp(folder, seed, next_period, steps, mode, runstate, runner, *, keep=2):
    root = folder / f'seed{seed}_checkpoints'
    root.mkdir(exist_ok=True, parents=True)
    final = root / f'gs{next_period:05d}'
    if final.exists():
        raise RuntimeError('Refusing to overwrite a committed training checkpoint')
    tmp = Path(tempfile.mkdtemp(prefix='.pending_', dir=root))
    try:
        runner.save_physical(tmp / 'physical.bin')
        runstate['next_period'] = next_period
        runstate['python_rng'] = random.getstate()
        runstate['torch_rng'] = torch.get_rng_state()
        runstate['numpy_rng'] = np.random.get_state()
        save_learner(runstate, tmp / 'learner.pt')
        manifest = dict(
            schema=SCHEMA, seed=seed, next_period=next_period, total_periods=steps,
            lifecycle_mode=mode, arrival_mode=runstate['arrival_mode'],
            advance_chunk_seconds=runstate['advance_chunk_seconds'],
            code_sha256=code_identity(), physical_time=runner.time,
            physical_verify=runner.verify(),
            files={name: digest(tmp / name) for name in ['physical.bin', 'learner.pt']},
        )
        if manifest['physical_verify']['code'] != 0:
            raise RuntimeError('Physical conservation failure')
        (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        tmp.rename(final)
        for old in sorted(root.glob('gs[0-9]*'))[:-keep]:
            shutil.rmtree(old)
        return final
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_cp(path, seed, steps, mode, arrival_mode, advance_chunk_seconds):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if (manifest['schema'], manifest['seed'], manifest['total_periods'], manifest['lifecycle_mode']) != (SCHEMA, seed, steps, mode):
        raise RuntimeError('Checkpoint identity mismatch')
    if manifest.get('arrival_mode') != arrival_mode:
        raise RuntimeError('Checkpoint arrival-law identity mismatch')
    if manifest.get('advance_chunk_seconds') != advance_chunk_seconds:
        raise RuntimeError('Checkpoint physical-call partition mismatch')
    if manifest['code_sha256'] != code_identity():
        raise RuntimeError('Code/physical input changed since checkpoint')
    for name, sha in manifest['files'].items():
        if digest(path / name) != sha:
            raise RuntimeError('Checkpoint file corrupted: ' + name)
    # Only use self-generated, trusted pickled project states.
    state = torch.load(path / 'learner.pt', map_location='cpu', weights_only=False)
    runner = Runner('A')
    runner.restore_physical(path / 'physical.bin')
    if abs(runner.time - state['next_period'] * H) > 1e-8:
        raise RuntimeError('Physical clock split-brain')
    if runner.verify()['code'] != 0:
        raise RuntimeError('Restored physical state invalid')
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    np.random.set_state(state['numpy_rng'])
    return state, runner
