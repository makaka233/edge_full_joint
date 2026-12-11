"""Checkpoint engineering contracts using explicit fake physical state.

No Runner is constructed and no physical GS is advanced by these tests.
The tiny Torch states are generated here, not historical model evidence.
"""
from __future__ import annotations
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS

import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

ROOT=PROJECT
from edge_joint.native7200 import training_checkpoint as checkpoint


TEST_IDENTITY = {
    'run_formal.py': 'test-only-original-entry-hash',
    'training_checkpoint.py': 'test-only-checkpoint-helper-hash',
    'training_records.py': 'test-only-record-helper-hash',
}


class FakePhysical:
    """File/clock double; intentionally implements no physical execution."""

    def __init__(self, scenario='A', *, time=7200., code=0):
        assert scenario == 'A'
        self.time = time
        self.code = code

    def save_physical(self, path):
        Path(path).write_text(json.dumps({'fake_test_clock': self.time}))

    def restore_physical(self, path):
        self.time = json.loads(Path(path).read_text())['fake_test_clock']

    def verify(self):
        return {'code': self.code}


@pytest.fixture(autouse=True)
def preserve_process_rngs():
    before = random.getstate(), torch.get_rng_state(), np.random.get_state()
    yield
    random.setstate(before[0])
    torch.set_rng_state(before[1])
    np.random.set_state(before[2])


@pytest.fixture
def saved_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, 'code_identity', lambda: dict(TEST_IDENTITY))
    monkeypatch.setattr(checkpoint, 'Runner', FakePhysical)
    state = {
        'arrival_mode': 'source-thinning', 'advance_chunk_seconds': 300,
        'test_tensor': torch.tensor([1., 2.]),
        'test_array': np.array([3, 4], dtype=np.int64),
    }
    folder = checkpoint.save_cp(tmp_path, 13, 1, 8, 'variable', state, FakePhysical())
    return folder, state


def load(folder):
    return checkpoint.load_cp(folder, 13, 8, 'variable', 'source-thinning', 300)


def write_manifest(folder, value):
    (folder / 'manifest.json').write_text(json.dumps(value, indent=2) + '\n')


def fail_if_deserialized(*args, **kwargs):
    raise AssertionError('Identity/integrity rejection must precede deserialization')


def test_source_identity_includes_extracted_runtime_modules():
    identity = checkpoint.code_identity()
    for filename in ('run_formal.py', 'training_checkpoint.py', 'training_records.py'):
        relative = 'edge_joint/native7200/' + filename
        assert relative in checkpoint.SOURCES
        assert identity[relative] == checkpoint.digest(PACKAGE / filename)
    assert identity['artifacts/' + checkpoint.NATIVE_LIBRARY_PATH.name] == checkpoint.digest(checkpoint.NATIVE_LIBRARY_PATH)


def test_atomic_checkpoint_restores_state_and_all_process_rngs(saved_checkpoint):
    folder, state = saved_checkpoint
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['physical_time'] == 7200.
    assert manifest['physical_verify'] == {'code': 0}
    assert manifest['code_sha256'] == TEST_IDENTITY
    assert all(checkpoint.digest(folder / name) == sha for name, sha in manifest['files'].items())
    assert not list(folder.parent.glob('.pending_*'))

    expected = random.random(), torch.rand(3), np.random.random(3)
    # Consume more random values to ensure loading actually restores them.
    random.random(), torch.rand(4), np.random.random(4)
    restored, runner = load(folder)
    assert runner.time == 7200.
    assert restored['next_period'] == 1
    assert torch.equal(restored['test_tensor'], state['test_tensor'])
    assert np.array_equal(restored['test_array'], state['test_array'])
    assert random.random() == expected[0]
    assert torch.equal(torch.rand(3), expected[1])
    assert np.array_equal(np.random.random(3), expected[2])


@pytest.mark.parametrize(('field', 'value', 'message'), [
    ('schema', 'other-schema', 'Checkpoint identity mismatch'),
    ('seed', 17, 'Checkpoint identity mismatch'),
    ('total_periods', 168, 'Checkpoint identity mismatch'),
    ('lifecycle_mode', 'stable', 'Checkpoint identity mismatch'),
    ('arrival_mode', 'poisson-batched', 'arrival-law identity mismatch'),
    ('advance_chunk_seconds', 0, 'physical-call partition mismatch'),
    ('code_sha256', {'run_formal.py': 'different'}, 'Code/physical input changed'),
])
def test_identity_guard_precedes_model_loading(saved_checkpoint, monkeypatch, field, value, message):
    folder, _ = saved_checkpoint
    manifest = json.loads((folder / 'manifest.json').read_text())
    manifest[field] = value
    write_manifest(folder, manifest)
    monkeypatch.setattr(checkpoint.torch, 'load', fail_if_deserialized)
    monkeypatch.setattr(checkpoint, 'Runner', fail_if_deserialized)
    with pytest.raises(RuntimeError, match=message):
        load(folder)


@pytest.mark.parametrize('filename', ['physical.bin', 'learner.pt'])
def test_tampered_member_rejected_before_loading(saved_checkpoint, monkeypatch, filename):
    folder, _ = saved_checkpoint
    with (folder / filename).open('ab') as stream:
        stream.write(b'test-only-corruption')
    monkeypatch.setattr(checkpoint.torch, 'load', fail_if_deserialized)
    monkeypatch.setattr(checkpoint, 'Runner', fail_if_deserialized)
    with pytest.raises(RuntimeError, match='Checkpoint file corrupted: ' + filename):
        load(folder)


def test_pre_extraction_identity_is_neither_rewritten_nor_accepted(saved_checkpoint, monkeypatch):
    folder, _ = saved_checkpoint
    manifest = json.loads((folder / 'manifest.json').read_text())
    # A synthetic old manifest lacks the newly executing source modules.
    manifest['code_sha256'] = {'run_formal.py': TEST_IDENTITY['run_formal.py']}
    write_manifest(folder, manifest)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    monkeypatch.setattr(checkpoint.torch, 'load', fail_if_deserialized)
    with pytest.raises(RuntimeError, match='Code/physical input changed'):
        load(folder)
    assert before == {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.parametrize('failure', ['physical_write', 'learner_write', 'conservation'])
def test_failed_save_keeps_previous_checkpoint_and_removes_pending(saved_checkpoint, monkeypatch, failure):
    previous, state = saved_checkpoint
    before = {path.name: path.read_bytes() for path in previous.iterdir()}
    runner = FakePhysical(time=14400.)

    def fail_write(*args, **kwargs):
        raise OSError('test-only interrupted write')

    if failure == 'physical_write':
        monkeypatch.setattr(runner, 'save_physical', fail_write)
    elif failure == 'learner_write':
        monkeypatch.setattr(checkpoint.torch, 'save', fail_write)
    else:
        runner.code = 1
    with pytest.raises((OSError, RuntimeError)):
        checkpoint.save_cp(previous.parent.parent, 13, 2, 8, 'variable', state, runner)
    assert sorted(path.name for path in previous.parent.iterdir()) == ['gs00001']
    assert before == {path.name: path.read_bytes() for path in previous.iterdir()}


def test_committed_checkpoint_cannot_be_overwritten(saved_checkpoint):
    folder, state = saved_checkpoint
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with pytest.raises(RuntimeError, match='Refusing to overwrite'):
        checkpoint.save_cp(folder.parent.parent, 13, 1, 8, 'variable', state, FakePhysical())
    assert before == {path.name: path.read_bytes() for path in folder.iterdir()}


def test_original_two_checkpoint_retention_occurs_after_commit(saved_checkpoint):
    folder, state = saved_checkpoint
    root = folder.parent.parent
    for gs in (2, 3):
        checkpoint.save_cp(root, 13, gs, 8, 'variable', state, FakePhysical(time=gs * 7200.))
    assert sorted(path.name for path in folder.parent.iterdir()) == ['gs00002', 'gs00003']


@pytest.mark.parametrize('failure', ['clock', 'conservation'])
def test_restored_physical_state_must_match_clock_and_conserve(saved_checkpoint, monkeypatch, failure):
    folder, _ = saved_checkpoint

    class InvalidRestore(FakePhysical):
        def restore_physical(self, path):
            super().restore_physical(path)
            if failure == 'clock':
                self.time += 1.
            else:
                self.code = 1

    monkeypatch.setattr(checkpoint, 'Runner', InvalidRestore)
    message = 'Physical clock split-brain' if failure == 'clock' else 'Restored physical state invalid'
    with pytest.raises(RuntimeError, match=message):
        load(folder)
