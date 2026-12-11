"""Entry-only regression: no native imports, physical events or training."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('native_entry_under_test', ROOT / 'scripts/native_7200s.py')
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


@pytest.mark.parametrize('action', ['train', 'prepare', 'check', 'resume', 'evaluate'])
def test_help_never_imports_or_executes_simulator(action):
    before = set(sys.modules)
    with patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with pytest.raises(SystemExit) as stopped:
            entry.main([action, '--help'])
    assert stopped.value.code == 0
    assert not ({'native_bridge', 'torch', 'numpy', 'run_formal'} & (set(sys.modules) - before))


def test_status_never_dispatches_and_retains_blocked_identity():
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value=''), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['status']) == 0
    result = json.loads(stream.getvalue())
    assert result['acceptance_status'] == 'UNVERIFIED_BACKUP_BLOCKED'
    assert result['windows_validation'] == 'NOT_COMPLETED'


def test_dry_run_has_no_output_or_environment_side_effects(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, 'RESULTS', tmp_path)
    output = tmp_path / 'experiment' / 'dry_run_must_not_exist'
    assert not output.exists()
    before = dict(os.environ)
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['--dry-run', 'train', '--seeds', '13', '--steps', '2', '--output', str(output)]) == 0
    preview = json.loads(stream.getvalue())
    assert preview['command'][4] == str(entry.SOURCE / 'accelerated/run_formal.py')
    assert preview['cwd'] == str(ROOT)
    assert preview['output'] == str(output)
    assert not output.exists()
    assert dict(os.environ) == before


@pytest.mark.parametrize('options', [[], ['--output', '../outside'], ['--output', 'runs/results'],
                                   ['--output', 'runs/results/a', '--output', 'runs/results/b']])
def test_output_rejects_ambiguous_or_unscoped_paths(options):
    with pytest.raises(ValueError):
        entry.command_for('train', options)


def test_new_training_does_not_overwrite_existing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, 'RESULTS', tmp_path)
    output = tmp_path / 'existing'
    output.mkdir()
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with pytest.raises(SystemExit) as stopped:
            entry.main(['train', '--output', str(output)])
    assert stopped.value.code == 2


def test_resume_cannot_silently_start_fresh():
    with pytest.raises(ValueError, match='requires --resume'):
        entry.command_for('resume', ['--output', 'runs/results/PROJECT_SIMPLIFY_20261212/resumed'])


@pytest.mark.parametrize('abbreviated', ['--out', '--out=../outside', '--res'])
def test_child_parser_abbreviations_cannot_bypass_entry_protection(abbreviated):
    with pytest.raises(ValueError, match='full --output'):
        entry.command_for('train', ['--output', 'runs/results/safe', abbreviated, '../outside'])


def test_checked_output_is_the_absolute_path_passed_to_child(monkeypatch):
    monkeypatch.setattr(entry, 'RESULTS', Path.home() / 'entry_tests_not_created')
    command, _, output = entry.command_for('train', ['--output=~/entry_tests_not_created/new_run'])
    assert command[command.index('--output') + 1] == str(output)
    assert output == (Path.home() / 'entry_tests_not_created/new_run').resolve()


def test_windows_preflight_cannot_report_linux_memory_as_ready(monkeypatch):
    monkeypatch.setattr(entry, 'WINDOWS', True)
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with pytest.raises(SystemExit) as stopped:
            entry.main(['preflight'])
    assert stopped.value.code == 2


def test_evaluation_d_flag_is_not_abbreviated_dry_run():
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['--dry-run', 'evaluate', '--d', 'late', '--checkpoint', 'example.pt',
                               '--output', 'runs/results/PROJECT_SIMPLIFY_20261212/eval.json']) == 0
    command = json.loads(stream.getvalue())['command']
    assert command[command.index('--d') + 1] == 'late'
