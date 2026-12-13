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
SPEC = importlib.util.spec_from_file_location('native_entry_under_test', ROOT / 'main.py')
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


def test_city_uses_an_explicit_process_local_profile(monkeypatch):
    monkeypatch.setenv('EDGE_CITY_RESOURCE', '91')
    assert 'EDGE_CITY_RESOURCE' not in entry.environment()
    with patch.object(entry.subprocess, 'call', return_value=0) as run:
        assert entry.main(['city-review', '--input', 'x', '--output', 'runs/results/city/fresh']) == 0
        assert run.call_args.args[0][5] == 'comparison.city_review'
    assert os.environ['EDGE_CITY_RESOURCE'] == '91'


def test_city_dry_run_selects_resources_without_advancing(capsys):
    entry.main(['city-check','--city-key','6201','--seed','5101','--dry-run',
                '--output','runs/results/city/fresh'])
    p = json.loads(capsys.readouterr().out)
    assert p['city_resource']=='6201' and p['command'][5]=='simulation.city_check'
    assert p['physical_execution_possible']


def test_city_ready_is_an_explicit_zero_event_preset(capsys, tmp_path, monkeypatch):
    entry.main(['city-ready','--dry-run'])
    p = json.loads(capsys.readouterr().out)
    assert p['city_resource'] == '16043' and p['city_profile'] == 'regional'
    assert p['command'][-1] == '--ready' and not p['physical_execution_possible']
    monkeypatch.setattr(entry, 'RESULTS', tmp_path)
    saved = tmp_path/'existing.json'
    saved.write_text('{}')
    for flags in (['--city-profile','compact'], ['--city-key','0'], ['--output',str(saved)]):
        with pytest.raises(SystemExit, match='2'):
            entry.main(['city-ready', *flags])
    assert saved.read_text() == '{}'


@pytest.mark.parametrize('action', ['train', 'prepare', 'check', 'resume', 'evaluate', 'audit-config'])
def test_help_never_imports_or_executes_simulator(action):
    before = set(sys.modules)
    with patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with pytest.raises(SystemExit) as stopped:
            entry.main([action, '--help'])
    assert stopped.value.code == 0
    assert not ({'simulation.environment', 'torch', 'numpy', 'training.trainer'} & (set(sys.modules) - before))


def test_status_never_dispatches_and_retains_blocked_identity():
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value=''), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['status']) == 0
    result = json.loads(stream.getvalue())
    assert result['acceptance_status'] == 'UNVERIFIED_BACKUP_BLOCKED'
    assert 'not rerun by status' in result['windows_validation']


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
    assert preview['command'][4:6] == ['-m', 'training.trainer']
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


def test_windows_preflight_delegates_to_resource_entry_without_native_load(monkeypatch):
    monkeypatch.setattr(entry, 'WINDOWS', True)
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', return_value=0) as child:
        assert entry.main(['preflight']) == 0
    assert 'simulation.native.preflight' in child.call_args.args[0]


def test_evaluation_d_flag_is_not_abbreviated_dry_run():
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['--dry-run', 'evaluate', '--d', 'late', '--checkpoint', 'example.pt',
                               '--output', 'runs/results/PROJECT_SIMPLIFY_20261212/eval.json']) == 0
    command = json.loads(stream.getvalue())['command']
    assert command[command.index('--d') + 1] == 'late'


def test_explicit_build_directory_only_changes_child_environment(tmp_path):
    before = dict(os.environ)
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['--build-dir', str(tmp_path), '--dry-run', 'train',
                               '--output', 'runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/preview']) == 0
    result = json.loads(stream.getvalue())
    assert result['native_build_directory'] == str(tmp_path)
    assert dict(os.environ) == before


def test_config_audit_needs_no_native_binary_and_defaults_to_stdout(tmp_path):
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', return_value=0) as child:
        assert entry.main(['--build-dir', str(tmp_path / 'no_binary'), 'audit-config']) == 0
    assert 'simulation.native.configuration' in child.call_args.args[0]
    assert '--output' not in child.call_args.args[0]
    assert not (tmp_path / 'no_binary').exists()


def test_config_audit_report_has_normal_output_protection(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, 'RESULTS', tmp_path)
    output = tmp_path / 'audit.json'
    output.write_text('old report', encoding='utf-8')
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with pytest.raises(SystemExit) as stopped:
            entry.main(['audit-config', '--output', str(output)])
    assert stopped.value.code == 2
    assert output.read_text(encoding='utf-8') == 'old report'


def test_config_audit_preview_has_no_physical_execution():
    stream = io.StringIO()
    with patch.object(entry, 'git', return_value='test-sha'), patch.object(entry.subprocess, 'call', side_effect=AssertionError('executed')):
        with contextlib.redirect_stdout(stream):
            assert entry.main(['--dry-run', 'audit-config']) == 0
    assert json.loads(stream.getvalue())['physical_execution_possible'] is False
