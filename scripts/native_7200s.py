"""Discovery and dispatch entry for the native 7200s research candidate.

Help, status and --dry-run use only the standard library, never create output
directories, load the simulator, install packages or advance physical time.
Actual commands delegate to existing source; this is not a new training engine.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / 'edge_joint/native7200'
CONFIG = PROJECT / 'configs/native7200'
RESULTS = PROJECT / 'runs/results'
WINDOWS_RESULTS = RESULTS / 'NATIVE_7200S_WINDOWS'
WINDOWS = os.name == 'nt'
COMMANDS = {
    'train': 'edge_joint.native7200.run_formal',
    'resume': 'edge_joint.native7200.run_formal',
    'train-safe': 'edge_joint.native7200.restartable_train',
    'evaluate': 'edge_joint.native7200.evaluate_formal',
}


def git(*args):
    result = subprocess.run(['git', *args], cwd=PROJECT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    return result.stdout.strip() if result.returncode == 0 else None


def build_directory(override=None):
    configured = override or os.environ.get('FAST_NATIVE_BUILD_DIR')
    if configured:
        return Path(configured).expanduser().resolve()
    return RESULTS / 'NATIVE7200_BUILD'


def status(build_dir=None):
    contract_path = CONFIG / 'contract.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8')) if contract_path.is_file() else {}
    library = build_directory(build_dir) / ('fast_exact.dll' if WINDOWS else 'libfast_exact.so')
    return {
        'project_root': str(PROJECT), 'branch': git('branch', '--show-current'),
        'commit': git('rev-parse', 'HEAD'),
        'tracked_changes': (git('diff', 'HEAD', '--name-only') or '').splitlines(),
        'candidate_untracked_files': (git('ls-files', '--others', '--exclude-standard',
                                        SOURCE.relative_to(PROJECT).as_posix()) or '').splitlines(),
        'candidate_source': str(SOURCE),
        'source_reference_commit': contract.get('source_reference_commit'),
        'configuration_contract': str(contract_path),
        'acceptance_status': 'UNVERIFIED_BACKUP_BLOCKED',
        'windows_validation': 'BASIC_SCOPE_RECORDED_IN_RESEARCH_REPORT; not rerun by status',
        'windows_validation_report': 'research/PROJECT_CORE_CONSOLIDATION_20261212/AI_RESEARCH_REVIEW.md',
        'native_build_manifest': str(library.parent / 'build_manifest.json'),
        'native_build_manifest_exists': (library.parent / 'build_manifest.json').is_file(),
        'python': sys.version.split()[0], 'executable': sys.executable,
        'native_library': str(library), 'native_library_exists': library.is_file(),
        'portable_build_adapter_exists': (SOURCE / 'build_native.py').is_file(),
        'models_distributed_with_source': False,
        'note': 'File existence does not prove loading, physical parity, or training readiness.',
    }


def environment(build_dir=None):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(PROJECT), env.get('PYTHONPATH', '')])
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(key, '1')
    env['PYTHONUTF8'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['FAST_NATIVE_BUILD_DIR'] = str(build_directory(build_dir))
    env.setdefault('ZIG_GLOBAL_CACHE_DIR', str(WINDOWS_RESULTS / 'compiler_cache/global'))
    env.setdefault('ZIG_LOCAL_CACHE_DIR', str(WINDOWS_RESULTS / 'compiler_cache/local'))
    return env


def option_value(options, flag):
    values = []
    for i, token in enumerate(options):
        if token == flag:
            if i + 1 == len(options) or options[i + 1].startswith('--'):
                raise ValueError(f'{flag} needs a value')
            values.append(options[i + 1])
        elif token.startswith(flag + '='):
            values.append(token.split('=', 1)[1])
    if len(values) > 1:
        raise ValueError(f'Repeated {flag} is ambiguous')
    return values[0] if values else None


def output_path(options):
    value = option_value(options, '--output')
    if not value:
        raise ValueError('Specify --output runs/results/<EXPERIMENT_ID>/...')
    requested = Path(value).expanduser()
    path = (requested if requested.is_absolute() else PROJECT / requested).resolve()
    if not path.is_relative_to(RESULTS.resolve()) or path == RESULTS.resolve():
        raise ValueError('Output must be beneath runs/results/<EXPERIMENT_ID>/')
    return path


def canonical_option(options, flag, value):
    """Pass the same resolved path we checked, including expanded ~ paths."""
    result = []
    skip = False
    for token in options:
        if skip:
            skip = False
        elif token == flag:
            result.extend([flag, str(value)])
            skip = True
        elif token.startswith(flag + '='):
            result.extend([flag, str(value)])
        else:
            result.append(token)
    return result


def command_for(action, options, build_dir=None):
    """Construct only; caller decides whether to execute. No filesystem writes."""
    # Reject stale research invocations before the launcher can preview them as runnable.
    study_flags = {
        'env-d': {'--output', '--preflight', '--probe', '--run', '--review', '--urban-dst'},
        'env-urban': {'--output', '--plan', '--holdout', '--review'},
        'audit-parameters': {'--output', '--portable', '--review'},
        'audit-d-score': {'--output', '--physics-from', '--reuse-references'},
    }
    for token in options:
        key = token.split('=', 1)[0]
        if key.startswith('--') and len(key) > 2:
            if any(flag.startswith(key) and flag != key for flag in ('--output', '--resume')):
                raise ValueError('Use full --output and --resume names, not abbreviated flags')
            if action in study_flags and key not in study_flags[action]:
                raise ValueError(f'Unsupported {action} option {key}')
    python = [sys.executable, '-X', 'utf8', '-u']
    env = environment(build_dir)
    output = None
    if action == 'prepare':
        if option_value(options, '--output-dir'):
            raise ValueError('Use the launcher --build-dir option to select one consistent build directory')
        command = python + ['-m', 'edge_joint.native7200.build_native',
                            '--output-dir', env['FAST_NATIVE_BUILD_DIR']]
        compiler = WINDOWS_RESULTS / 'toolchain/ziglang/zig.exe'
        if WINDOWS and compiler.is_file() and option_value(options, '--cxx') is None:
            command += ['--cxx', str(compiler)]
    elif action == 'check':
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        command = python + ['-m', 'pytest', '-q', str(PROJECT / 'tests/native7200'),
                            '--basetemp', str(WINDOWS_RESULTS / 'pytest_temp' / stamp),
                            '-o', 'cache_dir=' + str(WINDOWS_RESULTS / 'pytest_cache')]
    elif action == 'preflight':
        command = python + ['-m', 'edge_joint.native7200.preflight_official',
                            '--directory', str(WINDOWS_RESULTS)]
    elif action in ('audit-urban-d', 'audit-d-score'):
        if build_dir is not None:
            raise ValueError('Urban policy audits do not accept native build overrides')
        module = 'urban_graph_audit' if action == 'audit-urban-d' else 'urban_score_audit'
        command = python + ['-m', 'edge_joint.native7200.validation.' + module]
        output = output_path(options)
    elif action == 'audit-parameters':
        if build_dir is not None:
            raise ValueError('Parameter audit has no native build')
        command = python + ['-m', 'edge_joint.native7200.validation.parameter_study']
        output = output_path(options)
    elif action in ('env-d', 'env-e', 'env-f', 'env-urban'):
        if build_dir is not None:
            raise ValueError(f'{action} isolates builds under --output')
        command = python + ['-m', 'edge_joint.native7200.validation.' + {'env-d': 'prototype_city', 'env-e': 'city_e', 'env-f': 'city_f', 'env-urban': 'urban_study'}[action]]
        output = output_path(options)
    elif action == 'env-c':
        if build_dir is not None:
            raise ValueError('env-c isolates builds under --output')
        report = option_value(options, '--review') is not None
        module = 'city_report' if report else 'city_value'
        command = python + ['-m', 'edge_joint.native7200.validation.' + module]
        output = output_path(options)
    elif action == 'env-b':
        if build_dir is not None:
            raise ValueError('env-b builds the selected hardware in its own output directory')
        command = python + ['-m', 'edge_joint.native7200.environment_b']
        output = output_path(options)
    elif action in ('audit-env-b', 'pair-env-b'):
        module = 'environment_b' if action == 'audit-env-b' else 'environment_b_pair'
        command = python + ['-m', 'edge_joint.native7200.validation.' + module]
        output = output_path(options)
    elif action == 'audit-config':
        command = python + ['-m', 'edge_joint.native7200.configuration']
        if option_value(options, '--build-dir') is not None:
            raise ValueError('Use the launcher --build-dir option')
        if build_dir is not None:
            command += ['--build-dir', env['FAST_NATIVE_BUILD_DIR']]
        if option_value(options, '--output') is not None:
            output = output_path(options)
    elif action == 'smoke':
        # Match archived run.sh. User overrides remain explicit in command argv.
        command = python + ['-m', COMMANDS['train'], '--seeds', '13',
                            '--steps', '2', '--traffic-scale', '0.025',
                            '--checkpoint-every', '2']
        output = output_path(options)
    else:
        command = python + ['-m', COMMANDS[action]]
        output = output_path(options)
        if action == 'resume' and not option_value(options, '--resume'):
            raise ValueError('resume requires --resume <existing checkpoint>')
        if action == 'train' and option_value(options, '--resume'):
            raise ValueError('Use the explicit resume action when supplying --resume')
    if output is not None:
        options = canonical_option(options, '--output', output)
    return command + options, env, output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog=(
        'check includes physical regression tests. smoke is 2 GS at 2.5% load. '
        'env-b requires --steps, --output and either --resume or both --layout and --demand-key. '
        'audit-urban-d --output <new folder> checks the graph policy without physics or training. '
        'audit-d-score --output <new folder> reads sealed scores only; --physics-from <archive> replays 26 GS. '
        'env-urban --output <new folder> (--plan | --holdout | --review <run>) tests shared inference. '
        'env-f --output <new folder> (--design | --holdout | --review <run>) checks frozen City F layouts. '
        'env-e --output <new folder> (--preflight | --probe | --run | --review <run>) measures inter-stage data. '
        'env-d --output <new folder> (--preflight | --probe | --run | --review <run>) checks the city prototype. '
        'Add --urban-dst for the bounded city online interface experiment. '
        'env-c --output <new folder> runs the fixed city study; --preflight-only skips physics. '
        'Add --review <study> for offline review, optionally with --with-local-traces. '
        'audit-parameters --output <new folder> [--portable | --review <full audit>] checks city parameters with zero GS. '
        'See docs/WINDOWS.md and docs/CURRENT_ARCHITECTURE.md.'))
    parser.add_argument('action', nargs='?', default='status', choices=[
        'status', 'prepare', 'preflight', 'audit-config', 'audit-parameters', 'audit-urban-d', 'audit-d-score', 'audit-env-b', 'pair-env-b', 'env-b', 'env-c', 'env-d', 'env-e', 'env-f', 'env-urban', 'check', 'smoke', *COMMANDS])
    parser.add_argument('--dry-run', action='store_true', help='Print the command without executing it')
    parser.add_argument('--build-dir', type=Path, help='Use a specific native build without changing system settings')
    # --help anywhere stays here; do not import run_formal just to show help.
    args, options = parser.parse_known_args(argv)
    if args.action == 'status':
        if options:
            parser.error('status does not accept forwarded arguments')
        print(json.dumps(status(args.build_dir), ensure_ascii=False, indent=2))
        return 0
    try:
        command, env, output = command_for(args.action, options, args.build_dir)
        preview = {
            'action': args.action, 'dry_run': args.dry_run,
            'commit': git('rev-parse', 'HEAD'), 'candidate_source': str(SOURCE),
            'cwd': str(PROJECT), 'command': command,
            'output': str(output) if output else None,
            'native_build_directory': str(output / 'build') if args.action in {'env-b','env-c','env-d','env-e','env-f','env-urban'} and output else env['FAST_NATIVE_BUILD_DIR'],
            'physical_seconds_per_GS': 7200,
            'acceptance_status': 'P1_FIXED_ENV_ENGINEERING_ONLY' if args.action == 'env-b' else 'UNVERIFIED_BACKUP_BLOCKED',
            'physical_execution_possible': args.action in {'check', 'smoke', 'pair-env-b', 'env-b', *COMMANDS},
        }
        if args.action == 'audit-parameters':
            preview.update(acceptance_status='PARAMETER_DIAGNOSTIC_ONLY', native_build_directory=None)
        if args.action == 'audit-urban-d':
            preview.update(acceptance_status='ZERO_GS_POLICY_AUDIT_ONLY', native_build_directory=None)
        if args.action == 'audit-d-score':
            preview.update(acceptance_status='FROZEN_SCORE_DIAGNOSTIC_ONLY', native_build_directory=None,
                           physical_execution_possible=option_value(options, '--physics-from') is not None)
        if args.action in ('env-d', 'env-e', 'env-f', 'env-urban'):
            preview.update(acceptance_status='SYNTHETIC_PROTOTYPE_ONLY',
                           physical_execution_possible='--run' in options or '--probe' in options
                           or (args.action in ('env-f','env-urban') and '--holdout' in options))
        if args.action == 'env-c':
            preview.update(acceptance_status='DIAGNOSTIC_ONLY',
                           physical_execution_possible='--preflight-only' not in options
                           and option_value(options, '--review') is None)
        print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return 0
        if output and args.action in {'train', 'smoke', 'evaluate', 'audit-config', 'audit-parameters', 'audit-urban-d', 'audit-d-score', 'audit-env-b', 'pair-env-b','env-b','env-c','env-d','env-e','env-f','env-urban'} and output.exists():
            raise ValueError(f'Output already exists; choose a fresh path or use resume: {output}')
        if args.action not in {'prepare', 'preflight', 'audit-config', 'audit-parameters', 'audit-urban-d', 'audit-d-score', 'audit-env-b', 'pair-env-b','env-b','env-c','env-d','env-e','env-f','env-urban'}:
            library = Path(env['FAST_NATIVE_BUILD_DIR']) / ('fast_exact.dll' if WINDOWS else 'libfast_exact.so')
            if not library.is_file():
                raise ValueError(f'Native library missing: {library}. See docs/WINDOWS.md.')
        if args.action == 'check':
            # pytest creates the leaf basetemp, but requires its parent to exist.
            (WINDOWS_RESULTS / 'pytest_temp').mkdir(parents=True, exist_ok=True)
        return subprocess.call(command, cwd=PROJECT, env=env)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'Entry error: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
