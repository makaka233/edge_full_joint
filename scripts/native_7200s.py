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
BACKUP = PROJECT / 'research/NATIVE_7200S_BACKUP_20261211'
SOURCE = BACKUP / 'source'
RESULTS = PROJECT / 'runs/results'
WINDOWS_RESULTS = RESULTS / 'NATIVE_7200S_WINDOWS'
WINDOWS = os.name == 'nt'
COMMANDS = {
    'train': 'accelerated/run_formal.py',
    'resume': 'accelerated/run_formal.py',
    'train-safe': 'scripts/restartable_train.py',
    'evaluate': 'accelerated/evaluate_formal.py',
}


def git(*args):
    result = subprocess.run(['git', *args], cwd=PROJECT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    return result.stdout.strip() if result.returncode == 0 else None


def build_directory(override=None):
    configured = override or os.environ.get('FAST_NATIVE_BUILD_DIR')
    if configured:
        return Path(configured).expanduser().resolve()
    return WINDOWS_RESULTS / 'build' if WINDOWS else SOURCE / 'accelerated'


def status(build_dir=None):
    metadata = json.loads((BACKUP / 'BACKUP_METADATA.json').read_text(encoding='utf-8'))
    library = build_directory(build_dir) / ('fast_exact.dll' if WINDOWS else 'libfast_exact.so')
    return {
        'project_root': str(PROJECT), 'branch': git('branch', '--show-current'),
        'commit': git('rev-parse', 'HEAD'),
        'tracked_changes': (git('diff', 'HEAD', '--name-only') or '').splitlines(),
        'candidate_untracked_files': (git('ls-files', '--others', '--exclude-standard',
                                        SOURCE.relative_to(PROJECT).as_posix()) or '').splitlines(),
        'candidate_source': str(SOURCE),
        'source_reference_commit': metadata['source_reference_commit'],
        'acceptance_status': metadata['status'],
        'windows_validation': 'BASIC_SCOPE_RECORDED_IN_RESEARCH_REPORT; not rerun by status',
        'windows_validation_report': 'research/NATIVE_7200S_WINDOWS_VERIFY_20261212/AI_RESEARCH_REVIEW.md',
        'native_build_manifest': str(library.parent / 'build_manifest.json'),
        'native_build_manifest_exists': (library.parent / 'build_manifest.json').is_file(),
        'python': sys.version.split()[0], 'executable': sys.executable,
        'native_library': str(library), 'native_library_exists': library.is_file(),
        'portable_build_adapter_exists': (SOURCE / 'accelerated/build_native.py').is_file(),
        'models_included_in_backup': metadata['models_included'],
        'note': 'File existence does not prove loading, physical parity, or training readiness.',
    }


def environment(build_dir=None):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([
        str(SOURCE / 'accelerated'), str(SOURCE), env.get('PYTHONPATH', '')])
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
    for token in options:
        key = token.split('=', 1)[0]
        if key.startswith('--') and len(key) > 2:
            if any(flag.startswith(key) and flag != key for flag in ('--output', '--resume')):
                raise ValueError('Use full --output and --resume names, not abbreviated flags')
    python = [sys.executable, '-X', 'utf8', '-u']
    env = environment(build_dir)
    output = None
    if action == 'prepare':
        adapter = SOURCE / 'accelerated/build_native.py'
        if WINDOWS:
            if not adapter.is_file():
                raise ValueError('Windows build adapter is not published/validated in this checkout. '
                                 'See docs/WINDOWS.md; no automatic installation is performed.')
            if option_value(options, '--output-dir'):
                raise ValueError('Use the launcher --build-dir option to select one consistent build directory')
            command = python + [str(adapter), '--output-dir', env['FAST_NATIVE_BUILD_DIR']]
            compiler = WINDOWS_RESULTS / 'toolchain/ziglang/zig.exe'
            if compiler.is_file() and option_value(options, '--cxx') is None:
                command += ['--cxx', str(compiler)]
        else:
            command = ['bash', str(SOURCE / 'accelerated/build_native.sh')]
    elif action == 'check':
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        command = python + ['-m', 'pytest', '-q', str(SOURCE / 'tests'),
                            '--basetemp', str(WINDOWS_RESULTS / 'pytest_temp' / stamp),
                            '-o', 'cache_dir=' + str(WINDOWS_RESULTS / 'pytest_cache')]
    elif action == 'preflight':
        command = python + [str(SOURCE / 'scripts/preflight_official.py'),
                            '--directory', str(WINDOWS_RESULTS)]
    elif action == 'audit-config':
        command = python + [str(SOURCE / 'scripts/audit_config.py')]
        if option_value(options, '--output') is not None:
            output = output_path(options)
    elif action == 'smoke':
        # Match archived run.sh. User overrides remain explicit in command argv.
        command = python + [str(SOURCE / COMMANDS['train']), '--seeds', '13',
                            '--steps', '2', '--traffic-scale', '0.025',
                            '--checkpoint-every', '2']
        output = output_path(options)
    else:
        command = python + [str(SOURCE / COMMANDS[action])]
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
        'Full physical acceptance remains incomplete; Windows basic validation has limited scope. '
        'See docs/WINDOWS.md and docs/CURRENT_ARCHITECTURE.md.'))
    parser.add_argument('action', nargs='?', default='status', choices=[
        'status', 'prepare', 'preflight', 'audit-config', 'check', 'smoke', *COMMANDS])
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
            'native_build_directory': env['FAST_NATIVE_BUILD_DIR'],
            'physical_seconds_per_GS': 7200,
            'acceptance_status': 'UNVERIFIED_BACKUP_BLOCKED',
            'physical_execution_possible': args.action in {'check', 'smoke', *COMMANDS},
        }
        print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return 0
        if output and args.action in {'train', 'smoke', 'evaluate', 'audit-config'} and output.exists():
            raise ValueError(f'Output already exists; choose a fresh path or use resume: {output}')
        if args.action not in {'prepare', 'preflight', 'audit-config'}:
            library = Path(env['FAST_NATIVE_BUILD_DIR']) / ('fast_exact.dll' if WINDOWS else 'libfast_exact.so')
            if not library.is_file():
                raise ValueError(f'Native library missing: {library}. See docs/WINDOWS.md.')
        return subprocess.call(command, cwd=PROJECT, env=env)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'Entry error: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
