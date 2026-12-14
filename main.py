"""Discovery and dispatch entry for the native 7200s simulation core.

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

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / 'simulation'
CONFIG = PROJECT / 'configs'
RESULTS = PROJECT / 'runs/results'
WINDOWS_RESULTS = RESULTS / 'NATIVE_7200S_WINDOWS'
WINDOWS = os.name == 'nt'
COMMANDS = {
    'train': 'training.trainer',
    'resume': 'training.trainer',
    'train-safe': 'training.checkpoint',
    'evaluate': 'training.evaluation',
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
    contract_path = SOURCE / 'native' / 'contract.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8')) if contract_path.is_file() else {}
    library = build_directory(build_dir) / ('fast_exact.dll' if WINDOWS else 'libfast_exact.so')
    return {
        'project_root': str(PROJECT), 'branch': git('branch', '--show-current'),
        'commit': git('rev-parse', 'HEAD'),
        'tracked_changes': (git('diff', 'HEAD', '--name-only') or '').splitlines(),
        'candidate_untracked_files': (git('ls-files', '--others', '--exclude-standard',
                                        'simulation', 'training', 'agents', 'comparison', 'configs') or '').splitlines(),
        'candidate_source': str(SOURCE),
        'config_files': [str(p) for p in sorted(CONFIG.glob('*.yaml'))],
        'source_reference_commit': contract.get('source_reference_commit'),
        'configuration_contract': str(contract_path),
        'acceptance_status': 'UNVERIFIED_BACKUP_BLOCKED',
        'windows_validation': 'Historical acceptance is separate, not rerun by status',
        'windows_validation_report': 'https://github.com/makaka233/edge_full_joint/blob/7628556a6660a6668c0272f991610b5229bdc480/research/NATIVE7200_FORMAL_20261212/AI_RESEARCH_REVIEW.md',
        'native_build_manifest': str(library.parent / 'build_manifest.json'),
        'native_build_manifest_exists': (library.parent / 'build_manifest.json').is_file(),
        'python': sys.version.split()[0], 'executable': sys.executable,
        'native_library': str(library), 'native_library_exists': library.is_file(),
        'portable_build_adapter_exists': (SOURCE / 'native' / 'build.py').is_file(),
        'models_distributed_with_source': False,
        'note': 'No validation is run by status. Use audit-config and check. The legacy flag is conservative.',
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
    for token in options:
        key = token.split('=', 1)[0]
        if key.startswith('--') and len(key) > 2:
            if any(flag.startswith(key) and flag != key for flag in ('--output', '--resume')):
                raise ValueError('Use full --output and --resume names, not abbreviated flags')
    python = [sys.executable, '-X', 'utf8', '-u']
    env = environment(build_dir)
    output = None
    if action == 'prepare':
        if option_value(options, '--output-dir'):
            raise ValueError('Use the launcher --build-dir option to select one consistent build directory')
        command = python + ['-m', 'simulation.native.build',
                            '--output-dir', env['FAST_NATIVE_BUILD_DIR']]
        compiler = WINDOWS_RESULTS / 'toolchain/ziglang/zig.exe'
        if WINDOWS and compiler.is_file() and option_value(options, '--cxx') is None:
            command += ['--cxx', str(compiler)]
    elif action == 'check':
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        command = python + ['-m', 'pytest', '-q', str(PROJECT / 'tests'),
                            '--basetemp', str(WINDOWS_RESULTS / 'pytest_temp' / stamp),
                            '-o', 'cache_dir=' + str(WINDOWS_RESULTS / 'pytest_cache')]
    elif action == 'preflight':
        command = python + ['-m', 'simulation.native.preflight',
                            '--directory', str(WINDOWS_RESULTS)]
        if option_value(options, '--output') is not None:
            output = output_path(options)
    elif action == 'audit-config':
        command = python + ['-m', 'simulation.native.configuration']
        if option_value(options, '--build-dir') is not None:
            raise ValueError('Use the launcher --build-dir option')
        if build_dir is not None:
            command += ['--build-dir', env['FAST_NATIVE_BUILD_DIR']]
        if option_value(options, '--output') is not None:
            output = output_path(options)
    elif action in ('d01', 'd02', 'd03', 'd05'):
        output = output_path(options)
        review = action == 'd03' and option_value(options, '--review') is not None
        command = python + ['-m', 'comparison.' + action + ('_review' if review else '')]
        if action in ('d02', 'd03', 'd05'):
            env['ZIG_GLOBAL_CACHE_DIR'] = str(output.parent / 'cache/global')
            env['ZIG_LOCAL_CACHE_DIR'] = str(output.parent / 'cache/local')
    elif action == 'physical':
        output = output_path(options)
        command = python + ['-m', 'comparison.physical']
        env['ZIG_GLOBAL_CACHE_DIR'] = str(output.parent / 'cache/global')
        env['ZIG_LOCAL_CACHE_DIR'] = str(output.parent / 'cache/local')
    elif action == 'compare':
        command = python + ['-m', 'comparison.run']
        if options:
            if not option_value(options, '--input'):
                raise ValueError('compare needs --input and --output, or no arguments for the catalog')
            output = output_path(options)
    elif action == 'acceptance':
        output = output_path(options)
        command = python + ['-m', 'tests.validation.acceptance',
                            '--build-dir', env['FAST_NATIVE_BUILD_DIR']]
    elif action == 'smoke':
        command = python + ['-m', COMMANDS['train'], '--seeds', '13',
                            '--steps', '2', '--traffic-scale', '0.025',
                            '--checkpoint-every', '2']
        output = output_path(options)
    elif action == 'train' and '--legacy-cold' in options:
        command = python + ['-m', 'comparison.legacy_dst']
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
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''prepare / preflight / audit-config / check    Build, check resources, audit inputs, run tests
smoke --output DIR                            Two windows at 2.5% traffic
train / train-safe / resume --output DIR      Training, restartable training, restore with --resume PATH
train --legacy-cold --output DIR              Pre-rebuild D/S/T first training block, current physics
evaluate --checkpoint FILE --output FILE     Frozen single-window evaluation
compare [--input FILE --output FILE]          List schemes or pair existing evaluation records
physical --output DIR                        Offline placement comparison, builds its own diagnostic DLL
physical --d-quality CONTROLS --output DIR   Score first D proposals on matched full PF cohorts
physical --d-output QUALITY_DIR --output DIR   Compare joint binary outputs on archived scores, no GS
physical --d-competition QUALITY_DIR --output DIR   Measure D competition sensing on short paired windows
physical --d-decision COMPETITION_DIR --output DIR   Fit independent D heads and verify frozen actions
physical --d-transfer DECISION_DIR --output DIR   Audit legacy D updates on known histories, no GS
d01 --output DIR                              Verify parallel Agent-D, no arrivals or optimizer steps
d02 [--physical] --output DIR                 Compare exploration, optional matched physical checks
d03 --output DIR                              Train D02 on two-GS startup progress, evaluate frozen policies
d03 --review RUN --output DIR                 Audit saved D03 branches and diagnose convergence, no arrivals
d05 --output DIR [--physical]                 Check parallel votes or run paired deployment learning
physical --audit-d CHECK HOLDOUT --output DIR   Probe deployment and reprice saved cohorts, no physical steps
physical --observe-latency CHECK --output DIR   Observe 6401 to completion with continuing traffic
acceptance --output DIR                       Full 168 and 336 GS for two seeds (expensive)
Use fresh paths below runs/results/<ID> and --dry-run for a preview.''')
    parser.add_argument('action', nargs='?', default='status', choices=[
        'status', 'prepare', 'preflight', 'audit-config', 'check', 'smoke', 'compare', 'physical', 'd01', 'd02', 'd03', 'd05', 'acceptance', *COMMANDS])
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
            'physical_execution_possible': (args.action in {'check', 'smoke', 'acceptance', *COMMANDS}
                or (args.action == 'd03' and option_value(options, '--review') is None)
                or (args.action in ('d02', 'd05') and '--physical' in options)
                or (args.action == 'physical' and all(option_value(options, flag) is None
                    for flag in ('--audit-d','--d-output','--d-transfer')))),
        }
        if args.dry_run:
            print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
            return 0
        if output and args.action in {'physical', 'd01', 'd02', 'd03', 'd05', 'train', 'smoke', 'evaluate', 'compare', 'preflight', 'audit-config'} and output.exists():
            raise ValueError(f'Output already exists; choose a fresh path or use resume: {output}')
        if args.action == 'acceptance' and output.exists() and '--continue-run' not in options:
            raise ValueError('Use a fresh output or --continue-run')
        if preview['physical_execution_possible'] and args.action != 'physical':
            library = Path(env['FAST_NATIVE_BUILD_DIR']) / ('fast_exact.dll' if WINDOWS else 'libfast_exact.so')
            if not library.is_file():
                raise ValueError(f'Native library missing: {library}. Run prepare first.')
        if args.action == 'check':
            # pytest creates the leaf basetemp, but requires its parent to exist.
            (WINDOWS_RESULTS / 'pytest_temp').mkdir(parents=True, exist_ok=True)
        return subprocess.call(command, cwd=PROJECT, env=env)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'Entry error: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
