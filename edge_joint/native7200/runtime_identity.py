"""Per-seed run identity; observability only, never an agent input."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from .paths import CONFIG, PROJECT
from .native_paths import build_directory
from .training_checkpoint import SCHEMA, code_identity


METRIC_UNITS = {
    'gs': '7200 physical seconds; not a representative window',
    'e2e_penalized_ms': 'milliseconds, all arrival-owned requests',
    'mean_penalized_s': 'seconds, all arrival-owned requests',
    'holding_cost': 'original normalized footprint cost per GS',
    'switch_cost': 'original normalized footprint change cost',
    'reward_raw': '-(10 * mean_penalized_s + holding_cost + switch_cost)',
    'rss_max_kib': 'KiB on the existing Linux path; -1 means unavailable on Windows',
    'timed_out': 'deadline-censored requests, not silent packet drops',
}


def write_run_identity(folder, seed, steps, mode, traffic_scale, arrival_mode,
                       advance_chunk_seconds, checkpoint_interval):
    manifest = build_directory() / 'build_manifest.json'
    core = dict(
        schema='native7200-run-v1', checkpoint_schema=SCHEMA,
        configuration=dict(seed=seed, steps=steps, lifecycle_mode=mode,
                           traffic_scale=traffic_scale, arrival_mode=arrival_mode,
                           advance_chunk_seconds=advance_chunk_seconds),
        code_sha256=code_identity(),
        contract_sha256=hashlib.sha256((CONFIG / 'contract.json').read_bytes()).hexdigest(),
        native_build_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        metric_units=METRIC_UNITS,
        checkpoint_boundary='Pre-final-deadline-tail physical GS; complete learning and native state',
    )
    path = Path(folder) / f'seed{seed}_run_identity.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if any(previous.get(key) != value for key, value in core.items()):
            raise RuntimeError('Existing run identity differs; choose matching source/input or a new output')
        return previous
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT,
                         capture_output=True, text=True)
    result = dict(core, provenance=dict(
        git_head_at_first_start=git.stdout.strip() if git.returncode == 0 else None,
        checkpoint_interval_at_first_start=checkpoint_interval,
        native_build_directory=str(build_directory()),
        note='File hashes identify executed code even when HEAD has uncommitted changes.',
    ))
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result
