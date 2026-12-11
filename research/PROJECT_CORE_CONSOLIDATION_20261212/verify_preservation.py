"""Read-only preservation audit of the original local checkout.

This requires the original local materials; a fresh clone cannot reproduce the
local-only preservation check. It does not load checkpoints or run physics.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / 'runs/results/PROJECT_CORE_CONSOLIDATION_20261212'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify():
    before = json.loads((ROUND / 'inventory_before.json').read_text(encoding='utf-8'))
    changed = []
    for name, identity in before['files'].items():
        path = ROOT / name
        if not path.is_file() or digest(path) != identity['sha256']:
            changed.append(name)
    model_changes = []
    for name, identity in before['models'].items():
        path = ROOT / name
        if not path.is_file():
            model_changes.append(name)
        else:
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (identity['size'], identity['mtime_ns']):
                model_changes.append(name)
    extension = json.loads((ROUND / 'archive_index_extension.json').read_text(encoding='utf-8'))
    old = (ROUND / 'archive_index_before.csv').read_bytes()
    current = (ROOT / 'runs/archive/PATH_INDEX.csv').read_bytes()
    archive_ok = (current.startswith(old)
                  and hashlib.sha256(old).hexdigest() == extension['original_sha256']
                  and hashlib.sha256(current).hexdigest() == extension['new_sha256'])
    targets = [r['New'] for r in extension['rows'] if not (ROOT / r['New']).exists()]
    return {
        'status': 'PASS' if not (changed or model_changes or targets) and archive_ok else 'FAIL',
        'base_commit': before['base_commit'],
        'protected_file_count': len(before['files']), 'changed_files': changed,
        'model_metadata_count': len(before['models']), 'changed_model_metadata': model_changes,
        'model_check_scope': 'size and mtime only; includes test states, not full content hashes',
        'archive_original_bytes_preserved_and_hashes_verified': archive_ok,
        'new_archive_mapping_count': len(extension['rows']), 'missing_mapping_targets': targets,
        'physical_GS': 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify()
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        output = args.output.resolve()
        if not output.is_relative_to(ROOT / 'runs/results'):
            parser.error('Output must be beneath runs/results')
        with output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
    raise SystemExit(0 if result['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
