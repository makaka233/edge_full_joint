"""Verify SHA256 for the installed P1 overlay; no repository modification."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    a=p.parse_args()
    root=a.root.resolve()
    manifest=json.loads((root/'SHA256_MANIFEST.json').read_text(encoding='utf-8'))
    for relative,expected in manifest['files'].items():
        path=root/relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing P1 source: {relative}')
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f'P1 SHA256 mismatch: {relative}')
    print(f"P1 overlay verified: {len(manifest['files'])} unchanged files")

if __name__=='__main__':
    main()
