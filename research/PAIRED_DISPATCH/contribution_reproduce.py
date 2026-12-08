"""Verify a downloaded evidence bundle and rebuild the report from its archived observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .contribution_report import make


def reproduce(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError('Choose an empty output directory to keep existing reports intact')
    with TemporaryDirectory() as temp, ZipFile(archive) as src:
        root = Path(temp).resolve()
        manifest = json.loads(src.read('SHA256.json'))
        for name, expected in manifest.items():
            path = (root/name).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f'Invalid archived path {name}')
            data = src.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f'Checksum differs at {name}')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (root/'original-frozen').rename(root/'frozen')
        (root/'dynamic_rule').rename(root/'opportunity')
        (root/'pilot-comparison').rename(root/'report')
        make(root,target)
        for name in ('learned_placement_curve.csv','checkpoint_advantage.csv','contribution_means.csv'):
            if (root/'contribution_report'/name).read_bytes() != (target/name).read_bytes():
                raise ValueError(f'Recomputed table differs at {name}')
    print(f'Verified {len(manifest)} source files and three independently regenerated tables')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    reproduce(args.archive.resolve(),args.output.resolve())
