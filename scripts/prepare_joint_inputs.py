"""Verify and install the four frozen EXP116 simulation inputs from this checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
# SHA-256 of the original files at Git commit 5dabc081f7ed7a7a67bce2bf984e6b87430451fc.
EXPECTED = {
    "EXP043/protocol.json": "465a71c6b87537a8f609fdedafbfd4b76cfd7f8e1f4b7fb9bef0b018c91aff54",
    "EXP112/protocol.json": "21cd62a111e5713036dcdae783b0bdb4bb4d01e09487b06178d69d96e79a25ee",
    "EXP114/protocol.json": "2a7c169430f31027b21c65df20d255d9cb856e14af731b71eea0eaa682585f51",
    "EXP114/resource_tables.json": "072eeeb9b6d251ea4249ccfef7cff35fa87d603d61e9e7c185df754d468154d1",
}


def read_verified(path, expected):
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {digest}")
    return contents


def prepare(root=PROJECT, check_only=False):
    """Install missing inputs under root/runs/results and return the number installed."""
    root = Path(root)
    missing = {}
    for name, digest in EXPECTED.items():
        contents = read_verified(PROJECT / "configs" / "frozen" / name, digest)
        target = root / "runs" / "results" / name
        if target.exists() or check_only:
            read_verified(target, digest)
        else:
            missing[target] = (contents, digest)

    installed = 0
    for target, (contents, digest) in missing.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
        try:
            with stage:
                stage.write(contents)
            # All seeds can prepare concurrently without exposing a partial file.
            try:
                os.link(stage.name, target)
                installed += 1
            except FileExistsError:
                read_verified(target, digest)
        finally:
            Path(stage.name).unlink(missing_ok=True)
    return installed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(f"{prepare(args.root, args.check_only)} inputs installed, {len(EXPECTED)} verified")


if __name__ == "__main__":
    main()
