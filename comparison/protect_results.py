"""Seal protected sources/results before comparison preparation; never overwrite."""
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
import subprocess
from .evaluate import REPO, DEFAULT, sha, write


def seal(root):
    root=root.resolve()
    assert root.is_relative_to(DEFAULT)
    target=root/'protected_before.json'
    if target.exists():
        print('Existing immutable protection manifest:',target,'SHA256',sha(target))
        return
    required=[REPO/f'runs/results/EXP115/multi/seed{seed}/models/last.pt' for seed in (20261113,20261117)]
    assert all(p.is_file() for p in required),'Mature source checkpoints must be supplied locally'
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0')
    files={REPO/name for name in tracked if name and (REPO/name).is_file()}
    for directory in ('runs/results/EXP114','runs/results/EXP115'):
        files.update(f for f in (REPO/directory).rglob('*') if f.is_file())
    # The CURRENT output directory is deliberately not protected against its
    # own report writes; earlier scientific results are always included.
    files={f for f in files if not f.resolve().is_relative_to(root)}
    records={f.relative_to(REPO).as_posix():dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(files)}
    write(target,dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO).decode().strip(),
        registered=datetime.now(timezone(timedelta(hours=8))).isoformat(),files=records,
        preexisting_status=subprocess.check_output(['git','status','--short'],cwd=REPO).decode()))
    print('Sealed',len(records),'files; SHA256',sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT)
    seal(parser.parse_args().root)
