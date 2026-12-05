"""Safe command routing: no implicit restart after a scientific safety stop."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','from-zero','plan','report'],default='report');a=ap.parse_args()
    if a.phase=='report':command=['scripts/exp105_finalize.py']
    elif a.phase=='plan':command=['scripts/exp105_staged.py','--phase','plan']
    else:
        root=Path('runs/results/EXP105_FROM_ZERO' if a.phase=='from-zero' else 'runs/results/EXP105')
        stops=list(root.glob('stopped.*.json'))+[p for p in [root/'safety_stop.json',root/'error.json'] if p.exists()]
        if stops:raise SystemExit('Refusing automatic retry after a recorded stop: '+', '.join(map(str,stops)))
        command=['scripts/exp105_staged.py' if a.phase=='from-zero' else 'scripts/exp105_run.py','--phase','all']
    raise SystemExit(subprocess.call([sys.executable,*command]))


if __name__=='__main__':main()
