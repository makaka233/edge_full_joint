"""Bounded unattended archival of EXP109 only; never starts/restarts physics."""
import argparse
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('runs/results/EXP109');BRANCH='exp109-risk-ranking-learning'


def git(*args):
    result=subprocess.run(['git',*args],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=120)
    if result.returncode:raise RuntimeError(result.stderr[-4000:])
    return result.stdout.strip()


def write(name,z):
    target=ROOT/name;temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(z,ensure_ascii=False,indent=2),encoding='utf8');temp.replace(target)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait-seconds',type=int,default=0);a=parser.parse_args()
    deadline=time.monotonic()+a.wait_seconds
    while not (ROOT/'completion_receipt.json').exists():
        if time.monotonic()>=deadline:raise RuntimeError('No completed report receipt; archival wait ended without restarting experiment')
        time.sleep(15)
    if git('branch','--show-current')!=BRANCH:raise RuntimeError('Branch changed; do not stage user work')
    if git('remote','get-url','origin')!='https://github.com/makaka233/edge_full_joint.git':raise RuntimeError('Unexpected remote')
    if git('diff','--cached','--name-only'):raise RuntimeError('Existing staged work; archive does not commit unrelated changes')
    sources=['edge_joint/constrained_timing.py','edge_joint/ranking_timing.py','scripts/exp109_run.py',
             'scripts/exp109_report.py','scripts/exp109_finalize.py','research/EXP109']
    files=[str(f).replace('\\','/') for f in ROOT.glob('*.json')]
    files += [str(f).replace('\\','/') for f in ROOT.glob('*.jsonl')]
    for directory in ('figures','published_compact','done','logs','coverage','pair_metrics','pair_transitions','updates','collection_done'):
        files += [str(f).replace('\\','/') for f in (ROOT/directory).glob('*') if f.is_file() and f.suffix in ('.json','.jsonl','.png','.log')]
    assert all(not f.endswith(('.pt','.pkl')) for f in files)
    git('add','--',*sources);git('add','-f','--',*files)
    git('diff','--cached','--check')
    if git('diff','--cached','--name-only'):git('commit','-m','EXP109 archive bounded ranking-learning outcome and all observed data')
    commit=git('rev-parse','HEAD');git('push','-u','origin',BRANCH)
    remote=git('ls-remote','origin','refs/heads/'+BRANCH).split()[0];assert remote==commit
    write('backup_receipt.json',dict(status='pushed_and_remote_verified',branch=BRANCH,result_commit=commit,
        remote_commit=remote,at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        url='https://github.com/makaka233/edge_full_joint/commit/'+commit,weights_uploaded=False,full_ledgers_uploaded=False))
    git('add','-f','--',str(ROOT/'backup_receipt.json'));git('commit','-m','EXP109 record verified GitHub result backup');git('push','origin',BRANCH)
    print('EXP109 archived',git('rev-parse','HEAD'),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        write('archive_error.json',dict(error=repr(exc),at=datetime.now(timezone(timedelta(hours=8))).isoformat()))
        raise
