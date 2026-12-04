"""Independent eight-scenario evaluation: prepare/preflight/baseline/run/pause/resume/report."""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import time
from edge_joint import runtime as core
from edge_joint.runtime_io import file_lock
from comparison.evaluate import REPO
from .registry import ROOT,REPORT,register,seal_execution,verify_execution


def protection(root):
    before=core.read(root/'protected_before.json');changed=[]
    for f,r in before['files'].items():
        path=REPO/f
        if not path.is_file() or path.stat().st_size!=r['bytes'] or core.sha(path)!=r['sha256']:changed.append(f)
    z=dict(files_checked=len(before['files']),changed=changed,before_sha256=core.sha(root/'protected_before.json'))
    core.write(root/'protection_after.json',z)
    assert not changed,changed
    return z


def backup(root):
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=REPO).decode().strip()
    assert branch=='comparison/eight-scenario-evaluation','Refuse to back up into a different branch'
    public=(root/'public').relative_to(REPO).as_posix()
    assert all(f.suffix not in ('.pt','.pkl','.gz','.zip') for f in (root/'public').rglob('*') if f.is_file())
    subprocess.run(['git','add','--','comparison/scenarios',REPORT.relative_to(REPO).as_posix()],cwd=REPO,check=True)
    subprocess.run(['git','add','-f','--',public],cwd=REPO,check=True)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=REPO).returncode:
        subprocess.run(['git','commit','-m','comparison: archive completed frozen eight-scenario evaluation evidence'],cwd=REPO,check=True)
    subprocess.run(['git','push','-u','origin',branch],cwd=REPO,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO).decode().strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/'+branch],cwd=REPO).decode().split()[0]
    assert remote==commit
    core.write(root/'github_backup.json',dict(branch=branch,commit=commit,remote_verified=remote,time=core.now().isoformat()))


def progress(root,start,active):
    m=core.read(root/'execution_manifest.json');done=[];finished=attempted=0;physical_seconds=0
    for job in m['jobs']:
        folder=root/'jobs'/job['id']
        if (folder/'receipt.json').exists():done.append(job['id'])
        f=folder/'attempts.jsonl'
        if f.exists():
            content=f.read_text()
            lines=content.splitlines()
            if content and not content.endswith('\n'):lines=lines[:-1]  # append still in progress
            for line in lines:
                r=json.loads(line);attempted+=bool(r['start']);finished+=not r['start']
                physical_seconds+=r.get('seconds',0)
    assert attempted<=m['executable_gs']
    per=physical_seconds/finished if finished else None
    remaining=max(0,m['executable_gs']-finished)
    # Factor range explicitly includes checkpoint/load/pairing/report overhead
    # and differing levels; it is an estimate, not a guaranteed duration.
    workers=max(1,len(active));estimate=None
    if per is not None:
        estimate=[(core.now()+timedelta(seconds=remaining*per/workers*factor)).isoformat() for factor in (1.1,1.8)]
    z=dict(time=core.now().isoformat(),run_started=start,complete_jobs=len(done),registered_jobs=len(m['jobs']),
        attempted_gs=attempted,finished_gs=finished,limit=m['executable_gs'],
        active=list(active),recent_mean_seconds_per_gs=per,estimated_finish_beijing=estimate,new_gradients=0)
    core.write(root/'progress.json',z);return z


def batch(root,jobs,workers,start):
    queue=[];active={};streams={};last=0
    for job in jobs:
        folder=root/'jobs'/job['id']
        if not job['feasible']:
            core.write(folder/'infeasible.json',dict(status='无合法部署解',physical_gs=0));continue
        if (folder/'receipt.json').exists():
            receipt=core.read(folder/'receipt.json')
            assert receipt['execution_hash']==core.sha(root/'execution_manifest.json')
            assert receipt['summary_sha256']==core.sha(folder/'summary.json');continue
        if (folder/'failure.json').exists():raise RuntimeError('Unresolved engineering failure: '+job['id'])
        queue.append(job)
    try:
        while queue or active:
            paused=(root/'PAUSE_REQUESTED').exists()
            while queue and len(active)<workers and not paused:
                job=queue.pop(0);folder=root/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
                log=(folder/'console.log').open('a',encoding='utf8');streams[job['id']]=log
                active[job['id']]=subprocess.Popen([sys.executable,'-B','-m','comparison.scenarios.evaluate',
                      '--phase','worker','--job',job['id']],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            for name,process in list(active.items()):
                code=process.poll()
                if code is None:continue
                streams.pop(name).close();del active[name]
                if code:
                    (root/'PAUSE_REQUESTED').write_text('Engineering failure; remaining workers stop at safe boundaries',encoding='utf8')
                    raise RuntimeError(f'Worker failed ({code}): {name}; no retry')
                print(core.now().isoformat(),'worker exited',name,flush=True)
            if time.monotonic()-last>10:
                z=progress(root,start,active);last=time.monotonic()
                print(json.dumps(z,ensure_ascii=False),flush=True)
            if paused and not active:return False
            time.sleep(.5)
        return True
    finally:
        # Never kill a physical window just because a different worker failed.
        if active:(root/'PAUSE_REQUESTED').write_text('Stop at next complete 8-GS checkpoint',encoding='utf8')
        for name,process in active.items():process.wait();streams[name].close()


def run(root,workers,only_baseline=False,do_backup=False):
    assert 1<=workers<=4
    with file_lock(root/'suite.lock'):
        m=verify_execution(root);assert core.read(root/'runtime_zero.json')['passed']
        if (root/'PAUSE_REQUESTED').exists():print('Paused; use explicit --phase resume');return
        start=core.now().isoformat();core.write(root/'launch.json',dict(started=start,workers=workers,
            registered_gs=m['executable_gs'],model_updates=0,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO).decode().strip()))
        print('Registered',m['executable_gs'],'GS; independent processes',workers,'Beijing start',start,flush=True)
        from .report import baseline_gate,generate
        try:
            base=[j for j in m['jobs'] if j['environment']=='baseline']
            if not batch(root,base,workers,start):return
            baseline_gate(root);generate(root)
            if only_baseline:return
            others=[j for j in m['jobs'] if j['environment']!='baseline']
            if not batch(root,others,workers,start):return
            protection(root);result=generate(root)
            assert result['complete']
            core.write(root/'completion.json',dict(status='complete',time=core.now().isoformat(),
                      physical_gs=result['attempted_gs'],new_gradients=0))
            if do_backup:backup(root)
        except BaseException as exc:
            import traceback
            core.write(root/'suite_failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),time=core.now().isoformat()))
            generate(root)
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('prepare','preflight','seal','baseline','run','resume','pause','report','worker','protection','backup'),required=True)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--job');parser.add_argument('--backup-on-complete',action='store_true')
    args=parser.parse_args();root=ROOT
    if args.phase=='prepare':register(root)
    elif args.phase=='preflight':
        from .preflight import run as zero
        from .tests import run as tests
        p=register(root)
        if not (root/'preflight.json').exists():zero(root,p)
        tests(root,p)
    elif args.phase=='seal':seal_execution(root)
    elif args.phase=='worker':
        from .worker import run as worker
        worker(root,args.job)
    elif args.phase in ('baseline','run','resume'):
        if args.phase=='resume':
            # This is a requested continuation, not an automatic failure retry.
            if (root/'suite_failure.json').exists():raise RuntimeError('Audit engineering failure before resuming')
            (root/'PAUSE_REQUESTED').unlink(missing_ok=True)
        run(root,args.workers,args.phase=='baseline',args.backup_on_complete)
    elif args.phase=='pause':
        (root/'PAUSE_REQUESTED').write_text('User requested safe pause',encoding='utf8')
    elif args.phase=='report':
        from .report import generate
        generate(root)
    elif args.phase=='protection':protection(root)
    elif args.phase=='backup':backup(root)


if __name__=='__main__':main()
