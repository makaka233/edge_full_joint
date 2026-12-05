"""Process-isolated EXP115 execution only; no learning or physics rule changes."""
import os,json,time,sys,subprocess,traceback,tempfile
from pathlib import Path
from contextlib import contextmanager
from datetime import timedelta
from edge_joint import matched_service as e
from edge_joint.adaptive_storage import run_lock

ROOT=e.ROOT
REV=ROOT/'parallel_revision'
LOCK_HANDLES=[]
e.io.LOG=ROOT/'parallel/checkpoint_io.jsonl'
_ORIGINAL_READ=e.read

def read_json(path):
    """Retry only transient Windows file sharing failures, never invalid data."""
    delays=(.02,.05,.1,.2,.5,1.,1.,1.,1.,1.)
    for i in range(len(delays)+1):
        try:return _ORIGINAL_READ(path)
        except PermissionError:
            if i==len(delays):raise
            time.sleep(delays[i])

e.read=e.c.read=read_json

def atomic_json(path,value):
    data=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
    e.io.atomic(Path(path),lambda f:f.write(data))

@contextmanager
def file_lock(path,timeout=120):
    import msvcrt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        deadline=time.monotonic()+timeout
        while True:
            try:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:
                if time.monotonic()>=deadline:raise RuntimeError('Bounded inter-process lock timeout: '+str(path))
                time.sleep(.05)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def plan_guard(seed):return file_lock(ROOT/f'parallel/plan_locks/{seed}.lock')

def worker_lock(root):
    import msvcrt
    f=(root/'worker.lock').open('a+b')
    if not f.tell():f.write(b'0');f.flush()
    f.seek(0)
    try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        f.close();raise RuntimeError('Duplicate worker refused: '+str(root))
    LOCK_HANDLES.append(f)
    atomic_json(root/'worker_identity.json',dict(pid=os.getpid(),arm=e.ARM,seed=int(root.name[4:]),
        budget_root=str(e.WORKER_ROOT),physical_checkpoint_budget_root=str(e.old112.ROOT),
        world_module=e.c.r.world.__module__,world_function=e.c.r.world.__name__,
        io_log=str(e.io.LOG),threads=1,at=e.now().isoformat()))

def allocation(p,arm):
    return p['planned_training_per_arm_seed']+168*(len(p['validation'][arm])+4*len(p['tests'][arm]))

def worker_limit(p,arm,seed):
    f=REV/'io_read_repair/recovery.json'
    extra=read_json(f)['extra_attempts'].get(f'{arm}.{seed}',0) if f.exists() else 0
    return allocation(p,arm)+extra

def aggregate(p):
    migration=e.read(REV/'migration.json');total=dict(migration['engineering_budget']);workers={}
    for arm in p['arms']:
        for seed in p['seeds']:
            root=ROOT/arm/f'seed{seed}';b=e.read(root/'physical_budget.json')
            assert b['completed']<=b['attempted']<=worker_limit(p,arm,seed)
            for k in total:total[k]+=b[k]
            key=f'{arm}.{seed}';r=dict(budget=b)
            for file in ('progress','worker_progress','worker_identity','completion','stopped'):
                f=root/(file+'.json')
                if f.exists():r[file]=e.read(f)
            workers[key]=r
    assert total['attempted']<=p['physical_limit']
    atomic_json(ROOT/'physical_budget.json',total)
    return total,workers

def run_parallel(p,arms,resume):
    from scripts.exp115_train import verify
    verify(p);assert e.read(REV/'checks.json')['passed']
    if (REV/'io_read_repair/recovery.json').exists():assert e.read(REV/'io_read_repair/checks.json')['passed']
    assert e.read(ROOT/'preparation.json')['complete']
    assert sum(allocation(p,a) for a in p['arms'])*len(p['seeds'])+112==p['planned_all_gs']
    assert sum(worker_limit(p,a,s) for a in p['arms'] for s in p['seeds'])+112<=p['physical_limit']
    # A job can spend only its original allocation. The unused592GS is not silently distributed.
    with run_lock(ROOT):
        if (ROOT/'PAUSE_REQUESTED').exists():assert resume,'Use resume after a user pause'
        tasks=[]
        for seed in p['seeds']:
            for arm in arms:
                root=ROOT/arm/f'seed{seed}'
                if (root/'completion.json').exists():continue
                f=root/'stopped.json'
                if f.exists():assert e.read(f)['status']=='paused','Unresolved worker failure; audited recovery required'
                (root/'logs').mkdir(parents=True,exist_ok=True)
                assert (root/'physical_budget.json').is_file(),'Worker ledger must exist before any child starts'
                tasks.append((arm,seed,root))
        (ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
        for arm,seed,root in tasks:
            (root/'PAUSE_REQUESTED').unlink(missing_ok=True)
            f=root/'stopped.json'
            if f.exists():
                e.old112.physical.append(root/'stop_history.jsonl',e.read(f));f.unlink()
        started=e.now();start_budget,unused=aggregate(p);tick=time.perf_counter();live={};handles=[];failures=[];exits={}
        sid=started.strftime('%Y%m%dT%H%M%S');(ROOT/'parallel').mkdir(exist_ok=True)
        atomic_json(ROOT/f'parallel/session.{sid}.json',dict(at=started.isoformat(),supervisor=os.getpid(),
            protocol=e.c.r.fp(p),revision_sha=e.sha(REV/'revision.json'),starting_budget=start_budget,workers=len(tasks),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        try:
            for arm,seed,root in tasks:
                log=(root/'logs'/f'parallel.{sid}.log').open('a',encoding='utf8');handles.append(log)
                proc=subprocess.Popen([sys.executable,'-u','scripts/exp115_train.py','--phase','worker','--arm',arm,'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,env=env)
                live[f'{arm}.{seed}']=dict(proc=proc,root=root)
        except Exception:
            failures.append('process_launch')
            atomic_json(ROOT/f'parallel/launch_error.{sid}.json',dict(trace=traceback.format_exc(),at=e.now().isoformat()))
            atomic_json(ROOT/'PAUSE_REQUESTED',dict(reason='partial process launch failure',at=e.now().isoformat()))
            for v in live.values():atomic_json(v['root']/'PAUSE_REQUESTED',dict(at=e.now().isoformat()))
        atomic_json(ROOT/'process.json',dict(supervisor=os.getpid(),mode='four_independent_processes',
            workers={k:v['proc'].pid for k,v in live.items()},at=started.isoformat()))
        print('Beijing',started.isoformat(),'independent workers',{k:v['proc'].pid for k,v in live.items()},flush=True)
        try:
            while live:
                for key,v in list(live.items()):
                    code=v['proc'].poll()
                    if code is None:continue
                    exits[key]=code
                    if code and not ((v['root']/'stopped.json').exists() and e.read(v['root']/'stopped.json')['status']=='paused'):
                        failures.append(key);atomic_json(ROOT/'PAUSE_REQUESTED',dict(reason='peer engineering failure',worker=key,at=e.now().isoformat()))
                    del live[key]
                if (ROOT/'PAUSE_REQUESTED').exists():
                    for v in live.values():atomic_json(v['root']/'PAUSE_REQUESTED',dict(at=e.now().isoformat()))
                total,workers=aggregate(p);elapsed=time.perf_counter()-tick;done=total['completed']-start_budget['completed']
                etas=[r['progress']['eta'] for r in workers.values() if 'progress' in r and 'completion' not in r and r['progress']['at']>=started.isoformat()]
                eta=None
                if etas:
                    eta=dict(low=max(x['low'] for x in etas),high=max(x['high'] for x in etas),basis='maximum remaining worker duration; first completed jobs are provisional')
                atomic_json(ROOT/'progress.json',dict(status='running' if live else 'settling',mode='four_independent_processes',
                    budget=total,workers=workers,active_pids={k:v['proc'].pid for k,v in live.items()},eta=eta,
                    aggregate_gs_per_wall_second=done/elapsed if elapsed else None,at=e.now().isoformat()))
                if live:time.sleep(2)
        except BaseException:
            failures.append('supervisor_error');error=dict(reason='supervisor error',trace=traceback.format_exc(),at=e.now().isoformat())
            atomic_json(ROOT/'PAUSE_REQUESTED',error)
            atomic_json(ROOT/f'parallel/supervisor_error.{sid}.json',error)
            atomic_json(ROOT/'progress.json',dict(status='pausing_due_to_supervisor_error',active_pids={k:v['proc'].pid for k,v in live.items()},error=error,at=e.now().isoformat()))
            for v in live.values():atomic_json(v['root']/'PAUSE_REQUESTED',dict(at=e.now().isoformat()))
            # Wait for real episode/snapshot boundaries, then publish a truthful receipt.
            for key,v in live.items():exits[key]=v['proc'].wait()
            live.clear()
        finally:
            for log in handles:log.close()
        total,workers=aggregate(p)
        status='error' if failures else 'completed' if all('completion' in x for x in workers.values()) else 'paused'
        receipt=dict(status=status,budget=total,exits=exits,failures=failures,seconds=time.perf_counter()-tick,at=e.now().isoformat())
        atomic_json(ROOT/'completion_receipt.json',receipt);atomic_json(ROOT/f'parallel/completion.{sid}.json',receipt)
        e.old112.physical.append(ROOT/'sessions.jsonl',dict(**receipt,mode='four_independent_processes'))
        from scripts.exp115_report import report,backup
        report(p);backup(p)
        if failures:raise RuntimeError('Worker error; all peers paused at safe boundaries; no automatic retry')

def accounting_check_child(folder,index):
    folder=Path(folder)
    for n in range(100):
        with file_lock(folder/'shared.lock'):
            p=folder/'shared.json';z=json.loads(p.read_text()) if p.exists() else {'count':0}
            z['count']+=1;atomic_json(p,z)
        atomic_json(folder/f'worker{index}.json',dict(count=n+1,pid=os.getpid()))
    # Each process owns distinct adapter globals, even while sharing the plan cache lock.
    arm=('multi','mono')[index%2];seed=(20261113,20261117)[index//2];e.install(arm,seed)
    p=e.read(ROOT/'protocol.json');case=next(x for x in p['cases'] if x['part']=='smokeDS')
    env=e.world(case,p['candidate']);L=e.Learners(seed)
    assert env.spec.shape[0]==(28 if arm=='multi' else 10) and hasattr(L,'t')==(arm=='multi')
    atomic_json(folder/f'identity{index}.json',dict(pid=os.getpid(),arm=e.ARM,root=str(e.WORKER_ROOT),physical_root=str(e.old112.ROOT),
        units=env.spec.shape[0],S_features=L.s.features,T_present=hasattr(L,'t'),initial_counts=L.counts()))

def checks():
    p=e.read(ROOT/'protocol.json');migration=e.read(REV/'migration.json');tick=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=REV) as tmp:
        procs=[subprocess.Popen([sys.executable,'-c','from scripts.exp115_parallel import accounting_check_child; import sys; accounting_check_child(sys.argv[1],int(sys.argv[2]))',tmp,str(i)],stdout=subprocess.PIPE,stderr=subprocess.PIPE) for i in range(4)]
        for q in procs:
            out,err=q.communicate(timeout=90);assert q.returncode==0,err.decode(errors='replace')
        folder=Path(tmp);assert e.read(folder/'shared.json')['count']==400
        assert all(e.read(folder/f'worker{i}.json')['count']==100 for i in range(4))
        ids=[e.read(folder/f'identity{i}.json') for i in range(4)]
        assert len({x['pid'] for x in ids})==len({x['root'] for x in ids})==4
        assert all(x['root']==x['physical_root'] for x in ids)
    # Read-only full learning state restoration. No physical environment is advanced.
    e.install('multi',20261113);root=ROOT/'multi/seed20261113';eng=e.Engine(root,p);L,meta=eng.load('last')
    assert e.sha(root/'models/last.pt')==migration['last_sha256']
    assert L.counts()==migration['counts'] and meta['training_gs']==migration['training_gs']
    assert e.digest(L.state())==migration['full_state_digest']
    from edge_joint.lifecycle_recovery import stamp,assert_no_uncommitted_work
    state={};stamp(state,root)
    peer=ROOT/'mono/seed20261117/physical_budget.json';original=e.read(peer);changed=dict(original);changed['attempted']+=1
    try:
        atomic_json(peer,changed);assert_no_uncommitted_work(state,root)
    finally:atomic_json(peer,original)
    expected=e.read(REV/'serial_physical_budget.json');e.WORKER_ROOT=None
    total,workers=aggregate(p);assert total==expected
    z=dict(passed=True,new_gs=0,new_gradients=0,seconds=time.perf_counter()-tick,process_identities=ids,
        concurrent_locked_counter=400,independent_ledgers=True,no_cross_process_globals=True,
        checkpoint_all_state_unchanged=True,peer_progress_does_not_invalidate_checkpoint=True,
        aggregate_budget_preserved=True,physical_cap=p['physical_limit'],fixed_allocations={a:allocation(p,a) for a in p['arms']})
    atomic_json(REV/'checks.json',z);return z

def prepare_revision():
    """One-time zero-GS migration, reconstruct every counter from original ledgers."""
    import torch
    from copy import deepcopy
    p=e.read(ROOT/'protocol.json');assert e.read(ROOT/'stopped.json')['status']=='paused'
    assert not (REV/'revision.json').exists(),'Revision already registered; do not repartition running ledgers'
    expected=e.read(REV/'serial_physical_budget.json');assert expected==e.read(ROOT/'physical_budget.json')
    assert expected['attempted']==expected['completed'] and expected['tail_attempted']==expected['tail_completed']
    roots=[ROOT/a/f'seed{s}' for a in p['arms'] for s in p['seeds']]
    zeros={k:0 for k in expected};budgets={str(r):deepcopy(zeros) for r in roots};engineering=deepcopy(zeros)
    attempts=[json.loads(x) for x in (REV/'serial_attempts.jsonl').read_text(encoding='utf8').splitlines()]
    grads=[json.loads(x) for x in (REV/'serial_gradient_attempts.jsonl').read_text(encoding='utf8').splitlines()]
    for a in attempts:
        b=engineering if 'smoke' in Path(a['root']).parts else budgets[str(Path(a['root']))]
        b['attempted' if a['start'] else 'completed']+=1;b['tail_attempted' if a['start'] else 'tail_completed']+=a['tail']
        if not a['start']:b['events']+=a['events']
    for a in grads:
        b=engineering if 'smoke' in Path(a['root']).parts else budgets[str(Path(a['root']))]
        for k,n in a['counts'].items():b[('engineering_' if a['engineering'] else '')+k]+=n
    assert {k:engineering[k]+sum(b[k] for b in budgets.values()) for k in expected}==expected
    assert engineering['attempted']==112
    root=ROOT/'multi/seed20261113';e.install('multi');eng=e.Engine(root,p);L,meta=eng.load('last')
    last_sha=e.sha(root/'models/last.pt');transaction=e.read(root/'transaction.json')
    assert L.counts()['D']==305 and meta['training_gs']==2440
    assert all(not (Path(a['root'])==root and a['run']==transaction['job']) for a in attempts)
    assert transaction['job']=='DS.base.305' and not transaction['committed']
    assert set(meta['done'])=={f'DS.base.{i:03d}' for i in range(305)}|{'val.DS.0','val.init.T',*[f'test.{i}.initial' for i in range(4)]}
    for r in roots:
        r.mkdir(parents=True,exist_ok=True);atomic_json(r/'physical_budget.json',budgets[str(r)])
        # Local logs retain exactly the corresponding historical entries, without recharging.
        for filename,rows in [('attempts.jsonl',attempts),('gradient_attempts.jsonl',grads)]:
            owned=[a for a in rows if Path(a['root'])==r]
            assert not (r/filename).exists()
            (r/filename).write_text(''.join(json.dumps(a,ensure_ascii=False,separators=(',',':'))+'\n' for a in owned),encoding='utf8')
    transaction['budget_at_start']=budgets[str(root)];transaction['parallel_migration']='zero attempts verified before deferred job'
    atomic_json(root/'transaction.json',transaction)
    migration=dict(at=e.now().isoformat(),new_gs=0,new_gradients=0,engineering_budget=engineering,
        worker_budgets=budgets,last_sha256=last_sha,counts=L.counts(),training_gs=meta['training_gs'],
        full_state_digest=e.digest(L.state()),all_completed_jobs_preserved=sorted(meta['done']),
        deferred_job=transaction['job'],original_attempts_sha=e.sha(REV/'serial_attempts.jsonl'),
        original_gradients_sha=e.sha(REV/'serial_gradient_attempts.jsonl'))
    atomic_json(REV/'migration.json',migration)
    changed={f:dict(before=p['dependencies'][f],after=e.sha(f)) for f in
             ('edge_joint/matched_service.py','scripts/exp115_train.py','scripts/exp115_report.py')}
    for f,h in changed.items():assert e.sha(REV/'before'/f)==h['before']
    revision=dict(at=e.now().isoformat(),authorization='User explicitly authorized safe four-process independent training',
        original_protocol_sha256=e.sha(ROOT/'protocol.json'),changed_sources=changed,
        added_sources={'scripts/exp115_parallel.py':e.sha('scripts/exp115_parallel.py')},
        scientific_identity_unchanged=True,DS_execution_identity_unchanged=p['DS_execution_identity'],
        changes='Worker isolation, atomic files, plan-cache locks, separate budgets and supervisor only; no model/reward/physics/data/update changes',
        worker_limits={a:allocation(p,a) for a in p['arms']},unused_recovery_allowance=592)
    atomic_json(REV/'revision.json',revision)
    assert e.sha(root/'models/last.pt')==last_sha
    return migration
