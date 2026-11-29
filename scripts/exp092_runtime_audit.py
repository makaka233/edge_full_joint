"""EXP092 serial Windows-job supervised diagnostics; NEVER trains or resumes EXP091."""
from pathlib import Path
import sys,os,time,json,hashlib,subprocess,argparse,ctypes
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'runs/results/EXP092'
SNAP=ROOT/'runs/results/EXP091/states/closed_train.20261113.01.B.pkl'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def event(folder,kind,**kw):
    with (folder/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(kind=kind,elapsed=time.perf_counter()-START,**kw))+'\n');f.flush();os.fsync(f.fileno())

def job_object():
    from ctypes import wintypes as w
    class BASIC(ctypes.Structure):
        _fields_=[('PerProcessUserTimeLimit',ctypes.c_longlong),('PerJobUserTimeLimit',ctypes.c_longlong),('LimitFlags',w.DWORD),('MinimumWorkingSetSize',ctypes.c_size_t),('MaximumWorkingSetSize',ctypes.c_size_t),('ActiveProcessLimit',w.DWORD),('Affinity',ctypes.c_size_t),('PriorityClass',w.DWORD),('SchedulingClass',w.DWORD)]
    class IO(ctypes.Structure):_fields_=[(n,ctypes.c_ulonglong) for n in ['ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount']]
    class EXT(ctypes.Structure):_fields_=[('BasicLimitInformation',BASIC),('IoInfo',IO),('ProcessMemoryLimit',ctypes.c_size_t),('JobMemoryLimit',ctypes.c_size_t),('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.argtypes=[ctypes.c_void_p,w.LPCWSTR];k.CreateJobObjectW.restype=w.HANDLE
    k.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]
    k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    k.TerminateJobObject.argtypes=[w.HANDLE,w.UINT];k.CloseHandle.argtypes=[w.HANDLE]
    h=k.CreateJobObjectW(None,None)
    if not h:raise ctypes.WinError(ctypes.get_last_error())
    info=EXT();info.BasicLimitInformation.LimitFlags=0x2000
    if not k.SetInformationJobObject(h,9,ctypes.byref(info),ctypes.sizeof(info)):raise ctypes.WinError(ctypes.get_last_error())
    return k,h

def worker(number):
    global START
    START=time.perf_counter();folder=OUT/f'trial{number}';spec=read(folder/'spec.json')
    # Parent assigns this exact process to a kill-on-close Job BEFORE heavy imports.
    while not (folder/'go').exists():time.sleep(.01)
    event(folder,'start',pid=os.getpid())
    import gc,cloudpickle,torch
    from copy import deepcopy
    from scripts import exp091_run as run
    torch.set_num_threads(1)
    gc_events=[];opened={}
    def gc_hook(phase,info):
        g=info['generation']
        if phase=='start':opened[g]=(time.perf_counter(),time.process_time())
        elif g in opened:
            a,b=opened.pop(g);gc_events.append(dict(generation=g,wall=time.perf_counter()-a,cpu=time.process_time()-b,collected=info['collected']))
    gc.callbacks.append(gc_hook)
    initialization_seconds=time.perf_counter()-START
    def system():
        data=dict(gc_enabled=gc.isenabled(),gc_counts=gc.get_count(),gc_thresholds=gc.get_threshold(),torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads())
        try:
            import psutil
            p=psutil.Process();data.update(os_threads=p.num_threads(),memory=p.memory_info()._asdict())
        except ImportError:data['os_memory_threads']='psutil unavailable; no dependency installed'
        return data
    t=time.perf_counter();cpu=time.process_time()
    with SNAP.open('rb') as f:s=cloudpickle.load(f)
    contract=run.read(run.ROOT/'research_contract.json')
    assert s['contract']==run.fp(contract)
    assert s['fingerprint']==run.audit90.full_fingerprint(s['e'],s['sim'],s['ctx'])
    c=next(c for c in contract['cases'] if c['id']=='closed_train.20261113.01')
    model=run.physics.frozen(c['seed']);weights=run.physics.frozen_hashes(model)
    assert weights==contract['models'][str(c['seed'])]['tensors']
    assert s['next_period']==121
    load=dict(wall=time.perf_counter()-t,cpu=time.process_time()-cpu)
    event(folder,'loaded',timing=load,system=system())
    copied=None;copytime=0.
    if spec['fork']:
        t=time.perf_counter();e,sim=run.fork(s['e'],s['sim']);ctx=deepcopy(s['ctx']);copied=(e,sim,ctx)
        assert run.audit90.full_fingerprint(e,sim,ctx)==s['fingerprint']
        # As in training, a copied branch and the original can coexist.
        copytime=time.perf_counter()-t
    e,sim,ctx=copied or (s['e'],s['sim'],s['ctx']);prepared=s['prepared']
    if spec['gc_disabled']:gc.disable()
    before=system();records=[]
    for offset,action in enumerate(spec['actions']):
        p=121+offset
        if prepared is None:prepared=run.observe(e,sim,ctx,p,c,model)
        event(folder,'gs_attempt',period=p,action=action)
        count=len(gc_events);t=time.perf_counter();cpu=time.process_time()
        sim,row,_=run.physics.step(e,sim,ctx,p,c,model,prepared,action,finalize=False)
        wall=time.perf_counter()-t;cpu=time.process_time()-cpu
        step_gc=list(gc_events[count:])
        # full_fingerprint covers all request traces/finishes, queue resources,
        # event heap, RNG, layout, macro state and external history.
        semantic=run.audit90.full_fingerprint(e,sim,ctx)
        r=dict(period=p,action=action,wall=wall,cpu=cpu,profile=row['profile'],events=row['events'],s_decisions=row['s_decisions'],
            trace=row['trace_sha256'],layout=row['active_matrix'],fingerprint=semantic,
            holding=row['holding_cost'],switch=row['switch_cost'],gc=step_gc,system=system())
        records.append(r);event(folder,'gs_complete',**r)
        prepared=run.observe(e,sim,ctx,p+1,c,model)
    assert weights==run.physics.frozen_hashes(model)
    t=time.perf_counter()
    result=dict(complete=True,spec=spec,initialization_seconds=initialization_seconds,load=load,copy_seconds=copytime,rows=records,before=before,after=system(),
        weights=weights,initial_fingerprint=s['fingerprint'],gc_all=gc_events,cpu_total=time.process_time(),
        worker_wall=time.perf_counter()-START,physics_semantics='No tail, no queue reset, fixed diagnostic actions; not an online policy',gradient_updates=0)
    write(folder/'result.json',result)
    event(folder,'saved',save_seconds=time.perf_counter()-t)

def supervise(spec):
    assert 0<len(spec['actions'])<=12
    budget=read(OUT/'task_budget.json');now=time.time()
    if now>=budget['stop_new_work_epoch']:return None
    used=sum(t['charged_seconds'] for t in budget['trials']);gs=sum(t['charged_gs'] for t in budget['trials'])
    if len(budget['trials'])>=4 or used>=900 or gs+len(spec['actions'])>48:return None
    seconds=min(180,900-used,budget['stop_new_work_epoch']-now)
    if seconds<15:return None
    n=len(budget['trials'])+1;folder=OUT/f'trial{n}';folder.mkdir()
    write(folder/'spec.json',spec)
    entry=dict(number=n,spec=spec,status='inflight',charged_seconds=seconds,charged_gs=len(spec['actions']),reserved_at=now)
    budget['trials'].append(entry);write(OUT/'task_budget.json',budget)
    k,h=job_object();proc=None;t=time.perf_counter()
    try:
        with (folder/'stdout.log').open('w') as out,(folder/'stderr.log').open('w') as err:
            proc=subprocess.Popen([sys.executable,'-B','-u',__file__,'--worker',str(n)],cwd=ROOT,stdout=out,stderr=err)
            if not k.AssignProcessToJobObject(h,int(proc._handle)):
                proc.terminate();proc.wait();raise ctypes.WinError(ctypes.get_last_error())
            entry['pid']=proc.pid;write(OUT/'task_budget.json',budget)
            (folder/'go').write_text('assigned',encoding='ascii')
            print(f'trial{n}: {spec}, hard limit {seconds:.1f}s',flush=True)
            try:proc.wait(timeout=max(.01,seconds-(time.perf_counter()-t)));entry['status']='complete' if proc.returncode==0 else 'error'
            except subprocess.TimeoutExpired:
                k.TerminateJobObject(h,124);proc.wait(timeout=5);entry['status']='timeout'
            entry['exit_code']=proc.returncode
    finally:
        k.CloseHandle(h)
        entry['charged_seconds']=time.perf_counter()-t
        events=[json.loads(l) for l in (folder/'events.jsonl').read_text(encoding='utf8').splitlines()] if (folder/'events.jsonl').exists() else []
        entry['attempted_gs']=sum(e['kind']=='gs_attempt' for e in events);entry['completed_gs']=sum(e['kind']=='gs_complete' for e in events)
        entry['charged_gs']=entry['attempted_gs']
        write(OUT/'task_budget.json',budget)
    print(f'trial{n} {entry["status"]}: {entry["charged_seconds"]:.2f}s, {entry["completed_gs"]}GS',flush=True)
    return read(folder/'result.json') if (folder/'result.json').exists() else None

def main():
    OUT.mkdir(exist_ok=True)
    budget=read(OUT/'task_budget.json')
    print('EXP092 remaining child seconds:',900-sum(t['charged_seconds'] for t in budget['trials']),
          'latest new work epoch:',budget['stop_new_work_epoch'],'NO EXP091 resume',flush=True)
    # A prior interrupted parent is charged its full reservation; do not silently rerun.
    if budget['trials']:
        print('Recorded trials already exist; no automatic repeat or budget reset.');return
    identity=dict(snapshot=str(SNAP.relative_to(ROOT)),sha256=sha(SNAP),actions=[0,0],start_period=121,
        limitation='Only saved GS120 state available; NOT an exact reproduction of historical GS85 opening',
        adapter_sha256=sha(Path(__file__)),base='1323c6c0fee295f8230ce72f38355377d052d536')
    write(OUT/'input_identity.json',identity)
    a=supervise(dict(fork=False,gc_disabled=False,actions=[0,0],purpose='same saved state independent process baseline'))
    if not a:return
    b=supervise(dict(fork=True,gc_disabled=False,actions=[0,0],purpose='same state with one original fork; original state retained'))
    if not b:return
    slow=max((a,b),key=lambda r:sum(x['wall'] for x in r['rows']))
    gc_wall=sum(g['wall'] for x in slow['rows'] for g in x['gc']);wall=sum(x['wall'] for x in slow['rows'])
    if gc_wall>.2*wall:
        # One controlled engineering intervention, only within a diagnostic child.
        c=supervise(dict(fork=slow['spec']['fork'],gc_disabled=True,actions=[0,0],purpose='GC automatic-collection control after measured GC time >20%'))
    else:c=None
    d=supervise(dict(fork=slow['spec']['fork'],gc_disabled=False,actions=[0,0],purpose='repeat selected original setting to test variability'))
    results=[x for x in (a,b,c,d) if x]
    identical=all([r['fingerprint'] for r in x['rows']]==[r['fingerprint'] for r in a['rows']] for x in results)
    write(OUT/'comparison.json',dict(semantic_hashes_equal=identical,rows=[dict(spec=x['spec'],wall=sum(r['wall'] for r in x['rows']),cpu=sum(r['cpu'] for r in x['rows']),gc=sum(g['wall'] for r in x['rows'] for g in r['gc'])) for x in results],
        correction_tested=c is not None,gradient_updates=0))

if __name__=='__main__':
    os.chdir(ROOT);p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--report-only',action='store_true');a=p.parse_args()
    if a.worker:worker(a.worker)
    else:
        import msvcrt
        OUT.mkdir(exist_ok=True)
        with (OUT/'audit.lock').open('a+b') as lock:
            lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            try:
                if not a.report_only:main()
                from scripts.exp092_report import report
                report()
            finally:
                lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
