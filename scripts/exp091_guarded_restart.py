"""User-authorized EXP091 restart, original-estimate speed guard, no algorithm changes."""
from pathlib import Path
import sys,os,json,time,hashlib,subprocess,argparse,ctypes
from datetime import datetime,timezone,timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.dont_write_bytecode=True
PROJECT=Path(__file__).resolve().parents[1];ROOT=PROJECT/'runs/results/EXP091';OUT=ROOT/'restart_20261129_speed'
WORLD='closed_train.20261113.01.B'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(q,p)
def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def append(p,x):
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n');f.flush();os.fsync(f.fileno())

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'registration.json'
    if p.exists():return read(p)
    assert read(ROOT/'gradient_budget.json')['formal_attempts']==8808
    assert read(ROOT/'physical_budget.json')['completed_gs']==3992
    w=read(ROOT/'world_index.json')['shared_collect.20261113.00.shared'];central=w['seconds']/180
    attempts=[json.loads(l) for l in (ROOT/'gradient_attempts.jsonl').read_text().splitlines()]
    lost=[v for v in attempts if v['seed']==20261113 and v['arm']=='B' and 2329<=v['logical_update']<=2336]
    assert [v['logical_update'] for v in lost]==list(range(2329,2337))
    protected={}
    for name in ['STOPPED_BY_USER.json','status.json','physical_budget.json','gradient_budget.json',f'states/{WORLD}.pkl']:
        source=ROOT/name;dest=OUT/('before.'+Path(name).name)
        if not dest.exists():dest.write_bytes(source.read_bytes())
        assert sha(source)==sha(dest);protected[name]=sha(dest)
    source=PROJECT/'research/EXP091/AI_RESEARCH_REVIEW.md';(OUT/'before.AI_RESEARCH_REVIEW.md').write_bytes(source.read_bytes())
    c=read(ROOT/'research_contract.json')
    r=dict(at=stamp(),authorization='User requests restarting EXP091; continue original protocol only if speed matches PID28576 initial estimate',
        launch_reference=read(ROOT/'launch.json'),reference_world_seconds=w['seconds'],reference_physical_gs=180,
        central_seconds_per_gs=central,acceptance_upper_seconds_per_gs=1.65*central,
        original_eta_multiplier=[.8,1.65],original_eta_fixed_margin_seconds=600,
        probe_physical_gs=32,rolling_physical_gs=32,emergency_8gs_upper=2*1.65*central,
        supervisor_stall_seconds=180,original_contract_sha256=sha(ROOT/'research_contract.json'),
        adapter_sha256=sha(Path(__file__)),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        recovery=dict(world=WORLD,periods=list(range(121,129)),updates=list(range(2329,2337)),extra_executions=8,
                      physical_counted_again=True,formal_logical_budget=13536,prior_reconstruction=30),protected_before=protected,
        initial_physical=3992,expected_total_with_recovery=[17480,19496],confirmation_condition_unchanged=True)
    write(p,r);return r

class SpeedStop(RuntimeError):pass

def worker():
    while not (OUT/'go').exists():time.sleep(.05)
    import torch
    from scripts import exp091_run as run
    from scripts import exp091_resume as resume
    torch.set_num_threads(1);os.replace=resume.replace_retry
    cfg=read(OUT/'registration.json');started=time.perf_counter()
    assert cfg['adapter_sha256']==sha(Path(__file__))
    health=dict(status='checking_identity',pid=os.getpid(),at=stamp(),heartbeat_epoch=time.time(),speed_passed=False)
    write(OUT/'health.json',health)
    original_charge,original_done,original_update,original_save=run.charge,run.charged_done,run.grad_update,run.save_state
    count=0;mark_count=0;mark_time=None;first_time=None;probe_passed=False
    def charge(name,p,branch=False):
        nonlocal mark_time,first_time
        if first_time is None:first_time=mark_time=time.perf_counter()
        original_charge(name,p,branch)
    def done(name,p,elapsed,events):
        nonlocal count
        original_done(name,p,elapsed,events);count+=1
        append(OUT/'physical_timing.jsonl',dict(run=name,p=p,step_seconds=elapsed,events=events,at=stamp()))
    def update(agent,seed,stage,engineering=False):
        if not engineering and seed==20261113 and agent.arm=='B' and stage=='closed' and 2329<=agent.updates+1<=2336:
            n=agent.updates+1;p=OUT/'reconstruction.jsonl'
            old=[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
            assert not any(v['update']==n and v['status']=='attempt' for v in old),'Repeated recovery requires audit, not silent replay'
            budget=run.read(ROOT/'gradient_budget.json');budget['reconstruction_attempts']=budget.get('reconstruction_attempts',30)+1
            run.write(ROOT/'gradient_budget.json',budget);append(p,dict(update=n,status='attempt',at=stamp()))
            result=agent.update();append(p,dict(update=n,status='complete',index_hash=result['index_hash'],at=stamp()));return result
        return original_update(agent,seed,stage,engineering)
    def save(path,state,contract,agent=None):
        nonlocal mark_count,mark_time,probe_passed
        original_save(path,state,contract,agent)
        now=time.perf_counter();delta=count-mark_count
        if first_time is None:return
        health.update(status='running' if probe_passed else 'speed_probe',at=stamp(),heartbeat_epoch=time.time(),
            physical_since_restart=count,checkpoint=Path(path).name,next_period=state['next_period'],
            total_seconds_per_physical_gs=(now-first_time)/count if count else None,
            elapsed_seconds=now-started,checkpoint_agent_updates=None if agent is None else agent.updates)
        check=delta>=cfg['rolling_physical_gs'] or state['next_period']==169 and delta>=8
        gross=delta>=8 and (now-mark_time)/delta>cfg['emergency_8gs_upper']
        if check or gross:
            rate=(now-mark_time)/delta;passed=rate<=cfg['acceptance_upper_seconds_per_gs']
            row=dict(at=stamp(),physical_gs=delta,seconds=now-mark_time,seconds_per_gs=rate,reference=cfg['central_seconds_per_gs'],upper=cfg['acceptance_upper_seconds_per_gs'],passed=passed,checkpoint=Path(path).name,next_period=state['next_period'])
            append(OUT/'speed_checks.jsonl',row);health['latest_speed_check']=row
            if passed and count>=cfg['probe_physical_gs']:probe_passed=True
            health['speed_passed']=probe_passed
            completed=run.read(ROOT/'physical_budget.json')['completed_gs'];left=[max(0,n-completed) for n in cfg['expected_total_with_recovery']]
            central=(now-first_time)/count;t=datetime.now(timezone(timedelta(hours=8)))
            health['remaining_gs']=left
            health['estimated_finish_beijing']=[(t+timedelta(seconds=left[0]*central*.8)).isoformat(timespec='seconds'),(t+timedelta(seconds=left[1]*central*1.65+600)).isoformat(timespec='seconds')]
            mark_count=count;mark_time=now
            write(OUT/'health.json',health)
            print('EXP091 speed check '+json.dumps(row)+' ETA '+str(health['estimated_finish_beijing']),flush=True)
            if not passed:raise SpeedStop('Observed throughput exceeds original PID28576 estimate envelope; saved at checkpoint')
        write(OUT/'health.json',health)
    run.charge,run.charged_done,run.grad_update,run.save_state=charge,done,update,save
    def report_status(status,error=None):
        run.write(ROOT/'status.json',dict(status=status,error=error,at=stamp(),restart='restart_20261129_speed',historical_stop_preserved=True))
        run.report();run.manifest()
        original=run.REVIEW.read_text(encoding='utf8')
        prefix='# EXP091 恢复运行记录（原算法/合同保持）\n\n'+f'北京时间{stamp()}，状态：{status}。本次依据用户重新授权恢复；此前停止及负结果保留于restart_20261129_speed/before.AI_RESEARCH_REVIEW.md与stop_analysis/。\n\n'
        prefix+='速度依据PID28576：中心1.225222s/物理GS，原估计上沿2.021616s/物理GS。真实32GS区块计入更新和保存；超出上沿在检查点停止。\n\n'
        prefix+='原未落盘p121–128必须重算：8个物理GS再次计账，8次更新单列恢复开销；正式逻辑更新仍13536，旧30次恢复另存，累计恢复最多38次。未删减旧执行成本，未更改模型、目标、lambda规则或confirmation门槛。\n\n'
        if error:prefix+='停止/错误：'+error+'\n\n'
        run.REVIEW.write_text(prefix+original,encoding='utf8')
    with run.run_lock(run.RunFiles(run.ROOT,nested=True)):
        try:
            contract=resume.check_identity()
            assert sha(ROOT/'research_contract.json')==cfg['original_contract_sha256']
            assert run.dependencies()==contract['dependencies']
            run.write(ROOT/'status.json',dict(status='resumed_speed_probe',at=stamp(),historical_stop_preserved=True))
            # No old register/collect/pretrain: continue the sealed controller and trajectory.
            run.train(contract)
            run.evaluate(contract);run.complete(contract);run.plots();run.coverage(contract)
            report_status('complete');health.update(status='complete',at=stamp(),heartbeat_epoch=time.time())
        except SpeedStop as exc:
            health.update(status='stopped_speed_guard',error=str(exc),at=stamp(),heartbeat_epoch=time.time());write(OUT/'health.json',health)
            report_status('stopped_speed_guard',str(exc))
        except Exception as exc:
            import traceback
            health.update(status='error',error=repr(exc),traceback=traceback.format_exc(),at=stamp(),heartbeat_epoch=time.time());write(OUT/'health.json',health)
            report_status('restart_error',repr(exc));raise
        finally:
            health['elapsed_seconds']=time.perf_counter()-started;write(OUT/'health.json',health)
        try:
            evidence=[p for p in OUT.glob('*.json') if p.stat().st_size<1_000_000]
            evidence += [p for p in OUT.glob('*.jsonl') if p.stat().st_size<5_000_000]
            subprocess.run(['git','add','-f','--',*[str(p.relative_to(PROJECT)) for p in evidence]],check=True)
            run.backup()
        except Exception as exc:write(OUT/'backup_error.json',dict(error=repr(exc),at=stamp()))

def job():
    from ctypes import wintypes as w
    class BASIC(ctypes.Structure):
        _fields_=[('user',ctypes.c_longlong),('jobuser',ctypes.c_longlong),('flags',w.DWORD),('min',ctypes.c_size_t),('max',ctypes.c_size_t),('active',w.DWORD),('affinity',ctypes.c_size_t),('priority',w.DWORD),('schedule',w.DWORD)]
    class IO(ctypes.Structure):_fields_=[(f'v{i}',ctypes.c_ulonglong) for i in range(6)]
    class EXT(ctypes.Structure):_fields_=[('basic',BASIC),('io',IO),('p',ctypes.c_size_t),('j',ctypes.c_size_t),('peakp',ctypes.c_size_t),('peakj',ctypes.c_size_t)]
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.CreateJobObjectW.restype=w.HANDLE;k.CreateJobObjectW.argtypes=[ctypes.c_void_p,w.LPCWSTR]
    k.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD];k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    k.TerminateJobObject.argtypes=[w.HANDLE,w.UINT];k.CloseHandle.argtypes=[w.HANDLE]
    h=k.CreateJobObjectW(None,None);info=EXT();info.basic.flags=0x2000
    if not h or not k.SetInformationJobObject(h,9,ctypes.byref(info),ctypes.sizeof(info)):raise ctypes.WinError(ctypes.get_last_error())
    return k,h

def parent():
    import msvcrt
    cfg=register()
    with (OUT/'supervisor.lock').open('a+b') as lock:
        if not lock.tell():lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (OUT/'supervisor_result.json').exists():raise RuntimeError('This restart already ended; inspect result, no automatic repeated recovery')
        k,h=job();process=None;start=time.monotonic()
        try:
            with (OUT/'worker.stdout.log').open('w') as out,(OUT/'worker.stderr.log').open('w') as err:
                process=subprocess.Popen([sys.executable,'-B','-u',__file__,'--worker'],cwd=PROJECT,stdout=out,stderr=err)
                if not k.AssignProcessToJobObject(h,int(process._handle)):
                    process.terminate();process.wait();raise ctypes.WinError(ctypes.get_last_error())
                write(OUT/'launch.json',dict(supervisor_pid=os.getpid(),worker_pid=process.pid,started=stamp(),command=[sys.executable,__file__],reference_pid=28576))
                (OUT/'go').write_text('assigned',encoding='ascii')
                print(f'EXP091 supervised restart PID={process.pid}; original speed upper={cfg["acceptance_upper_seconds_per_gs"]:.6f}s/physical GS',flush=True)
                heartbeat=None;last=time.monotonic()
                while process.poll() is None:
                    time.sleep(1)
                    p=OUT/'health.json'
                    if p.exists():
                        data=read(p);token=data.get('heartbeat_epoch')
                        if token!=heartbeat:heartbeat=token;last=time.monotonic()
                    if time.monotonic()-last>cfg['supervisor_stall_seconds']:
                        k.TerminateJobObject(h,124);process.wait(timeout=10)
                        reason=dict(status='stopped_watchdog',at=stamp(),reason='No checkpoint/phase heartbeat for 180s',last_health=read(p) if p.exists() else None)
                        write(OUT/'watchdog_stop.json',reason);write(ROOT/'status.json',reason);break
                write(OUT/'supervisor_result.json',dict(at=stamp(),exit_code=process.returncode,seconds=time.monotonic()-start,worker_pid=process.pid))
        finally:k.CloseHandle(h)

if __name__=='__main__':
    os.chdir(PROJECT);p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--register-only',action='store_true');a=p.parse_args()
    if a.worker:worker()
    elif a.register_only:print(json.dumps(register(),ensure_ascii=False,indent=2))
    else:parent()
