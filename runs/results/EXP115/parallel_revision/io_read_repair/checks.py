"""Zero-GS regression for Windows sharing and frozen-evaluation pause control."""
import sys,os,json,time,tempfile,subprocess
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
from scripts import exp115_parallel as x
from edge_joint import matched_service as e
from scripts.exp115_train import getcase,verify

p=e.read(e.ROOT/'protocol.json');verify(p)
with tempfile.TemporaryDirectory(dir=x.REV/'io_read_repair') as temp:
    d=Path(temp);f=d/'locked.json';x.atomic_json(f,{'ok':True});marker=d/'locked.marker'
    code=r'''
import ctypes,sys,time
from pathlib import Path
from ctypes import wintypes
k=ctypes.windll.kernel32
k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p]
k.CreateFileW.restype=ctypes.c_void_p
k.CloseHandle.argtypes=[ctypes.c_void_p]
h=k.CreateFileW(sys.argv[1],0x80000000,0,None,3,0x80,None)
assert h not in (None,ctypes.c_void_p(-1).value)
Path(sys.argv[2]).write_text('locked')
time.sleep(.65)
k.CloseHandle(h)
'''
    child=subprocess.Popen([sys.executable,'-c',code,str(f.resolve()),str(marker.resolve())])
    until=time.monotonic()+5
    while not marker.exists():
        assert time.monotonic()<until and child.poll() is None
        time.sleep(.01)
    tick=time.monotonic();assert x.read_json(f)=={'ok':True};elapsed=time.monotonic()-tick
    assert child.wait(timeout=5)==0 and elapsed>.1
    with patch.object(x,'_ORIGINAL_READ',side_effect=PermissionError('persistent share denial')),patch.object(x.time,'sleep'):
        try:x.read_json(f)
        except PermissionError:pass
        else:raise AssertionError('Persistent permission failure was hidden')
    f.write_text('{invalid',encoding='utf8')
    try:x.read_json(f)
    except json.JSONDecodeError:pass
    else:raise AssertionError('Corrupt JSON was accepted')
    children=[subprocess.Popen([sys.executable,'-c','from scripts.exp115_parallel import accounting_check_child;import sys;accounting_check_child(sys.argv[1],int(sys.argv[2]))',str(d),str(i)],stdout=subprocess.PIPE,stderr=subprocess.PIPE) for i in range(4)]
    for child in children:
        out,err=child.communicate(timeout=90);assert child.returncode==0,err.decode(errors='replace')
    assert e.read(d/'shared.json')['count']==400
    identities=[e.read(d/f'identity{i}.json') for i in range(4)]
    assert len({z['pid'] for z in identities})==4

root=e.ROOT/'multi/seed20261113';e.install('multi',20261113);eng=e.Engine(root,p);L,meta=eng.load('last')
before=e.digest(L.state());charged=[];physical=e.old112.physical
def initial(protocol,learners,case):return {'L':learners,'initial_S_actions':learners.s.actions}
def execute(protocol,state,run,end,train,policy):
    assert end==168 and not train and policy=='2h'
    for period in range(1,169):
        physical.charge(run,period,True)
        physical.charge(run,period,False,events=0,seconds=0)
    state['L'].s.actions+=123
    return {'rows':[],'metrics':{}}
with patch.object(physical,'initial',initial),patch.object(physical,'execute',execute),patch.object(eng,'charge',lambda *a,**k:charged.append(a)),patch.object(e.c.legacy,'publish_result'),patch.object(e,'annotate'),patch.object(e.old112,'enforce_result_safety'):
    assert (e.ROOT/'PAUSE_REQUESTED').exists()
    eng.frozen_evaluation(L,getcase(p,20261113,'validation'),'zero_GS_pause_check','2h')
assert len(charged)==336 and e.digest(L.state())==before
receipt=dict(passed=True,physical_gs=0,gradients=0,real_windows_exclusive_file_lock_retry_seconds=elapsed,
    persistent_permission_failure_propagates=True,invalid_json_rejected=True,concurrent_counter=400,process_identities=identities,
    evaluation_pause_at_full_episode_boundary=True,frozen_full_learning_state_preserved=True,at=e.now().isoformat())
x.atomic_json(x.REV/'io_read_repair/checks.json',receipt)
print(json.dumps(receipt,ensure_ascii=False))
