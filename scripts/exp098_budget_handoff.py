"""Wait for the existing episode checkpoint, then apply the authorized short budget."""
import sys,time,subprocess,ctypes
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import exp093_run as r
ROOT=Path('runs/results/EXP098')
pid=8960
handle=ctypes.windll.kernel32.OpenProcess(0x100000,False,pid)
if handle:
    result=ctypes.windll.kernel32.WaitForSingleObject(handle,1500000)
    ctypes.windll.kernel32.CloseHandle(handle)
    if result!=0:raise RuntimeError('Existing episode did not finish within handoff allowance')
import torch
z=torch.load(ROOT/'last.pt',map_location='cpu',weights_only=False)
assert z['state']['meta']['episodes']>=3,'Current episode did not commit; do not silently rerun'
s=r.read(ROOT/'sessions.json');rec=s.pop('running',None)
if rec:rec.update(exit_code=0,checkpoint_verified=True);s.setdefault('jobs',[]).append(rec)
r.write(ROOT/'sessions.json',s)
subprocess.run([sys.executable,'-u','scripts/exp098_run.py','--phase','resume'],check=True)
