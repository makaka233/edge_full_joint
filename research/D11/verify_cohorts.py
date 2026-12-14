"""Read-only verification of the original D09 Windows checkpoints. No training."""
from pathlib import Path
import ctypes as C
import json
import hashlib
import numpy as np
from simulation.demand_mix import MixDemand
from simulation.reward import system_reward,switch_cost,holding_cost
root=Path("runs/results/D09/run01")
identity = json.loads((root/'manifest.json').read_bytes())
assert hashlib.sha256((root/'physical.dll').read_bytes()).hexdigest()==identity['dll_sha256']
lib=C.CDLL(str((root/"physical.dll").resolve()))
v,i,d=C.c_void_p,C.c_int,C.c_double
for name,ret,args in [('fast_create',v,[i]), ('fast_destroy',None,[v]),('fast_restore_state',i,[v,C.c_char_p]),('fast_cohort_ages',i,[v,i,v]),('fast_now',d,[v]),('fast_read_layout',None,[v,v])]:
 f=getattr(lib,name);f.argtypes=args;f.restype=ret
def inspect(r):
 tag=r['tag']
 file=root/(tag+'.chk')
 assert hashlib.sha256(file.read_bytes()).hexdigest()==r['snapshot_sha']
 e=lib.fast_create(0)
 try:
  rc=lib.fast_restore_state(e,bytes(file))
  assert rc==0,rc
  assert lib.fast_now(e)==r['seconds']
  rows=np.empty((len(r['steps']),4))
  assert not lib.fast_cohort_ages(e,len(rows),rows.ctypes.data)
  last=np.empty((28,32),'uint8')
  lib.fast_read_layout(e,last.ctypes.data)
  assert rows[:,0].sum()==r['admitted'] and rows[:,1].sum()==r['pending']
  out=[]
  demand=MixDemand(r["traffic"])
  for p,(n,pending,done,age) in enumerate(rows):
   x=np.load(root/f'{tag}-{p}.npz')['layout']
   assert hashlib.sha256(x.tobytes()).hexdigest()==r['steps'][p]['matrix']
   assert n==r['steps'][p]['admitted']-(r['steps'][p-1]['admitted'] if p else 0)
   stream=demand.read(p*7200,(p+1)*7200)
   assert hashlib.sha256(stream.tobytes()).hexdigest()==r['steps'][p]['source_full_period_sha']
   assert (stream['t']<r['seconds']).sum()==n
   demand.advance()
   fee=switch_cost(old,x) if p else 0.
   complete=pending==0 and r['seconds']>=(p+1)*7200
   out.append(dict(p=p+1,arrived=int(n),pending=int(pending),completed_sum_s=done,waiting_sum_s=age,
              period_count=len(stream),observed_s_per_period_request=(done+age)/len(stream),settled=bool(complete),reward=float(system_reward(done/n,holding_cost(x),fee)) if complete else None,
              mean_ms=1000*done/n if complete else None,observed_s_per_admitted=(done+age)/n))
   old=x
  assert np.array_equal(last,x)
  return out
 finally:lib.fast_destroy(e)
data=json.loads((root/'summary.json').read_bytes())
results={r['tag']:inspect(r) for r in data['results'] if r['training']}
print(sum(c['arrived'] for v in results.values() for c in v if c['settled']))
for k,v in results.items(): print(k,[(c['reward'],c['period_count'],c['observed_s_per_period_request']) for c in v])
report=dict(sha='3f1bb7b8753e8f2644ac4381604c7fff2d03613a',training_sha=data['sha'],reference='D09/run01',library_sha256=hashlib.sha256((root/'physical.dll').read_bytes()).hexdigest(),cohorts=results)
assert report['library_sha256']==json.loads((root/'manifest.json').read_bytes())['dll_sha256']
expected = Path('runs/results/D11/native_check/cohorts.json')
assert report==json.loads(expected.read_bytes())
print('Verified all five stops and all ten cohorts without advancing the simulator.')
