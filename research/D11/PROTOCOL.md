# D11 复核说明

从项目根目录指定当前适用的原生构建目录。本机 D09 原始物理库和五个训练快照在 runs/results/D09/run01，远端保留摘要、动作和核算数据。本次仅用原始库读档，未运行训练。快照与库必须来自同一可信构建。原始数据缺失时不能仅凭摘要还原现场。

```powershell
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D08_IMPL01/build02"
python -B -m research.D11.verify_cohorts
```

[合成核验登记](../../runs/results/D11/native_check/manifest.json)记录代码、原生库和输出摘要。使用当前 comparison.physical.build 函数以 acceptance=True 编译到空目录 runs/results/D11/native_check，已存在匹配的本地库时可直接复查。以下为与实际训练数据分开的两个受控单元测试。使用原有验收接口和不设验收阈值的独立原生接口，未修改阈值。第二组在 0.01 秒注入 3000 个请求，随后每秒 1 个，持续到第 899.01 秒。没有将合成数据计入实训。

```python
import numpy as np,ctypes as C, json
from pathlib import Path
from comparison.d06_physical import connect,State
from comparison.env_acceptance import arrivals
from simulation.demand import EVENTS
from comparison.d09 import H,MixDemand,placement_features,Learners,SEED,decode_scores_original
from hashlib import sha256
lib=connect(C.CDLL(str(Path('runs/results/D11/native_check/physical.dll').resolve())))
x=np.load('runs/results/D09/run01/20261113-train-0-0.npz')['layout']
model=Learners(SEED)
result=[]
for t in (7000.,7199.99):
 s=State(lib)
 try:
  d=MixDemand(126901)
  raw=np.array([(t,i,4,3) for i in range(120)],dtype=EVENTS)
  s.deploy(x.astype(np.uint8))
  s.step(arrivals(raw,0),7200)
  d.counts[4,3]=len(raw);d.clock=7200;d.advance()
  obs=placement_features(x,d)
  act=decode_scores_original(model.d(obs).detach().numpy())
  a=s.ages(1)
  s.deploy(act.astype(np.uint8))
  rows=arrivals(np.array([(7200.01,121,4,3)],dtype=EVENTS),120)
  s.step(rows,14400)
  end=s.ages(2)
  result.append(dict(t=t,obs=sha256(obs.numpy().tobytes()).hexdigest(),action=sha256(act.tobytes()).hexdigest(),prior=a[0].tolist(),after=end.tolist()))
 finally:s.close()
assert result[0]['obs']==result[1]['obs'] and result[0]['action']==result[1]['action']
print(result)
assert result==json.loads(Path('runs/results/D11/native_check/state.json').read_bytes())
v,i,d=C.c_void_p,C.c_int,C.c_double
for name,ret,args in [('fast_create',v,[i]), ('fast_destroy',None,[v]),('fast_add_arrivals',i,[v,v,i]),('fast_advance',i,[v,d]),('fast_set_layout',i,[v,v]),('diagnostic_load_aware',None,[v])]:
 f=getattr(lib,name);f.argtypes=args;f.restype=ret
rows=arrivals(np.array([(.01,i,4,3) for i in range(3000)]+[(i+.01,i+3000,4,3) for i in range(1,900)],dtype=EVENTS),0)
s=State(lib);e=lib.fast_create(0)
try:
 s.deploy(x.astype(np.uint8))
 s.step(rows,900.)
 report=dict(monitor_t=s.now,stopped=s.stopped,monitor=s.ages(1)[0].tolist(),uninterrupted={})
 lib.diagnostic_load_aware(e)
 assert not lib.fast_set_layout(e,x.ctypes.data)
 assert not lib.fast_add_arrivals(e,rows.ctypes.data,len(rows))
 for t in [s.now-1e-6,60.,120.,240.,450.,900.]:
  assert not lib.fast_advance(e,t)
  a=np.zeros(4)
  assert not lib.fast_cohort_ages(e,1,a.ctypes.data)
  report['uninterrupted'][t]=a.tolist()
 print(report)
 assert json.loads(json.dumps(report))==json.loads(Path('runs/results/D11/native_check/recovery.json').read_bytes())
finally:
 s.close();lib.fast_destroy(e)
```
