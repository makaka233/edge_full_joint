# D02 · 复现及核验

从根目录执行，使用 [ee8eb8525998540f2dce39a97edd90fa08d23818](https://github.com/makaka233/edge_full_joint/commit/ee8eb8525998540f2dce39a97edd90fa08d23818) 的源码。保持所有运行源码及本轮协议与该提交一致。准备兼容的 C++ 编译器和项目依赖。已安装项目工具链的 Windows 主机由入口选择 Zig。每次使用未占用的输出目录。

本机正式运行复用 `runs/results/D01/build01`。三个 C++ 输入未改变，运行前仍核验源码和二进制哈希。物理对照另用 `comparison/physical.cpp` 通过项目的比较流程构建诊断库。下面用 D02 下的新目录复现。若已有匹配的原生构建，跳过 prepare 并替换 `--build-dir`。

```powershell
$env:ZIG_GLOBAL_CACHE_DIR="$PWD\runs\results\D02\cache\global"
$env:ZIG_LOCAL_CACHE_DIR="$PWD\runs\results\D02\cache\local"
python -B main.py prepare --build-dir runs/results/D02/build01
python -B main.py d02 --build-dir runs/results/D02/build01 --physical --output runs/results/D02/run03
python -B main.py audit-config --build-dir runs/results/D02/build01 --output runs/results/D02/run03/validation/audit.json
python -B main.py check --build-dir runs/results/D02/build01 -k "test_d02 or test_d01 or test_native_entry or test_project_layout or test_native_platform or test_configuration or test_config_audit or test_agent_migration or test_migration_boundaries or test_training_records" --basetemp runs/results/D02/run03/validation/pytest_tmp -o cache_dir=runs/results/D02/run03/validation/pytest_cache --junitxml=runs/results/D02/run03/validation/tests.xml
```

省略 `--physical` 只跑零物理时间的动作检查。初次 `dev01` 开发复核和 `run01` 尝试保留在本机。`run01` 在进入第一个推进循环前停止，需求模块的 7200.0 无法传入整数 range。修复使用原有回放模块的整数 7200，并检验每期 240 个检查点。正式 `run02` 与前两次的冷启动矩阵、历史矩阵、冷启动统计、逐案记录与汇总 5 份文件字节一致。构建缓存、原始 JUnit XML 与本地二进制保留在结果目录，发布审计、构建记录、测试清单和矩阵。

## 结果索引

- `bootstrap.npz` 的键为组名，第一维是初始化 0–127。每组相同的前 64 个初始化与 D01 核对。
- `actions.npz` 键为 `初始化-历史-组名`，索引 0 表示均值，1–16 为全维正向，17–32 为全维负向，33–48 和 49–64 仅扰动 V。索引 1 与 17 是第一对。另有按初始化保存的 D01 旧部署。
- `physical.json` 列出物理条件，`label` 追加动作索引，同名 JSON 的 `progress` 记录经过秒数、已接纳及未完成目标请求数。结清条目的 `pending` 是 7200 秒边界在途数。最后一个进度点才是追加真实流量后的未完成数。未结清条件的完整奖励字段为 null。
- `manifest.json` 保存主入口所写证据的哈希。配置审计和复核在主命令之后另存。下方代码用于从根目录复核已发布的正式记录。逐文件及计分复核为事后验算，CPU 比值用连续分配线性规划独立求解，未用于生成动作或选择样本。每项阶段工作量按部署矩阵允许的节点分配到非负流量，求最大 CPU 负荷率的最小值。

```python
from pathlib import Path
import numpy as np, json, hashlib
from scipy.optimize import linprog
p = Path('runs/results/D02/run02')
def read(f): return json.loads((p/f).read_bytes())
digest = lambda data: hashlib.sha256(data).hexdigest()
identity=read('identity.json')
manifest=read('manifest.json')
assert identity['sha']==manifest['sha']=='ee8eb8525998540f2dce39a97edd90fa08d23818'
assert not identity['sources_dirty']
assert read('validation/audit.json')['status']=='PASS'
if (p/'physical.dll').is_file():
 assert digest((p/'physical.dll').read_bytes())==read('diagnostic_build.json')['dll_sha256']
for f,v in manifest['files'].items(): assert digest((p/f).read_bytes())==v
same=['bootstrap.npz','actions.npz','observations.json','summary.json','cold.json']
for f in same:
 for directory in ['dev01','run01']:
  if (p.parent/directory/f).is_file(): assert (p/f).read_bytes()==(p.parent/directory/f).read_bytes()
cfg=json.loads(Path('configs/environment.yaml').read_bytes())
s=json.loads(Path('configs/services.yaml').read_bytes())
a=np.column_stack([s[k+'_stage'] for k in ['ram','ssd']])
b=np.column_stack([cfg[k+'_node'] for k in ['ram','ssd']])
cpu=np.array(cfg['cpu'])
work=np.array(s['work'])
owner=np.empty(28,dtype=int)
for k,c in enumerate(s['services']): owner[c]=k
masks=np.load(p/'actions.npz')
cold=np.load(p/'bootstrap.npz')
def legal(x):
 assert x.dtype==bool and x.shape[-2:]==(28,32) and x.any(-1).all()
 assert ((x.swapaxes(-2,-1)@a)<=b+1.e-9).all()
def cost(x):return 2/32*((x.T@a)/b).sum()
def load_ratio(x, rates):
 i,j=np.where(x)
 n=len(i)
 # Assign real work to hosts and minimize the largest capacity utilization.
 lhs=np.zeros((32,n+1)); lhs[j,np.arange(n)]=1;lhs[:,-1]=-cpu
 eq=np.zeros((28,n+1)); eq[i,np.arange(n)]=1
 r=linprog(np.r_[np.zeros(n),1],A_ub=lhs,b_ub=np.zeros(32),A_eq=eq,b_eq=work*np.array(rates)[owner],method='highs')
 assert r.success
 return r.fun
for k in cold.files:legal(cold[k])
for k in masks.files:legal(masks[k])
history={}
for key,sha in manifest['inputs'].items():
 raw=(Path('runs/results/D_DECISION_20261214')/key).read_bytes()
 assert digest(raw)==sha
 d=json.loads(raw);history[d['seed']]=d
assert len(history)==6
errors=[]
roll={}
for row in read('observations.json'):
 i,t,k=row['init'],row['seed'],row['arm']
 x=masks[f'{i}-{t}-{k}']
 assert len(x)==65
 assert x[0].sum()==row['copies'] and abs(.08*cost(x[0])-row['holding'])<1.e-12
 for mode,group in [('full',x[1:33]),('v_only',x[33:])]:
  c=group.sum(-1)
  stats=row[mode]
  assert np.array_equal(c.sum(-1),stats['copies'])
  assert np.array_equal((c[:16]!=c[16:]).sum(0),stats['per_stage_changes'])
  assert np.array_equal(np.where(np.ptp(c,axis=0)>0)[0],stats['stages_varying'])
 ratios=[load_ratio(xi,history[t]['plan']['prior_rps']) for xi in x[:33]]
 errors.extend(abs(np.array(ratios)-[row['prior']['ratio'],*row['full']['ratios']]))
 f=roll.setdefault(k,dict(prior_both_fit=0,mean_deficits=0,physical_mean_complete=0))
 f['prior_both_fit']+=int((np.array(ratios[1:]).reshape(2,16)<=1).all(0).sum())
 f['mean_deficits']+=int(ratios[0]>1)
outcomes=read('physical.json')
pairs={};count=0
for r in outcomes:
 i,t,k,z=r['init'],r['seed'],r['arm'],r['index']
 x=masks[f'{i}-{t}-{k}'][z];old=masks[f'{i}-old']
 assert digest(x.tobytes())==r['matrix'] and r['cohort']==history[t]['cohort'] and r['continuation']==history[t]['continuation']
 errors.append(abs(load_ratio(x,history[t]['plan']['observed_rps'])-r['observed']['ratio']))
 trace=read(r['label']+'.json')
 g=r['outcome']; steps=trace.pop('progress'); assert trace==r and r['label']==r['source']
 assert steps[-1][0]==r['new_physical_seconds'] and g['arrivals']==history[t]['plan']['n']
 hh=.08*cost(x)
 sw=.04*(cost(x & ~old)+.25*cost(old & ~x))
 assert abs(r['hold']-hh)<1e-10 and abs(r['switch']-sw)<1e-10
 if z==0: roll[k]['physical_mean_complete']+=int(g['complete'])
 else:pairs.setdefault(f'{i}-{t}',[]).append(g['complete'])
 if g['complete']:
  assert not steps[-1][2] and steps[-1][1]==g['arrivals'] and steps[-1][0]>=7200
  assert abs(-.01*g['mean']-hh-sw-r['reward'])<1.e-10
  assert abs(g['mean']-sum(g[k] for k in ['wireless','first','between','cpu']))<1e-6
  count+=1
 else:
  assert r['reward'] is None and 'mean' not in g
  assert g['pending']==steps[-1][2]>2500 and g['admitted']==steps[-1][1] and all(v[2]<=2500 for v in steps[:-1])
assert len(outcomes)==24 and len(set((r['matrix'],r['cohort']) for r in outcomes))==24
assert count==manifest['physics']['settled'] and max(errors)<1e-7
assert abs(sum(r['new_physical_seconds'] for r in outcomes)-manifest['physics']['seconds'])<1e-6
print(roll, pairs, len(errors), max(errors))
```
