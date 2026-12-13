# V3 Windows 复现

在项目根目录运行。使用 Python 3.11.7、Torch 2.11.0+cpu、NumPy 2.4.6、SciPy 1.17.1 和 Matplotlib。所有新结果写到同轮新子目录。已存在的文件保留，重跑要使用新的输出名。保留 Git 原始字节以便核对 SHA256。

## 仅用仓库中的小型证据

```powershell
$r='runs/results/URBAN_D_VALUE_V3_20261213'
python -B -m edge_joint.native7200.validation.urban_v3_audit "$r/replay"
python -B -m edge_joint.native7200.validation.urban_v3_report "$r/physical" "$r/redraw"
```

这两条命令使用已执行的物理记录，消耗 0 GS。审计检查公开文件、两种策略更新的梯度与模型指纹、已锁定评分与布局目标、实际执行矩阵和时间分解。图表重算每条轨迹、每个需求、每种子和每服务差值。只读重建的梯度不计入学习预算。无 DLL 及 S 时不能重跑物理。已发布的逐位评分、费用、时延、资源与请求指纹可独立查看。

## 实际执行与恢复

准备本机 [V2 依赖及训练原件](../URBAN_D_VALUE_V2_20261213/REPRODUCE.md)，包括 trial_seal.json 对应的全部文件、原 V2 holdout/solve1.json、城市档案、原 DLL 与 S 权重。运行身份记录了本机源文件及配置的原字节哈希，含历史配置 city_services.json。缺少时按原件恢复，不要自行替换。首次调用使用以下命令。原命令中的 run 和 physical 均已归档，不能直接重用这些输出名。

```powershell
$r='runs/results/URBAN_D_VALUE_V3_20261213'
python -B -m scripts.native_7200s env-d --run --urban-d-v3 --output "$r/run" *> "$r/run.log"
```

d4a3e675 在生成首条输入后线程启动停滞。仅存在 plans.json、input.json、requests.npy，首臂调用前必写的 ticks 和 hosts 都未出现。当时只终止本轮该子进程，保留并封存全部 14 个文件。恢复版 71d1d0cd 只读核验封存文件、冻结依赖和前后运行时，沿用六组已锁定的全部动作，不重跑优化或择优。

```powershell
python -B -m scripts.native_7200s env-d --run --urban-d-v3-locked --output "$r/physical" *> "$r/physical.log"
python -B -m edge_joint.native7200.validation.urban_v3_report "$r/physical" "$r/report"
python -B -m edge_joint.native7200.validation.urban_v3_audit "$r/verified" --check-local
```

后一审计额外读取完整的本机二进制记录，验证逐服务推理派发。以上两次入口合计只执行了一次 96 GS。若需在本机重新验证物理，复用锁定证据时仅运行带 --urban-d-v3-locked 的入口并指定全新输出名。完整从头重跑则选 --urban-d-v3 及全新输出名。现行入口将均值求解改为串行，再启动物理工作线程，运行时间可能影响通过的档位。两类复跑二选一，每次会产生最多 96 GS，不属于零窗口复核。重跑新的物理目录可将其传给 urban_v3_report 重绘，urban_v3_audit 只针对本次原归档。

### 最终回归测试

```powershell
$r='runs/results/URBAN_D_VALUE_V3_20261213'; New-Item -ItemType Directory -Force $r | Out-Null; if (Test-Path "$r/new_tests.log"){throw 'existing file'}; python -B -m pytest -q -p no:cacheprovider tests/native7200/test_bounded_density.py tests/native7200/test_row_policy.py tests/native7200/test_urban_v3.py tests/native7200/test_urban_step_review.py tests/native7200/test_urban_value.py tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/new_base" *> "$r/new_tests.log"; $code=$LASTEXITCODE; Get-Content "$r/new_tests.log" -Tail 18; exit $code
```

两次早期失败日志 check_tests.log、passed_tests.log 是测试夹具的键类型错误和模拟证书字段缺失。改为模拟 SciPy 返回状态后 170 项通过，日志为 regression.log。补充封存动作身份与业务差值测试后 172 项通过，见 final.log。此范围覆盖本轮和相关城市回归，未宣称全仓库测试通过。

### 修复后串行零 GS 复核

以下为额外核验的原命令，仅重新求解已选定档位，比较已锁定的目标与矩阵，并测试随后四线程启动。需要本机 V2、V3 原件。重复执行时把 serial_check.json 改成新文件名。

```powershell
$r='runs/results/URBAN_D_VALUE_V3_20261213'; @'
import json,torch,time,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from edge_joint.native7200.validation.urban_v3 import *
from edge_joint.native7200.validation.urban_v3_step import candidate
torch.set_num_threads(1)
hw=city_profile()['hardware']
state=cold(hw)
info=identity(json.loads((ROOT/'run/identity.json').read_bytes())['physics'])
plan=json.loads(load_interrupted(info).read_bytes())
prior=sealed_models(info,state)
checks=[]
for cert in plan['evidence']:
 s,p=cert['seed'],cert['policy']
 if p=='B':
  agent=candidate(s,state)
  raw=torch.load(ROOT/f'run/s{s}_v1.pt',map_location='cpu',weights_only=True)
  agent[0].load_state_dict(raw['model'])
  agent[1].load_state_dict(raw['optimizer'])
  assert fingerprint(agent[0])==raw['fingerprint']
 else:agent=prior[s,int(p=='A')]
 head=BoundedDensityHead(*resources(hw),plan['gap'])
 with torch.no_grad():
  act=proposal(agent,agent[0].scores(state).double(),head,None)
 record=dict(**head.certificate,seed=s,policy=p,matrix_sha256=sha256(act.solution.matrix).hexdigest(),latent_sha256=sha256(act.latent.numpy()).hexdigest())
 assert repeat_ok(cert,record)
 checks.append(record)
barrier=Barrier(4,timeout=10)
def worker(i):
 barrier.wait()
 return digest(ROOT/'run/locked.json')
with ThreadPoolExecutor(max_workers=4) as pool: workers=list(pool.map(worker,range(4)))
assert len(set(workers))==1 and workers[0]==digest(ROOT/'run/locked.json')
dump(ROOT/'serial_check.json',dict(source=info['commit'],gs=0,solves=checks,worker_barrier=len(workers),locked=workers[0]))
print([(r['seed'],r['policy'],r['seconds']) for r in checks],len(workers))
'@ | python -B -
```

### 本机依赖与位置

- V2 的 4 个原 D 检查点在 runs/results/URBAN_D_VALUE_V2_20261213/trial，哈希见上轮 trial_seal.json。
- V3 候选检查点为本轮 run/s15_v1.pt 和 run/s16_v1.pt，含原基网、行参数、冻结行均值、优化器、采样键、更新号与 Torch 随机状态。完整哈希见 interrupted.json。
- 原生模拟依赖 runs/results/URBAN_INFERENCE_20261213/study/2026122501/build/env_b_probe.dll 和 runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt。身份见 physical/identity.json 的 physics。实际请求、逐阶段派发、时钟和终态的 74 份 NPY 仅留在本机 physical/<需求键>/，约 1.07 GB，见 physical/receipt.json。首轮生成的第一条外生带另留在 run/20271401/。
- GPU 检查只使用 nvidia-smi 与当前解释器的 torch.version.cuda、torch.cuda.is_available()，未安装依赖、改动环境或进行 GPU 计时。
