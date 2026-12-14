# D_COMPETITION_20261214 · Agent-D 如何识别共享资源竞争

## 运行前登记

基线 `090962e638a48153c240fffdab0c1c31213de7eb`。独立分支 `research/d-competition-20261214`。本轮只研究 D 的信息交互。保持原 39 维输入来源、原初始化、原高斯探索、一次评分与首次合法生成、Finish-PF、费用、奖励、S 和 T。正式训练入口不切换。新增通道不指定副本数、偏好或 CPU 硬限制。

### 竞争信息如何传递

设旧部署为 $X$，最近完整到达历史给出阶段工作量率 $d_i=\lambda_{s(i)}w_i$。节点算力 $c_j$。同一阶段沿节点汇总得 $C_i=\sum_l X_{il}c_l$，排除当前节点得 $A_{ij}=C_i-X_{ij}c_j$。这些是可达算力，尚未扣除竞争。将每个阶段在其可用节点间按算力比例分摊，节点 j 上其他阶段的参考压力为

$$
P_{kj}=\sum_{i\ne k}X_{ij}d_i/C_i .
$$

空部署没有历史路由，消息为零。对于有覆盖的矩阵，参考分摊满足 $\sum_j c_j\sum_i X_{ij} d_i/C_i=\sum_i d_i$。这只是用来传递信息的守恒参考。实际 S 自主选点，链路和队列会改变工作量分布。另用可学习门控汇总同节点其他阶段的特征，保留竞争强度和组成。网络一次前向计算完整矩阵，阶段分量与阶段内相对位置分量并行计算，残差输出层从零开始，初始分数严格等于原 D。

### 检验方法

只在比较入口训练竞争观测分支。目标是辨识某节点实际收到的 CPU 工作量，不能把观测值直接写入部署偏好。对旧矩阵中没有阶段 k 的位置，该节点收到的工作全部来自其他阶段。监督量是该节点在下一批 60 秒真实流量中收到的 CU 除以 60 秒和节点算力，取 log1p 后用均方误差拟合。分母使用相同物理时长。该量包括尚未处理完的已提交工作，不是完成率、瞬时队长或 E2E。未来流量只供离线检验。禁止将标签、估计误差或参考压力加入系统 Reward。

同参数、同起点的 A 只在单个位置用共享网络，B 增加上述跨节点、跨阶段消息。保持相同的训练样本、次序和更新预算。初始化 13、14，各 240 次 Adam 更新，学习率 0.003，批次 8，使用末次状态。网络诊断用第一 GS 的完整历史。8101–8108 用于学习，8201–8204 仅留出检验。每个需求产生 4 个独立合法旧矩阵，随机键为 100×需求种子加序号 0–3。每张附一张干预矩阵，仅撤去非观察侧节点上已有观察侧替代的副本，观察侧按序号奇偶选半数节点。只用于辨识，原策略不受此规则限制。

干预阶段按阶段序号奇偶与矩阵序号整除 2 的结果相同来选，另一半保留给相同输入的比较。每对以空队列开始，共用第二 GS 首 60 秒相同请求与在途感知调度，共 96 次观测。不在窗口结束时计算未结请求时延，保留所有未结数。只在目标阶段不驻留、观察节点及该阶段的 39 维特征在两臂完全相同的位置做配对检验。每个节点等权，不能把 28 个阶段当作 28 个独立节点。另在 D_QUALITY 的 6 张均值部署上各测 60 秒作外部检查。总上限 102 次短观测，0 训练 GS，无完整时延评价。

主判据为两个初始化分别在留出需求上的节点压力绝对误差、同输入配对变化绝对误差均优于 A。报告全部需求、无变化、退化和外部检查。另核对初始动作等价、输入隔离、资源守恒和策略梯度能否传入新增路径。通过只表示能识别竞争，不表示部署质量、收益或收敛已改善。

## 结论

**两个初始化均通过竞争识别判据。** 在四组未参与学习的需求上，新增信息让网络更准确地判断哪些节点正承受其他阶段的工作，以及其他节点失去替代副本时压力会怎样变化。保留该分支用于下一步部署学习对照。未启用正式训练，不能据此认定 D 已能生成更好的部署。

### 1　实际案例

取留出集首个案例 8201、矩阵 0、节点 0。该节点前后均部署阶段 11、16、22，算力始终为 6 CU/s。其他节点上阶段 22 的替代副本由 1 个变为 0 个，阶段 16 也少了一个副本。两次输入同一批 12,318 个请求。多个阶段同时变化，不能把全部效应归给阶段 22。

以未在此处部署的阶段 1 观察节点 0。它的 39 维逐格特征完全相同。

|CPU 提交量除以可用算力和时间|变化前|变化后|变化量|
|---|---:|---:|---:|
|仿真器实测|1.096|2.409|+1.314|
|逐格网络，初始化 13|0.446|0.446|0|
|竞争网络，初始化 13|0.651|1.452|+0.801|
|逐格网络，初始化 14|0.455|0.455|0|
|竞争网络，初始化 14|0.755|1.556|+0.801|

相同的局部特征经过相同的确定性逐格函数必然得到同一结果。跨节点汇总让阶段 22 看见自己的替代算力减少，跨阶段汇总再让节点 0 上的其他决策看见这一变化。新网络仍低估了压力增幅。数值大于 1 表示窗口内提交的工作超过可处理总量，不能解释为 CPU 实际利用率超过 100%。

### 2　配对结果

单位均为无量纲压力的平均绝对误差，越小越好。节点压力按未驻留阶段的逐格绝对误差先在各节点内平均，再对节点、窗口和需求等权平均。变化误差仅计算相同局部输入的 16 个观察节点。外部检查使用前轮均值部署和本轮独立短窗，不是上轮的两小时 E2E。

|初始化|网络|留出节点误差|留出变化误差|外部节点误差|
|---|---|---:|---:|---:|
|13|逐格|0.22864|0.14834|0.23191|
|13|竞争|0.12707|0.09308|0.14522|
|14|逐格|0.22905|0.14834|0.23215|
|14|竞争|0.12959|0.09430|0.14533|
|无训练|直接用比例分摊 P，事后检查|0.14965|0.11696|0.18069|

|留出需求|13 节点误差 A→B|14 节点误差 A→B|13 变化误差 A→B|14 变化误差 A→B|
|---|---:|---:|---:|---:|
|8201|0.2707→0.1771|0.2698→0.1806|0.2003→0.1561|0.2003→0.1593|
|8202|0.2211→0.1069|0.2197→0.1101|0.0854→0.0551|0.0854→0.0542|
|8203|0.1933→0.0900|0.1979→0.0942|0.1522→0.0769|0.1522→0.0785|
|8204|0.2294→0.1343|0.2289→0.1334|0.1555→0.0842|0.1555→0.0852|

- 相对逐格网络，节点误差分别下降 44.43%、43.42%，变化误差下降 37.25%、36.43%。A 和 B 的诊断可学习参数均为 2,425，使用相同初始化和批次。
- 直接用守恒分摊已能改善部分误差。B 相对该参考又降低节点误差 15.09%、13.40%，变化误差 20.42%、19.37%。这说明物理信息和学习校准都起作用，未单独识别门控网络的贡献。没有将这些收益记为强化学习收益。
- 事后逐节点看变化方向。256 个观察节点配对中，1 个实际不变。其余 255 个中，两种初始化分别均有 182 个方向正确、31 个相反、42 个无响应。逐格网络均无响应。方向按同一节点可比位置的平均预测差计算，小于 1e-6 视为数值零。这些节点共享需求，不是独立随机种子。
- 共 102 次 60 秒独立观测，累计推进 6,120 秒。15 份请求流按轨迹去重后共 115,446 个到达，重复输入累计 780,006 次。观测末尾累计 109,399 个在途，最高 4,804 个（8201、2-intervention）。16 项超过 2,500，均保留。这里测已提交工作，不对未完成请求做结算或填入惩罚。严重积压可能阻止后续阶段及时到达 CPU，实际提交量不能替代总需求或 E2E。最大工作量误差 9.10×10⁻¹² 以内，容量误差 1.88×10⁻¹² 以内。

### 3　进入 D 的方式与边界

[CompetitionMatrix39](../../agents/deployment/policy.py#L34-L81)接受原 39 维观测，直接恢复需求、旧矩阵和资源。B 为每个阶段计算其他节点可达算力，并向共用节点发出按参考压力加权的 8 维可学习门控消息。每个目标排除自身。A 保持相同网络参数，按本地节点算力和副本数估计替代容量，门控只能读本地。A/B 区别是信息可达范围，同时涉及物理汇总和门控消息。检测器不读取下一窗请求。

设每个位置的隐藏表示与预测压力经两个可学习输出给出 $b_{kj},v_{kj}$。最终为 $Z_{kj}=Z^0_{kj}+\bar b_k+v_{kj}-\bar v_k$，横线为跨节点均值。竞争通道不规定压力变高时必须加分或减分。新输出层初始为零，首个策略更新可以改变输出层，随后梯度才能进入消息分支。[测试](../../tests/native7200/test_formal_training_semantics.py)检查守恒、批次独立性、相同局部输入、初始评分与采样一致、两次单元测试更新后的梯度可达性。单元测试优势不计作真实训练。

本轮训练了压力观测分支，原 D 和新增部署评分头在诊断期间冻结。逐张检查 102 组输入的最终评分均与原 D 相同。保存的 probe 权重只用于复核感知，不能作为已经改善的部署策略。没有修改正式 StrictP8、优化器、S、T、CPU、费用或请求生成。配置登记表只更新了来源与 D 源码指纹，旧版冻结审计和严格检查点应在其原提交复核。

**下一项验收**　单独比较相同原始反馈和相同预算下，竞争信息是否使实际均值矩阵的关键阶段获得足够算力，同时降低同请求完成时延。保留全部失败项。不能把压力预测精度或新增副本数当作部署质量。

## 交付与复现

运行提交 `8a7d0e345d79f603e94c2da8881314eb1562561a`。[实验入口](../../comparison/physical.py#L2342-L2499) · [配置与运行身份](../../runs/results/D_COMPETITION_20261214/run01/manifest.json) · [130 项专项测试](../../runs/results/D_COMPETITION_20261214/tests.xml) · [完整日志](../../runs/results/D_COMPETITION_20261214/run01/console.txt)。Windows Zig 构建有工具链 libunwind 声明警告，运行退出码 0。使用本机 NumPy 2.4.6 和 PyTorch 2.11.0+cpu，未安装或改变依赖。

[外生指纹与 CPU/链路记录](../../runs/results/D_COMPETITION_20261214/run01/observations.json) · [输入特征与实际矩阵](../../runs/results/D_COMPETITION_20261214/run01/inputs.npz) · [逐位置预测](../../runs/results/D_COMPETITION_20261214/run01/predictions.npz) · [逐需求误差和全部诊断损失](../../runs/results/D_COMPETITION_20261214/run01/metrics.json) · [复核及权重 SHA256](../../runs/results/D_COMPETITION_20261214/verification.json)。4 份诊断权重仅留在本机 run01/probe-*.pt。已从归档输入重新训练四个探针，960 次损失、全部预测和每个参数张量均逐位一致。

根目录 PowerShell 复跑。原机使用已校验的 FINISH_PF 构建，其他机器可指定新的 FAST_NATIVE_BUILD_DIR 并先运行 `python -B main.py prepare`。比较入口另行构建同源诊断 DLL。原运行输出 run01，复跑使用新目录。

```powershell
$r='runs/results/D_COMPETITION_20261214'
$base='runs/results/D_QUALITY_20261214/run01'
$env:FAST_NATIVE_BUILD_DIR=(Resolve-Path 'runs/results/FINISH_PF_20261214/build02').Path
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$r/cache/global"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$r/cache/local"
$env:PYTHONDONTWRITEBYTECODE='1'
New-Item -ItemType Directory -Force -Path $r | Out-Null
python -B main.py physical --d-competition "$base" --output "$r/run02"
python -B -m pytest -q -p no:cacheprovider tests/test_comparison.py tests/test_native_entry.py tests/native7200/test_agent_migration.py tests/native7200/test_formal_training_semantics.py tests/native7200/test_config_audit.py --basetemp "$r/test02" --junitxml="$r/test02.xml"
```

<details>
<summary>利用已提交的观测复算并重建四个探针，无需推进物理时间</summary>

在项目根目录运行以下 Python。

```python
from pathlib import Path
from hashlib import sha256
import numpy as np,json
from comparison.physical import validate,pressure_errors,E,S
p=Path('runs/results/D_COMPETITION_20261214/run01')
rec=json.loads((p/'observations.json').read_text())
files=np.load(p/'inputs.npz',allow_pickle=False)
x,f=files['matrices'],files['features']
y=np.array([r['cpu'] for r in rec])
stats=json.loads((p/'metrics.json').read_text())
pred=np.load(p/'predictions.npz',allow_pickle=False)
for j,r in enumerate(rec):
 validate(x[j],False)
 assert sha256(x[j].tobytes()).hexdigest()==r['matrix']
 np.testing.assert_array_equal(f[j,:,:,11],x[j])
 if r['case'].endswith('intervention'):
  assert rec[j-1]['trace']==r['trace'] and rec[j-1]['prior']==r['prior']
  assert (x[j]<=x[j-1]).all()
  m=np.arange(32)%2==int(r['case'][0])%2
  assert (x[j,:,m]==x[j-1,:,m]).all()
for k in pred:
 assert {str(s):g for s,g in pressure_errors(f,y,pred[k],rec).items()}==stats[k]['errors']
c=np.array(E['cpu'])
d=16*f[:,:,:,0]*f[:,:,:,9]
load=x*d/(x@c)[:,:,None]
ref=load.sum(1,keepdims=True)-load
raw=pressure_errors(f,y,ref,rec)
sts={k:{int(s):i for s,i in v['errors'].items()} for k,v in stats.items()}
sts['split']=raw
def avg(k,metric='node',seeds=range(8201,8205)):
 return float(np.mean([sts[k][s][metric] for s in seeds]))
changes=[]
for i,r in enumerate(rec):
 if r['seed'] in range(8201,8205) and r['case'].endswith('intervention'):
  for j in range(int(r['case'][0])%2,32,2):
   mask=(x[i,:,j]==0)&(f[i,:,j,:]==f[i-1,:,j,:]).all(-1)
   act=y[i,j]-y[i-1,j]
   pn={k:float((pred[k][i,mask,j]-pred[k][i-1,mask,j]).mean()) for k in pred}
   changes.append((r['seed'],r['case'],j,act,pn))
def sign(a):
    return np.where(abs(a)<1e-6,0,np.sign(a))
summary={}
for k in sts:
    d=summary[k]=dict(node=avg(k),change=avg(k,'change'),external=avg(k,seeds=range(7401,7404)))
    if k in pred:
        truth=sign(np.array([v[-2] for v in changes]))
        estimate=sign(np.array([v[-1][k] for v in changes]))
        d.update(correct=int(sum(estimate*truth>0)),opposite=int(sum(estimate*truth<0)),
                 no_response=int(sum((estimate==0)&(truth!=0))),flat=int(sum(truth==0)))
print(json.dumps(summary,indent=2))
import torch
from comparison.physical import _pressure_probe
torch.set_num_threads(1)
for i in (13,14):
 for kind in ('local','peers'):
  key=f'{kind}-{i}'
  r, pr, net = _pressure_probe(torch.from_numpy(f),y,rec,i,kind=='peers')
  assert np.array_equal(pr,pred[key])
  assert np.array_equal(r['loss'],stats[key]['loss'])
  path=p/f'probe-{key}.pt'
  if path.is_file():
   saved=torch.load(path,weights_only=True,map_location='cpu')
   assert all(torch.equal(v,saved[k]) for k,v in net.state_dict().items())
  print(key,'probe and predictions reproduced',len(pr))

```

</details>
