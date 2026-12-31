# REBUILD203 复核说明

## P203-12 与 P203-13

[系统生成和完整对照](P12.md) 与 [同源联合决策](P13.md)。完成后运行 `python -B -m simulation.audit203 complete p12` 与 `python -B -m simulation.audit203 routed p13 p12`。以下仅复算已保存的 P12 全量账本，未参与策略选择。PowerShell 在项目根执行。

```powershell
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; @'
from training.physical203 import ROOT, make
import numpy as np,json
from collections import Counter
d=ROOT/'p12'
seeds=[*range(2034401,2034409),*range(2034501,2034509)]
A=['whole_service','easy','layers']
tot={a:[] for a in A}
f=Counter()
for seed in seeds:
 w=make(seed,1,'sized')
 n=len(w['ram'])
 work=w['work']
 lo=w['offset'][:-1]
 fit=np.logical_and.reduce([np.add.reduceat(w[k],lo)[:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
 f[(np.unique(work.T,axis=0).shape[0],len(np.unique(work.argmin(1))))]+=1
 for a in A:
  pr=d/f'{seed}_{a}'
  j=json.loads(pr.with_suffix('.json').read_text());z=np.load(pr.with_suffix('.npz'))
  v=z['visits'][0]
  t=z['stats'][0].sum(0)
  x=z['target'][0]
  if a=='easy':other=x
  m=dict(N=t[0],total=t[2],cpu=t[4],wire=t[5],solo=t[7],extra=t[4]-t[7],ingress=t[19],mid=t[20],wire0=t[11],wirewait=t[5]-t[11],floor=t[23]-t[3],upload=t[3],
       v=v.sum(),fast=v[work==work.min(1)[:,None]].sum(),closed=v[~fit[w['biz']]].sum(),
       cores=z['offered'][0].sum(),capacity=w['cpu'][:48].sum()*300,edge=t[14]-t[0],remote=t[13],logical=t[10],sent=t[12],
       chosen=j['open_probe_ms']['selected'],ram=(x.T@w['r']).sum(),avail=w['ram'].sum(),disk=(x.T@w['s']).sum(),allssd=w['ssd'].sum(),n=int(n),
       diff=int(np.sum(x!=other)) if a=='layers' else 0)
  tot[a].append(m)
print(f)
for a in A:
 def S(key):return float(sum(r[key] for r in tot[a]))
 print(a, {k:round(1e3*S(k)/S('N'),3) for k in 'total upload cpu solo extra wire ingress mid wire0 wirewait floor'.split()})
 print('ratios', {k:round(100*S(k)/S(y),2) for k,y in [('fast','v'),('closed','v'),('cores','capacity'),('remote','edge'),('sent','logical'),('ram','avail'),('disk','allssd')]})
 print('choices',Counter(m['chosen'] for m in tot[a]),'diff',int(S('diff')))
print('systems',[(x['seed'],round(x['beats_easy_ms'],2),round(x['net_ms'],2)) for x in json.loads((d/'complete.json').read_text())['systems']])
'@ | python -B -
```

## P203-11 及之后

运行时库已更名，P203-11 不覆盖历史运行中的 physical203.dll。源码 99bccb88933b2d7caf94c0545bd8fa7cae38ec45 的物理运行命令见 [P11](P11.md)。统计用当前 audit203，已补抽象分布的分组文件名。原有标签禁止覆盖。如需在本地复算请改用新标签。当前版仅限物理对照。

```powershell
$base=(New-Item -ItemType Directory -Force runs/results/REBUILD203).FullName
$cc=Resolve-Path runs/results/REBUILD199/compiler/ziglang/zig.exe
$env:ZIG_GLOBAL_CACHE_DIR=(Resolve-Path runs/results/REBUILD200/zig_cache).Path
$env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"
$env:TEMP=$base
$env:TMP=$base
& $cc c++ -O3 -std=c++17 -shared simulation/edge203.cpp -o "$base/physical203bound.dll"
if($LASTEXITCODE -ne 0){throw "compile failure"}
Get-FileHash "$base/physical203bound.dll"
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; python -B -m pytest -p no:cacheprovider -q tests/test_physical203.py
python -B -m simulation.scope203
```

scope203 对已存在的 scope_joint.json 拒绝覆写。记录的 DLL SHA256 为 3B09FC3AB7CE2F4BCFCA8AF971D7833686795E44659F08DCD5BAA23D277BF3A6。编译路径或工具链变化可能改变二进制摘要。保留原库并从有版本记录的源码复核。

## 仅为复核旧结果

以下两组的服务整体部署均允许分阶段跨完整副本执行，不符合现行定义。复现需各自源码和当时的原库，切勿把现行绑定规则下的复跑当作历史结果。

```powershell
# 665c476a0decc51b9c79b36423075be3c19f1f2b
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; python -B -m training.deployment physical203 --label p9 --profile matched --seeds 2034506 2034507 2034501 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408 2034502 2034503 2034504 2034505 2034508 --arms whole_service layers easy --hours 4 --jobs 6
# 26b49bce1ded270ef6041b928465d6690cd3142d
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; python -B -m training.deployment physical203 --label p10 --profile products --seeds 2034506 2034507 2034501 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408 2034502 2034503 2034504 2034505 2034508 --arms whole_service layers easy --hours 4 --jobs 5
```

## 早期记录

在项目根用 PowerShell。默认实验路径拒绝覆盖旧单元。以下列出复现命令，在同一机器复现时用不同 label，并在对应审计命令使用相同新名称。无需网络、历史检查点或任何训练入口。physical203 是项目主程序分派的纯物理子命令。

## 构建和验证

```powershell
$base=(New-Item -ItemType Directory -Force runs/results/REBUILD203).FullName
$cc=Resolve-Path runs/results/REBUILD199/compiler/ziglang/zig.exe
$env:ZIG_GLOBAL_CACHE_DIR=(Resolve-Path runs/results/REBUILD200/zig_cache).Path
$env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"
$env:TEMP=$base
$env:TMP=$base
& $cc c++ -O3 -std=c++17 -shared simulation/edge203.cpp -o "$base/physical203.dll"
if($LASTEXITCODE -ne 0){throw "compile failure"}
Get-FileHash "$base/physical203.dll"
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; python -B -m pytest -p no:cacheprovider -q tests/test_physical203.py
python -B -m simulation.ledger203
```

本机使用已存在的 Zig C++ 工具链，路径中的编号仅标识安装位置。可在新机器用 zig c++ -O3 -std=c++17 -shared 编译同一源码。Windows 实测物理库哈希以各 JSON 的 dll 字段为准。依赖 Python、NumPy、SciPy，测试另需 pytest。浮点重排在不同机器上可能引起轨迹分歧。完整保留 json、npz、progress，缺单元时不执行配对审计。不要覆盖历史数据。

## 有效执行顺序

```powershell
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1;
python -B -m training.deployment physical203 --profile hybrid --label paired --seeds 2034201 2034202 2034203 2034204 2034205 2034206 2034207 2034208 --arms whole staged --jobs 6 --hours 4
python -B -m simulation.audit203 paired whole staged 2034201 2034202 2034203 2034204 2034205 2034206 2034207 2034208
python -B -m training.deployment physical203 --profile hybrid --label freedom --seeds 2034201 2034202 2034203 2034204 2034205 2034206 2034207 2034208 --arms bundled free --jobs 6 --hours 4
python -B -m simulation.audit203 freedom bundled free 2034201 2034202 2034203 2034204 2034205 2034206 2034207 2034208
python -B -m training.deployment physical203 --profile native --label native_frame --seeds 2034301 2034302 2034303 2034304 2034305 2034306 2034307 2034308 --arms bundled free --jobs 6 --hours 0
python -B -m simulation.audit203 native_frame bundled free 2034301 2034302 2034303 2034304 2034305 2034306 2034307 2034308
python -B -m training.deployment physical203 --profile portfolio --label portfolio_frame --seeds 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408 --arms chains layers --jobs 6 --hours 0
python -B -m simulation.audit203 portfolio_frame chains layers 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408
python -B -m simulation.exchange203 portfolio_frame chains layers
python -B -m training.deployment physical203 --profile portfolio --label portfolio_full --seeds 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408 --arms chains layers --jobs 8 --hours 4
python -B -m simulation.audit203 portfolio_full chains layers 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408
python -B -m simulation.exchange203 portfolio_full chains layers
python -B -m training.deployment physical203 --profile portfolio --label check_frame --seeds 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508 --arms chains layers easy --jobs 4 --hours 0
python -B -m simulation.audit203 check_frame chains layers 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508
python -B -m simulation.exchange203 check_frame chains layers
python -B -m simulation.audit203 check_frame easy layers 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508
python -B -m simulation.exchange203 check_frame easy layers
```

hours 0 表示独立 300 秒压力检查，仅有一个供给帧，无 15 分钟边界。其 stable 布尔值不能证明持续承载。hours 4 为连续 14,400 秒，16 个需求帧、48 个供给帧，部署时刻是零时。部署机会上限每 4 小时一次，通过 dynamic 可在超过一周期时观察真实连续状态。没有固定按天重部署，也没有额外智能体做连续分配。此处未对多日动态 D/S/T 进行验收。

## 完整面板及服务整体部署复核

```powershell
python -B -m simulation.validate203 main
python -B -m training.deployment physical203 --profile portfolio --label check_full --seeds 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508 --arms chains layers easy --jobs 7 --hours 4 --certify-open
python -B -m simulation.audit203 check_full easy layers 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508
python -B -m simulation.exchange203 check_full easy layers
python -B -m simulation.validate203 stages
python -B -m training.deployment physical203 --profile portfolio --label portfolio_full --seeds 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408 --arms whole_service --jobs 4 --hours 4
python -B -m training.deployment physical203 --profile portfolio --label check_full --seeds 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508 --arms whole_service --jobs 4 --hours 4 --certify-open
python -B -m simulation.audit203 portfolio_full whole_service layers 2034401 2034402 2034403 2034404 2034405 2034406 2034407 2034408
python -B -m simulation.exchange203 portfolio_full whole_service layers
python -B -m simulation.exposure203
python -B -m simulation.support203
```

同一路径下的不同策略生成不同文件。以上仅在新复现路径依次运行，长时积压单元可能迟迟未结清。仅当对应的八组文件全部存在后，执行该组汇总。以下第二面板的两项服务整体部署汇总保留为复核命令，缺少任何单元不得汇总。

```powershell
python -B -m simulation.audit203 check_full whole_service layers 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508
python -B -m simulation.exchange203 check_full whole_service layers
python -B -m simulation.audit203 check_full chains layers 2034501 2034502 2034503 2034504 2034505 2034506 2034507 2034508
python -B -m simulation.exchange203 check_full chains layers
python -B -m simulation.validate203 check
```

## 读数

- 主引擎的双精度时间单位为秒，工作为核秒，数据量为 MiB，物理端口与有向链路单位为 MiB/s。统计均值按累计秒数除以真实请求数乘 1000。有线分子为入口与阶段间秒数之和。中间张量累计量含同机，实际传输量只含跨机，两个数都不按跳重复计。逐链路工作账按所经边计量。
- 每单元 JSON 保存部署策略、源码、哈希、外源、用时、求解及守恒检查、每类时延和流量。NPZ 包含资源、状态、实际部署和访问量。流量及时间归一误差的校验阈值是 1e-7。共同外源核对包含每个请求的上行结束时间与随机标记摘要、区域业务到达数和每类上传量。中间数据按生成次序累加，两个策略完成次序不同，仅对该和允许相对 1e-12 的舍入误差。
- audit.json 和 audit_easy.json 分别与服务整体部署和简单分阶段部署配对。稳定标记的工程阈值不等于优质部署。95% 区间按独立系统对等权有放回抽样 20,000 次，每次重算请求加权相对差。八个系统对总体分布不确定性的约束有限。exchange.json 另以实际执行次数核对无法容纳整个服务的节点上得到利用的机会，按名义核秒加权时不能当作实际核秒。
- 公开峰值不等于实测。批量检索算子热集、每次访存/算术工作、有效带宽系数、产品渗透分布均为可推翻的抽象假设。突发期间无缓冲配额和排队准入。连续分配最优性属于当前事件时刻，S 的后缀估值和 D 的搜索均无全局最优保证。
