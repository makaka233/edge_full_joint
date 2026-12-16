# REBUILD08 运行与复核

本轮运行提交 [5b7d9d2c7fac2c8eb4027dc1294f802e019017f9](https://github.com/makaka233/edge_full_joint/commit/5b7d9d2c7fac2c8eb4027dc1294f802e019017f9)。使用原项目根目录、原入口和本轮分支的测试脚本。前轮已记录[双版本配对协议](../REBUILD07/PROTOCOL.md)。本轮只增加 `center=true`，其余训练、需求、评估配置一致。没有改动原生仿真或调度。

## 1. 准备

使用 Windows、Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu。使用同一份原生引擎，SHA-256 为 `60d5c850dcb85b1993db7774468d604539fb354937290fc06427244c0f48ef08`。若是新工作区，参照 [REBUILD06 构建步骤](../REBUILD06/PROTOCOL.md)在新目录构建。已有运行不得覆盖，不用新编译的 DLL 恢复旧断点。

```powershell
$dir = "runs/results/REBUILD08"
$cfg = "configs/rebuild08.json"
New-Item -ItemType Directory -Path $dir -ErrorAction Stop
Copy-Item -LiteralPath runs/results/REBUILD07/engine.dll -Destination "$dir/engine.dll"
Get-FileHash "$dir/engine.dll"
python -B -m unittest discover -s tests -p "test_rebuild08.py" -v
```

旧轮引擎齐全时可用 `-p "test_rebuild0[4678].py"` 联合检查。新增测试使用未推进的环境初始观测，验证前轮和本轮首装一致、静态容纳掩码、均值对参数的导数、平移不变性和阶段间分差。

## 2. 固定训练与配对预算

新运行以[配置](../../configs/rebuild08.json)为准。首装 688 个单独可放置的位置计算一次均值，初始化一个标量。后续每个观测重新计算共享网络的当前均值并替换成可学习标量。初始参数种子 20261216。8 条并行轨迹各计分两期，尾段继续自然到达，全部结清后进行一次更新。外生种子 10000～10111 和策略种子 20000～20111。最多 14 批、224 个常规周期。评价冻结初始权重和最后完成更新的权重，不选中间最佳值。每版 24 条轨迹，外生种子 30000～30023，策略种子 40000～40023，共 96 个常规周期。最后 8 对是 REBUILD07 新增的组，本轮沿用，不能再称为首次使用的种子。

记录本轮执行的命令如下。总仿真时间上限约 20 分钟，不中断正在执行的单个共同步。本轮运行不意味着批准再次复跑。

```powershell
$limit = (Get-Date).AddMinutes(20)
python -B -u -m training.deployment train train-r1 --config $cfg --seconds 770
if ($LASTEXITCODE -ne 0) { throw "Training failed" }
$n = (Get-Content -Raw "$dir/train-r1/results.json" | ConvertFrom-Json).updates.Count
foreach ($pair in @(@("eval-init",0),@("eval-last",$n))) {
    $seconds = [int](($limit - (Get-Date)).TotalSeconds - 3)
    if ($pair[0] -eq "eval-init") { $seconds = [int]($seconds / 2) }
    if ($seconds -lt 2 -or $n -eq 0) { break }
    $name = $pair[0]
    $weights = "$dir/train-r1/policy-{0:D3}.pt" -f $pair[1]
    python -B -u -m training.deployment evaluate $name --config $cfg --weights $weights --seconds $seconds
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
}
```

## 3. 复核与使用

```powershell
python -B -m training.deployment train train-r1 --config $cfg --verify
python -B -m tests.verify_rebuild06 train-r1 eval-init eval-last --center --critic
python -B -m tests.verify_rebuild07 --center
```

上述命令不推进仿真，不更新权重。仅从可信本地文件载入检查点，缺少 REBUILD04 旧观测时可省略 `--critic`。第一份脚本逐步重算实际条件采样、联合得分、估值、累计面积、更新目标及两版的配对到达数。第二份核对部署接口输出、逐前缀算力抽样误差、实际动作的最大流硬缺口、首装评分的梯度耦合、全选比例及分组时延。组均值按所有计分请求加权，轨迹差值按相同种子配对计算。

已训练权重的连续使用方法如下。环境句柄传入时应位于有效决策边界。整个轨迹复用一份策略随机流，实际运行需遵守对应预算。

```python
from pathlib import Path
import torch
from agents.deployment.inference import Deployer
from training.environment import read_catalog

def load_agent(dll, policy_seed):
    torch.set_num_threads(1)
    weights = Path("runs/results/REBUILD08/train-r1/policy-014.pt")
    return Deployer(read_catalog(dll), weights, policy_seed)

def deploy_one_period(agent, env):
    layout = agent.act(env.observe())
    return env.step(layout)
```

单次命令的 NPZ 输入使用真实边界的 `raw` 和 `valid`，输出为连续、阶段优先的 22×32 uint8 数组。用于验证的首个观测来自 `eval-last` 第一份动作记录中种子 30000 的第一步。

```powershell
python -B -m training.deployment deploy first-action --config $cfg --weights "$dir/train-r1/policy-014.pt" --seed 40000 --observation "$dir/first-observation.npz"
```
