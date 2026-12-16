# REBUILD06 复现与验收

运行代码为 [368017abf47e867e09d7b898d9933e3469123bf6](https://github.com/makaka233/edge_full_joint/commit/368017abf47e867e09d7b898d9933e3469123bf6)。使用分支 `rebuild/REBUILD06` 含附加核验脚本的版本。全部命令在现有项目根目录运行。以下记录已批准范围内的调用，复现实验另计预算。默认无子命令仍保留 REBUILD04 的一次更新入口。

## 1. 版本及引擎

Windows、Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu，网络使用单线程。使用 REBUILD04 通过等价验收的原生 DLL，SHA-256 为 `60d5c850dcb85b1993db7774468d604539fb354937290fc06427244c0f48ef08`。从该引擎提交至运行版本，`simulation/native` 无差异。

```powershell
$res = "runs/results/REBUILD06"
New-Item -ItemType Directory -Path $res -ErrorAction Stop
Copy-Item -LiteralPath runs/results/REBUILD04/acceleration-r1/engine.dll -Destination "$res/engine.dll"
Get-FileHash "$res/engine.dll"
python -B -m unittest discover -s tests -p "test_rebuild06.py" -v
```

新工作区没有该 DLL 时，可用本机 Zig 0.13.0 在同一目录重新构建。新构建可开启独立运行。恢复旧断点需要原 DLL 和原软件版本。

```powershell
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll"
```

## 2. 训练与恢复

[短窗配置](../../configs/rebuild06.json)每组 8 个独立需求种子，依次从 10000 开始。独立策略流从 20000 开始。初始参数与 REBUILD04 原始参数逐张量相同。每窗两个 7200 秒周期，从空系统开始，决策覆盖首装、有历史的正常边界和每个未结清的尾段边界。尾段新到请求参与竞争，计分范围保持不变。运行上限为 32 次更新和 512 个常规周期，同时受时间预算约束。

```powershell
python -B -u -m training.deployment train train-r1 --until-boundary 1
python -B -u -m training.deployment train train-r1 --resume --seconds 1050
```

第一条命令在首次真实边界退出。第二条从同一断点继续，包含恢复时的原生状态及需求观测核对。每次更新只用当前参数生成的实际动作。第一轮加上恢复后的限时训练，为冻结评估预留时间。计时从各调用开始，正在执行的共同步不抢占。实际完成数量以交接和检查点为准。复现固定数量时，可用 `--until-update N` 替换时间限制并提供充足的 `--seconds`。两个位置上限都是从运行起点的累计值。

- [正式配置](../../configs/rebuild06_week.json)保留 84 个常规周期和 12 期分段。以 `--config configs/rebuild06_week.json` 选择，需独立运行名。前六段传递本轨迹旧价值，第七段连同尾段一起结算。若配置 `steps_per_env` 等于 `window_periods`，则全窗结清后才更新。长窗只做逻辑测试，未运行七天训练。
- `--verify` 读取可信本地断点，核对清单、参数及仍活跃的物理边界后退出。评估恢复时也要传入同一权重。不要加载来历不明的 `checkpoint.pt` 或 `actions-*.pt`，这些文件包含 Python 对象。推理和冻结权重单独用 `weights_only=True` 读取。
- `checkpoint.pt` 原子替换，内含模型、优化器、随机流、待更新的轨迹和物理快照路径。活跃轨迹的两组 `slot*.state` 与同名 `.demand` 文件交替写入。复制断点须包含其所指文件。已结清轨迹无下一观测，不调用环境保存接口。保留计分窗后的实际动作，只有未结束的分段需要自举。
- `policy-000.pt` 是初始或冻结权重，训练后缀数字为已完成更新次数。`actions-*.pt` 的数字为段末共同边界序号，含原始观测、顺序、自由位、矩阵、联合对数概率和报告。`results.json` 保存汇总。分段更新期间的训练流不汇报冻结策略总平均。

## 3. 冻结评估

预先固定三个版本为初始、已完成更新次数一半向下取整、末次完成更新。按更新次数选定，不按性能回选。优先执行初始和末次，再执行中间版本。每组先用相同的 30000～30007 外生种子、40000～40007 策略流。若余量足够，三版均扩到第二组 30008～30015、40008～40015。总计最多 96 个常规周期。每个策略独立运行全部环境，参数冻结，动作分布与训练一致。一个版本出现未结清时保留该组结果，不替换种子，不把已完成子集的均值作为完整比较。

```powershell
$train = "$res/train-r1"
$n = (Get-Content "$train/results.json" -Raw | ConvertFrom-Json).updates.Count
$mid = [int][math]::Floor($n / 2)
python -B -u -m training.deployment evaluate eval-init --weights "$train/policy-000.pt"
python -B -u -m training.deployment evaluate eval-last --weights ("$train/policy-{0:D3}.pt" -f $n)
python -B -u -m training.deployment evaluate eval-mid --weights ("$train/policy-{0:D3}.pt" -f $mid)
python -B -m tests.verify_rebuild06 train-r1 eval-init eval-mid eval-last --critic
```

第一组的三个命令实际各加 `--seconds 240`。第二组只平移评价种子起点，运行名增加 `-b`，每次最多 160 秒，并受总截止时间约束。计时限制只在共同边界检查。

```powershell
$cfg = Get-Content configs/rebuild06.json -Raw | ConvertFrom-Json
$cfg.eval_demand_start = 30008
$cfg.eval_policy_start = 40008
$cfg | ConvertTo-Json | Set-Content "$res/eval-b.json" -Encoding Ascii
python -B -u -m training.deployment evaluate eval-init-b --weights "$train/policy-000.pt" --config "$res/eval-b.json" --seconds 160
python -B -u -m training.deployment evaluate eval-last-b --weights "$train/policy-014.pt" --config "$res/eval-b.json" --seconds 160
python -B -u -m training.deployment evaluate eval-mid-b --weights "$train/policy-007.pt" --config "$res/eval-b.json" --seconds 160
python -B -m tests.verify_rebuild06 train-r1 eval-init-b eval-mid-b eval-last-b
```

每组最后一条只读核验。没有原始 REBUILD04 检查点时可省略 `--critic`。逐步重算策略记录、累计面积，核对更新目标及跨版本到达数。平均时延为总计分请求时延除以总到达数再乘 1000，同时保留按种子差值及每条轨迹的最大边界在途量。不同策略下同一随机流可能消耗不同数量的抽样，配对不意味着每个自由位使用相同随机数。沿用 [REBUILD05 离线核算](../REBUILD05/PROTOCOL.md)的整数最大流检查常规周期新增工作是否存在算力硬缺口。只读取本次实际动作及下一观测中的历史桶，不进入策略或训练。

## 4. 部署

直接把线上环境的当前观测传给部署器。整个轨迹复用同一个对象以延续策略流。可在边界保存并恢复 `agent.rng.bit_generator.state`，同时保留环境与模型版本。对每个有效边界只调用一次 `act`。

```python
from pathlib import Path
import torch
from agents.deployment.inference import Deployer
from training.environment import read_catalog

def deploy_window(dll, env, weights: Path, policy_seed: int):
    torch.set_num_threads(1)
    agent = Deployer(read_catalog(dll), weights, policy_seed)
    while not env.report().done:
        env.step(agent.act(env.observe()))
    return env.report()
```

单次命令读取 NPZ 中的 `raw`（7016 个原始值）和 `valid`（有效槽数），写出 `$res/first-action.npy`。文件为阶段优先、连续的 22×32 uint8 矩阵。该命令每次从指定随机种子开始，适用于单次接口核对。多周期执行请使用上面的持久对象。

```powershell
python -B -m training.deployment deploy first-action --weights "$train/policy-000.pt" --seed 20000 --observation "$res/first-observation.npz"
```

本轮从首个动作文件读取种子 10000 第一个观测作为输入，单次命令的 704 位与训练实际首装逐位相等。该核对没有推进仿真。复核前可用以下代码生成输入。

```python
from pathlib import Path
import numpy as np
import torch

root = Path("runs/results/REBUILD06")
batch = torch.load(root / "train-r1/actions-0003.pt", weights_only=False, map_location="cpu")
raw, valid = batch[10000][0]["observation"]
np.savez(root / "first-observation.npz", raw=raw, valid=valid)
```
