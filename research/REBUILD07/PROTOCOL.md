# REBUILD07 运行协议

运行提交 [ee2934a8c90316fc8d56755d28dc264dcb3e5d97](https://github.com/makaka233/edge_full_joint/commit/ee2934a8c90316fc8d56755d28dc264dcb3e5d97)。在同一工作区的项目根目录运行。附加离线核验使用本轮分支随后的测试文件。仅运行短窗。跨版本对照以 REBUILD06 旧记录为准，没有重跑旧策略。

## 1. 运行准备

Windows、Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6。继承 REBUILD06 已验收 DLL，SHA-256 为 `60d5c850dcb85b1993db7774468d604539fb354937290fc06427244c0f48ef08`。本轮不修改引擎。新工作区没有动态库时，按 [REBUILD06 构建步骤](../REBUILD06/PROTOCOL.md)重新编译至本轮目录。恢复断点须匹配原库、代码和依赖。

```powershell
$dir = "runs/results/REBUILD07"
$cfg = "configs/rebuild07.json"
New-Item -ItemType Directory -Path $dir -ErrorAction Stop
Copy-Item -LiteralPath runs/results/REBUILD06/engine.dll -Destination "$dir/engine.dll"
Get-FileHash "$dir/engine.dll"
python -B -m unittest discover -s tests -p "test_rebuild07.py" -v
```

已有旧轮依赖时用 `-p "test_rebuild0[467].py"` 合并验证。旧观测测试从 REBUILD06 第一批读取 24 个边界输入，不推进环境。新工作区缺少旧文件时跳过该项。独立标量计算与可微实现核对概率、每一步误差及联合得分，另用有限差分核对跨节点梯度、强制位和裁剪区内的梯度。

## 2. 固定配置与预算

[配置](../../configs/rebuild07.json)中的 `feedback` 开启算力偏差反馈和可学习阶段偏置。旧配置保持原行为。无子命令是 REBUILD04 的历史入口，REBUILD07 的训练、评估和单次部署均显式指定配置。

- 网络初始化种子 20261216，新增的 22 个偏置全为零。原始参数逐张量与旧版相等。8 条轨迹同步采集，每条轨迹从空状态开始，2 个常规决策周期后真实结清。分段、目标、Adam 学习率 0.003、梯度范数上限 1 和同伴基线沿用 REBUILD06。每组结清后更新一次，不重用样本。
- 训练用外生种子 10000～10111、策略种子 20000～20111，共 14 批，最多 224 个常规周期。运行前确定评估版本为初始和最后完成更新的两个快照，不根据表现挑选。评估各用 24 条独立轨迹，最多 96 个常规周期。前 16 对为 REBUILD06 评价种子 30000～30015 和 40000～40015。后 8 对为本轮新增的 30016～30023 和 40016～40023。
- 总仿真墙钟预算约 20 分钟。训练限时 770 秒，第一项评估用剩余时间的一半，末项使用其余时间，单个共同步不抢占。真实尾段消耗墙钟时间。未结清时保留边界，不用局部均值代替完整结果。以下为复现调用，已执行的预算不能再次使用。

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

## 3. 核验与部署

```powershell
python -B -m training.deployment train train-r1 --config $cfg --verify
python -B -m tests.verify_rebuild06 train-r1 eval-init eval-last --feedback --critic
python -B -m tests.verify_rebuild07
```

`--critic` 依赖 REBUILD04 本地断点，缺少时省略。两份脚本只复核已存记录，无额外更新或仿真。第一份逐条核对实际条件概率、顺序、矩阵、估值、面积、回报、版本及到达量。第二份核对部署接口、误差界、概率饱和比例、算力缺口和新旧种子分组统计。仅从可信本地运行读取含 Python 对象的断点。每条训练轨迹的最后一步可能只有部分周期，只有常规期参与 CPU 缺口核算。

CPU 核算沿用 REBUILD05，在下一观测的最近 8 个槽中还原当期到达量，用 0.01 Gcycle 为整数单位建立阶段至宿主的最大流。仅检查已执行动作，不在部署时调用。所有均值先对该组计分请求求时延总和，再除以该组总计分请求数。同一对种子下按轨迹计算改善数和变化中位数。新旧版本可能消耗不同数量的随机数。

单次部署读取真实边界的 `raw` 和 `valid` 数组并保存为阶段优先的 uint8 矩阵。连续运行请在整个轨迹内复用同一个 [Deployer](../../agents/deployment/inference.py)，直接调用 `agent.act(env.observe())`。模型按权重中的偏置及归一化算力信息恢复抽样方式。

```powershell
python -B -m training.deployment deploy first-action --config $cfg --weights "$dir/train-r1/policy-014.pt" --seed 40000 --observation "$dir/first-observation.npz"
```

单次接口复核的输入可从 `eval-last/actions-0003.pt` 中提取种子 30000 的第一条记录。若共同结清用了多个尾段，则读取按时间排序的首个动作文件。各项输出位于本地 `runs/results/REBUILD07/`，不上传模型或原始记录。
