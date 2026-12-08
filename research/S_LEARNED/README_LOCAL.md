# Windows 本地复现

在项目根目录使用原项目的 Python 环境。推荐 Python 3.12。以下命令从随机参数训练 S，并使用已有 D/T 检查点进行冻结对比。每个阶段的合法节点均由实际部署决定。

```powershell
python -m scripts.prepare_joint_inputs
python -m pytest -q
$snapshots = "E:\HQS\你的原训练目录\snapshots"
python -m research.S_LEARNED.verify --continuation self --snapshots "$snapshots" --gs 4400 --jobs 2 --output runs/results/S_self_4400
```

`$snapshots` 下面应有 `20261113\4400.pt`、`20261117\4400.pt`。若原训练使用位置学习头，保留权重旁的 `4400.head.pt` 和 `4400.json`，程序会核对并加载配套的 D。输出目录应为新的目录。`--jobs` 控制并行进程数，两个正式对比种子是默认值。

**选择反事实采样的后续策略。** 要测出一次换节点的效果，各候选节点之后的其余动作都需要使用同一个后续策略。`--continuation self` 首先从随机参数执行种子 20261113 的 32 GS 原生 D/S 预热，固定其学到的 S。采样时由这个 S 选择基准动作并完成候选动作之后的调度。用这些分支实测的时延差，为最终的 S 提供监督。最终 S 会按各自的种子重新初始化。预热权重只供采样使用。`registration.json` 记录预热种子、GS 和权重 SHA-256，程序会核对训练与验证采样实际使用的权重。预热遵循已有项目的训练顺序，这 32 GS 中 T 尚未更新。

若要复现 P3 后续策略的已有对照，使用下面的命令。`p3` 为默认值。它跳过 32 GS 预热，在训练和验证采样时均由 P3 继续分派。两种模式都使用同样的评价方案和需求种子，各自独立生成数据和拟合权重。

```powershell
python -m research.S_LEARNED.verify --continuation p3 --snapshots "$snapshots" --gs 4400 --jobs 2 --output runs/results/S_p3_4400
```

**采样、训练和评价的规模**

1. 在两类既有合法布局上生成 12 组训练需求、2 组独立验证需求。在同一真实调度状态尝试多个节点，其余条件逐一配对，取全部请求端到端用时总和的变化作为训练标签。每组覆盖两个 24 秒窗口的到达事件，以 2 秒到达片段和相同的尾窗构造反事实。在自学习模式下，尾窗结束时仍未完成的请求按项目既有失败惩罚计入。
2. 两个初始化种子各训练一个共享节点评分网络。模型在 1,600 次预定更新中按独立验证状态的实测选择损失选取检查点。第一个种子另做打乱同一状态内动作与时延对应关系的对照，使用与真实标签相同的初始化、样本、训练预算和最终更新位置。
3. 原 S、正式确定性 P3、前一轮的三个系数物理评分和学习后的 S 使用各自种子的 `test.0`。固定布局与 T 决策回放和自主 D/T 冻结评价均运行 168 个连续周期。每条轨迹含真实尾窗。两个种子各自的随机起点及第一个种子的打乱标签对照默认测 16 个周期，同时重跑相同长度、相同需求与布局的 P3 和学习后 S。随机网络可能造成严重积压，更长的起点测试可通过 `--initial-periods 168` 指定。
4. `report/summary.csv` 汇总每个种子和调度方案的请求加权平均 E2E、P99、平均原始 Reward、截尾、积压及费用。`report/paired_comparison.csv` 给出配对差值。`report/raw_windows.csv` 保留每个周期。各方案目录下的 `requests.jsonl.gz` 提供逐请求记录，`dispatch.json` 提供选择数和合法节点数分布。对随机初始化的比较应使用一致的时间范围。

每个模式都要分别计算 14 组标签，最多 14,112 个候选动作的实测结果，再完成三个各 1,600 步的拟合（默认两个种子加一个乱序对照）。给出检查点时还会运行两种 D/T 条件下的 168 周期冻结评价和短对照。在此入口中，4,400 GS 表示加载已有检查点的训练进度。只拟合、验证 S 时，可以省略 `--snapshots`。每个种子的网络权重保存在 `<输出目录>/<种子>/training/ranker.pt`，训练和验证曲线保存在同目录的 `fit.json`。

```powershell
python -m research.S_LEARNED.verify --continuation self --jobs 2 --output runs/results/S_self_fit
```

可先用同一个入口做一次完整流程烟测。`--smoke` 将自学习预热缩短为 8 GS，训练和验证各使用一组需求，拟合 100 步，评价一个周期。这个规模用于检查安装、采样、训练、检查点加载和评价能否衔接。

```powershell
python -m research.S_LEARNED.verify --continuation self --snapshots "$snapshots" --gs 4400 --seeds 20261113 --smoke --output runs/results/S_self_smoke
```

**单独观察原生在线训练**

以下命令单独运行上述 32 GS 的 D/S 预热。每个训练窗口中，当前 S 用自己的后续动作采样，利用实测系统时延更新权重。输出的 `result.json` 给出各窗口的采样计数和参数更新情况。`resume.pt` 和 `ranker.pt` 分别保存可恢复的原生状态和调度网络。

```powershell
python -m research.S_LEARNED.short_joint --seed 20261113 --windows 32 --output runs/results/S_online_32
```

如需在服务器上另开五种子正式长训，原生联合训练入口也支持 `outcome-ranker`。以下命令启动五个独立进程，每个种子从零训练至 4,400 GS。训练沿用项目原有的 D/S/T 阶段安排，轮到 S 时用当时的 S 采样并更新。因此，正式长训检验的是持续在线更新的 S 与 D、T 的共同演化。前面的 `verify` 检验一次固定后续策略采样、重新拟合的 S 在成熟 D/T 上的表现。长训会额外执行每个 S 训练窗口的反事实仿真，应使用独立目录并预留完整长训时间与磁盘空间。

```powershell
python -m research.DST_ZERO_FRONTIER.fleet --arm location --scheduler outcome-ranker --windows 4400 --seeds 20261113 20261114 20261115 20261116 20261117 --jobs 5 --root runs/results/S_online_5seed_4400
```
