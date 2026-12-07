# 冻结 S 的部署与时机策略改进

本实验从五个共同的 1,712 GS 模型开始。沿用原始 Reward、持有与切换费用、部署合法性、需求、链路与 CPU 分配，以及带真实八秒尾部的物理结算。部署 D 在每个决策点仍只解码一次，时机 T 决定是否采用该矩阵，调度 S 使用相同种子的暂停权重。

## 比较和结果判读

| 评价组 | 部署 D | 重部署时机 T |
| --- | --- | --- |
| 原版 | 1,712 GS 原策略 | 1,712 GS 原策略 |
| 只改 D | 原始系统收益指导的部署输出更新 | 原策略 |
| 只改 T | 原策略 | 配对收益校准 |
| 同时改 D/T | 与只改 D 完全相同的 D | 与只改 T 完全相同的 T |

在查看本轮自主评价结果前，固定 A（需求种子 20261113，编号 0）和 EXP115 test.2（需求种子 20261117，编号 2）作为主对照。两者都是历史研究中反复使用的公开评价需求。对每个种子、每个策略完整运行 168 期。报告每个种子的请求加权平均端到端时延和 P99，再对五个种子等权平均；原始 Reward 先在各轨迹按期等权平均。保留全部尝试和严重窗（Reward ≤−20）、截止截尾、丢弃及终态积压。

另登记本轮未用于拟合或主比较的原有需求 B（需求种子 20261207，编号 3）作独立复核。若某个改动组在 A 和 test.2 上平均原始 Reward 都提高、平均 E2E 都降低且没有新增上述故障，选择符合条件的组中两条需求等权平均原始 Reward 最高者。在 B 上将该组与原版以相同五种子比较一次，保留所有结果。费用按现有公式进入 Reward，并单独报告。这一步判断所见收益能否迁移到另一条需求。

## 学习过程

D 在新的训练需求内，从同一物理状态、同一调度器和同一批到达请求，分别测量保持原布局或者切换到扰动后的部署。对原部署输出的四组方向作对称扰动，覆盖全局与逐阶段的冗余和节点偏好。每个分支安装一张矩阵，持有两窗，以原始系统收益的配对差更新原有输出层。每个种子使用 16 个训练状态，每两个状态更新一次，最终使用第八次更新后的 D。推理沿用原合法部署解码器。这次更新能改变数量和位置，能表示哪些矩阵仍受原解码器限制。

T 使用各自种子的原训练周期 2–4 的全部配对。以原始 Reward 差拟合两个动作的收益差，在决策时可观测的部署压力、路径和副本差异上使用正则化线性回归，并单独计入现有费用。保留每个种子原训练周期 5 作时间顺序验证。首期仍由 D 首次部署，之后由 T 自主选择 KEEP 或 REDEPLOY。

## 复现

从仓库根目录运行下列命令。以 Linux 为例，`ckpt` 指同种子的完整暂停检查点，`logs` 指该种子含 `pairs.2.jsonl` 等原训练配对的目录。外生请求指纹可由原评价输出独立核对。所有模型和运行账写在本地。


```sh
seed=20261113
out="runs/results/policy_ablation/$seed"
python -m scripts.train_from_zero --seed "$seed" --root runs/results/reproduction --windows 1712
base="runs/results/reproduction/$seed/gs1712/workers/paired"
ckpt="$base/$seed/last.pt"
python -m research.DST_5040.deployment_improvement --checkpoint "$ckpt" --output "$out/D"
python -m research.DST_5040.timing_calibration --inputs "$base" --output "$out/T" --seeds "$seed" --skip-holdout
for case in A test2; do
  for arm in baseline D T DT; do
    args=(--checkpoint "$ckpt" --expected-seed "$seed" --case "$case" --output "runs/results/policy_evaluations/$seed/$case/$arm")
    case "$arm" in D|DT) args+=(--deployment "$out/D/deployment.pt");; esac
    case "$arm" in T|DT) args+=(--timing "$out/T/$seed/calibration.json");; esac
    python -m research.DST_5040.evaluate_policy_ablation "${args[@]}"
  done
done
```

上例使用 Bash。将 `seed` 取遍 20261113 至 20261117 后运行汇总。若同时持有原暂停前第 5 周期的配对，将 T 输入指向存有周期 2–5 的目录并省略 `--skip-holdout`，即可额外核查留出周期的预测。第 5 周期的数据不参与拟合。

```sh
python -m research.DST_5040.summarize_policy_ablation --root runs/results/policy_evaluations --output runs/results/policy_summary
```
