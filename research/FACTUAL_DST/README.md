# 连续事实经验联合训练验证

本目录保存独立双种子实验。外生需求、模型种子、评价节点与第五阶段条件记录在 `protocol.json`。基础版本为 `2d86f127effbe9536f611ed1dc4d9065115ccd0e`。

## 训练与计量

前 64 个主训练窗沿用原生冷启动、反事实代价排序和直接矩阵部署。候选将已学排序作为 S 的初始动作排序。在 168 窗的真实仿真中，每次派发记录合法节点、实际动作和下一个全局派发。结算后按原始计价将持有费、切换费、每个请求的时延与截止罚各自记入一次。每八次 S 梯度中六次使用事实 Double DQN，另外两次保留原生监督。真实调度行为在连续 T 环境中按当前贪心策略执行。短 D/S 训练保留原生探索。两种数据源分别记账。

T 对实际选定的 KEEP 或 REDEPLOY 执行最多八窗的多步 Double DQN 更新。强制安装及首轮 32 窗影子阶段排除在 T 的自主决策信用之外。D 每八窗有一次随机矩阵提案机会，已采纳且改变实际布局的提案可获得其持有期间的事实收益。其余窗口采用均值提案。原生短 D/S 主优化、七方向的辅助物理部署更新以及安全停止条件保留。候选用实际部署持有收益取代原有 T 开口的双分支信用。两臂主训练窗数相同，各自额外的物理采样和优化次数单列。

固定需求评价报告每窗等权的原始 Reward、按请求加权的惩罚端到端时延、P99 和实际费用。两条新长需求由独立于策略的外部参数固定，每条连续运行 168 窗并结算 8 秒尾段。短历史需求沿用原来 16 窗的结算边界。物理规则使用项目已有的 12 情景布局，名义费用档位 10.5，以实际结算费用为准。冻结同窗交换的设置见 `secondary.json`。

## 在项目根目录复现实验

使用仓库的 Python 依赖并额外安装 pandas 以生成图表。以下 Bash 命令将双种子先导输出写入新的目录。每个种子的训练命令可独立运行。训练之外的固定评价允许并行工作进程。

```bash
python -m pip install -r requirements.txt pandas
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=./runs/results/factual_dst_pilot
python -m scripts.prepare_joint_inputs
python -m research.FACTUAL_DST.check_dt
for SEED in 20261113 20261117; do
  python -m research.DST_ZERO_FRONTIER.train --arm direct-matrix --scheduler cold-outcome-ranker --seed "$SEED" --root "$ROOT/native" --windows 704 --snapshots 0 32 64 96 176 368 704
  python -m research.FACTUAL_DST.train --seed "$SEED" --root "$ROOT/candidate" --prefix-root "$ROOT/prefix" --windows 704
done
python -m research.FACTUAL_DST.evaluate --root "$ROOT" --output "$ROOT/frozen" --workers 3
python -m research.FACTUAL_DST.evaluate --root "$ROOT" --output "$ROOT/frozen" --verify-only
python -m research.FACTUAL_DST.headroom --frozen "$ROOT/frozen" --output "$ROOT/bounds"
python -m research.FACTUAL_DST.crossover --root "$ROOT" --output "$ROOT/crossover" --workers 2
python -m research.FACTUAL_DST.check_s --checkpoint "$ROOT/prefix/20261113/snapshots/64.pt" --periods 168 --output "$ROOT/s_checks"
python -m research.FACTUAL_DST.summarize --root "$ROOT" --output "$ROOT/report"
python -m research.FACTUAL_DST.fixed_wave --frozen "$ROOT/frozen" --output "$ROOT/report/fixed_wave.png"
python -m research.FACTUAL_DST.check_dt --root "$ROOT" --output "$ROOT/dt_checks"
```

`windows.jsonl` 的键 `training_gs` 标记真实执行顺序。跨窗截止的 T 行在下一物理窗结算后才写入，因此文件行序可能不同于执行顺序。汇总程序使用主时钟排序，逐窗核验缺失与重复。候选的全周期评估快照保存 D/S/T 的推断权重，恢复评估时不需要训练缓存。重新训练使用新的输出目录。

176 GS 在第二个种子的需求 924 上出现严重回退后，追加了冻结交换和残差消融。残差消融保留实际训练得到的部署、时机和调度代价网络，只将 S 中新增的动作优势输出权重置零，然后从同一初始状态物理重演。该组属于看到失效后的机制定位。复验命令如下。

```bash
python -m research.FACTUAL_DST.crossover --root "$ROOT" --output "$ROOT/failure176" --gs 176 --seeds 20261117 --cases 924
python -m research.FACTUAL_DST.crossover --root "$ROOT" --output "$ROOT/residual" --base-only --gs 176 --seeds 20261117 --cases 924
python -m research.FACTUAL_DST.crossover --root "$ROOT" --output "$ROOT/residual" --base-only --gs 704
python -m research.FACTUAL_DST.audit --root "$ROOT" --output "$ROOT/report"
```

两个新 168 窗需求上的 0 与 32 GS 调度器交换，保留各自的 D/T。调度器状态包含当时的采样温度，归因包含降温与打分参数的共同作用。

```bash
python -m research.FACTUAL_DST.early_factors --root "$ROOT" --output "$ROOT/early" --workers 1
```
