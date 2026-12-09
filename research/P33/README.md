# P33：完整部署矩阵物理收益学习及解码一致性——研究交付

**研究日期：2026-12-09。状态：完成双种子隔离式真实物理短训诊断，未达到最终三模块联合收敛验收。**

上游：P30固定提交 `2cd3d839dbb5a7d94055baac9603cc9f937fc282`，P31与P32的重要源码/负面证据全部保留。

## 研究范围

Agent-D一次输出合法28×32二值部署矩阵。学习必须同时处理每阶段副本**数量和所在节点**，以及CPU、链路竞争与RAM/SSD占用。不以增加副本数作为优化目标，也不将224副本强静态基线硬编码为策略。保留原Reward（时延、持有费、切换费）、原始服务/需求、24 s物理窗、8 s结算尾、KKT、合法性约束和固定最短路。Agent-S使用P30成熟336 GS冻结权重，仅用于隔离D；Agent-T未更新。本阶段的输出不是成熟D/S/T联合训练成果。

## 获取方式

GitHub `research/p33-complete-matrix-value-and-credit` 的 `research/P33/` 文件夹包含本次新增完整源码、原始数据和分析文档，不含历史模型权重。仅用GitHub源码包无法复现冻结S336实验，必须取得原始有权重的 `P30_仿真环境与联合短训工程.zip`。本轮本地完整交接ZIP将原始P30归档**按字节不变**纳入，便于独立迁移。

## 最短复现步骤（本地完整包）

```bash
unzip P33_完整部署矩阵价值学习_独立交接包.zip -d p33_bundle
cd p33_bundle
unzip P30_仿真环境与联合短训工程.zip -d p30_work
cd p30_work
bash run.sh prepare && bash run.sh check && bash run.sh smoke
mkdir -p phase32 phase33
cp ../p33_code/P32_position_credit.py phase32/position_credit.py
cp ../p33_code/*.py phase33/
touch phase32/__init__.py phase33/__init__.py
export ENGINE="$PWD/runtime/engine" PY="$(command -v python)"
bash phase28/local.sh -m phase33.test_contract \
  --pairs ../p33_results/physical_train_pairs_P32.jsonl \
          ../p33_results/physical_train_pairs_P32_location.jsonl \
          ../p33_results/physical_train_pairs_new_seed13.jsonl \
          ../p33_results/physical_train_pairs_new_seed17.jsonl \
  --out ../repro_contract

# 仅训练，不把模型输出与原有静态求解器混淆。
bash phase28/local.sh -m phase33.fit_preferences \
  --seed 20261113 --steps 160 \
  --train ../p33_results/physical_train_pairs_P32.jsonl \
          ../p33_results/physical_train_pairs_new_seed13.jsonl \
          ../p33_results/physical_train_pairs_new_seed17.jsonl \
          ../p33_results/physical_train_pairs_P32_location.jsonl \
  --holdout 998 --holdout-windows 4 --out ../repro_seed13

# 独立冻结物理对照（默认输出D0、学习型D、位置专用诊断、强静态参考）。
bash phase28/local.sh -m phase33.evaluate \
  --seed 20261113 --weights ../repro_seed13/D_last_local_only.pt \
  --cases 1006 --windows 8 --out ../repro_eval_seed13
```

再次训练种子 `20261117` 必须独立运行到单独目录。训练案例H978–983、H986–987（后两者来自**已知P32诊断样本，不是新留出数据**）；最终冻结物理评测H998/999、1004–1008、1010均不用于P33策略拟合。新数据采集器曾申请每种子18对，仅4对有效结算，完整保留原始前缀与超时日志，未填补未执行的Reward。更长的164/336/672 GS联合训练均未开展。

## 代码结构

- `full_value.py`：完整28×32矩阵的阶段/节点CPU共享、RAM/SSD占用和链路路径组合价值模型；这是待进一步校准的价值模型。
- `train_critic.py`：使用**真实同请求双布局Reward差值**训练价值网络并输出独立收益排序，不参与本轮已发布D的直接动作选择。
- `fit_preferences.py`：可复验的本轮正面算法原型；全D观测网络+cell_bias共同训练，真实Reward成对偏好+解码一致性损失，一次推理得到一张完整合法矩阵。
- `evaluate.py`：冻结完整D/S后的真实物理评估；`position_only`仅用于数量不变的因果诊断，不参与正式推理。
- `build_dataset.py`、`import_history.py`、`import_position.py`：物理训练数据采集、历史已结算样本导入，来源透明。
- `make_critic_holdout.py`、`test_contract.py`：价值网络独立比较、动作/物理/数据合同测试。
- `p33_results/`：本轮全部12组完整的同请求物理对比，原始Reward不平滑、不筛失败；预先尝试但未完成的数据采集也包含在日志内。

## 验收结论

冻结成熟S后，原始D0对照：8窗的2种子×3独立需求E2E改善平均2.395 ms，位置数量不变的纯诊断位置调整平均改善2.441 ms，六组六组净Reward正收益；24窗H1010双种子完整D平均改善4.104 ms，诊断位置调整平均改善3.204 ms。没有截尾或丢弃。**但224副本强静态部署仍优于P33；不能宣称最优部署、成熟长训、联合收敛或同预算优于P32。**

训练额外真实物理对照来自历史P32诊断样本及P33短训练样本；与P32不同训练预算的对照，仅作为描述性证据。完整性能数据见 `P33_RESEARCH.md` 和 `p33_results/frozen_evaluation.csv`。

禁止把多条独立物理轨迹拼接成训练Reward收敛曲线。`p33_results/figures/raw_reward_H1010_seed*.png` 为每个真实24窗连续轨迹的逐点原始Reward，未平滑。所有图、数据、失败或超时前缀必须保留。
