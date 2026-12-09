# P34：完整布局价值泛化与连续168 GS物理评价——独立交接包

**研究状态：完成阶段性物理诊断；P34新增样本Actor尚未通过跨种子晋级。** 本包不是正式D/S/T联合训练通过版本。原始Reward、24秒窗口与8秒尾结算、KKT、网络、RAM/SSD、用户需求和原有合法解码器均未修改。

## 研究内容

- 原始P30完整历史工程与真实D/S/T检查点：`P30_仿真环境与联合短训工程.zip`（逐字节原样保存）。
- 依赖的P32/P33代码快照：`p32_code/`、`p33_code/`。
- P34新增代码：`p34_code/`，包括 `collect_pairs.py`、`structural_critic.py`、`old_critic_same_budget.py`、`audit_old_critic.py`、`fit_augmented.py`、`compare_actors.py`、`continuous_eval.py`、`recover_continuous.py`、`test_contract.py`、`build_report.py`。
- 本轮所有已结算真实物理逐窗记录及失败/超时日志：`results/`、`logs/`，原始Reward图：`figures/`。
- 含历史P33和本轮P34的本地D模型权重，仅供复现；**GitHub不上传权重**：`models_local_only/`。

主要结论见 `P34_RESEARCH.md`，请先阅读。不要把160次**离线**优化器更新解释成160 GS在线训练，也不能把冻结策略168 GS物理评价解释成在线学习收敛。

## 独立环境复现

```bash
mkdir -p ~/P34_reproduce
unzip P34_完整矩阵价值泛化与168GS评价_独立交接包.zip -d ~/P34_reproduce
cd ~/P34_reproduce
mkdir -p p30_work
unzip P30_仿真环境与联合短训工程.zip -d p30_work
cd p30_work
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-p26.txt
python -m pip install 'scikit-learn>=1.6,<1.9'
mkdir -p phase32 phase33 phase34
touch phase32/__init__.py phase33/__init__.py phase34/__init__.py
cp ../p32_code/position_credit.py phase32/
cp ../p33_code/*.py phase33/
cp ../p34_code/*.py phase34/
export ENGINE="$PWD/runtime/engine" PY="$(command -v python)"
bash run.sh prepare
bash run.sh check
bash run.sh smoke
bash phase28/local.sh -m phase34.test_contract --root ..
```

运行新结构价值模型的真实数据诊断：

```bash
bash phase28/local.sh -m phase34.structural_critic \
 --train ../results/historic_p33/physical_train_pairs_P32.jsonl \
         ../results/historic_p33/physical_train_pairs_new_seed13.jsonl \
         ../results/historic_p33/physical_train_pairs_new_seed17.jsonl \
         ../results/collect_train_s13/pairs.jsonl \
         ../results/collect_train_s17/pairs.jsonl \
 --validation ../results/collect_holdout_s13/pairs.jsonl \
              ../results/collect_holdout_s17/pairs.jsonl \
 --out ../reproduced_structural_value
```

若要直接复核已训练P33与P34策略的同条件物理评价：

```bash
bash phase28/local.sh -m phase34.compare_actors \
 --seed 20261113 --cases 1014 1015 --windows 8 \
 --p33-weights ../models_local_only/D_seed20261113_after160.pt \
 --p34-weights ../models_local_only/P34_D_seed20261113_after160.pt \
 --out ../reproduced_compare_s13
```

**重复连续168 GS评价**（CPU开销显著，冻结S/T、只在第一周期部署，后167周期KEEP）：

```bash
bash phase28/local.sh -m phase34.continuous_eval \
 --seed 20261113 --case 1013 --arm P34 \
 --p34-weights ../models_local_only/P34_D_seed20261113_after160.pt \
 --out ../reproduced_continuous_s13
```

另一种子单独重复执行，不得复用其模型。所有批次均保留请求指纹、真实原始逐窗Reward、丢弃/截尾、终态积压等。`results/`下现有真实原始数据不需要重新训练即可复查。

## GitHub备份

仓库 `makaka233/edge_full_joint`，独立分支 `research/p34-deployment-value-generalization`，路径 `research/P34/`。同一提交下保留新增Python源码、实验报告、真实逐窗证据及无模型归档。权重与历史检查点仅在本地完整交接ZIP中。

**重要限制**：没有完成D-only 168 GS持续在线更新、动态重部署的长期净收益上界、T信用修复、D/S/T从零联合收敛或五种子5040 GS。不能宣称P34已经解决最终目标。
