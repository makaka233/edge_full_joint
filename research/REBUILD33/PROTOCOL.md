# REBUILD33 · 只读复核与复算口径

本轮为理论分析和旧记录复核。没有新仿真、训练、采样或模型更新，没有新运行 SHA。全部输入来自原有本地目录。以下为复算方法，未改动项目脚本。

## 输入

- REBUILD30 [运行 84480596bb3888bead76e9af3f0a95d98297f605](https://github.com/makaka233/edge_full_joint/commit/84480596bb3888bead76e9af3f0a95d98297f605) 的 [paired-r1](../../runs/results/REBUILD30/paired-r1/) 下 8 个种子各 R0 至 R5 共 48 个二进制布局。
- REBUILD32 [运行 ffa62f8f2bc5caaa0d04d144211e244f5f662633](https://github.com/makaka233/edge_full_joint/commit/ffa62f8f2bc5caaa0d04d144211e244f5f662633) 的 [run.json](../../runs/results/REBUILD32/run.json)、[训练](../../runs/results/REBUILD32/train-r1/)、[初始](../../runs/results/REBUILD32/eval-000/)与[终点](../../runs/results/REBUILD32/eval-029/)的已有权重、动作记录和统计。只从原 DLL 读取目录、预设路径，不创建环境实例。
- [复核基线 ab19da88843c211c2c12f1ef26387bdd6040611e](https://github.com/makaka233/edge_full_joint/commit/ab19da88843c211c2c12f1ef26387bdd6040611e)。[原离线分析](../../tests/analyze_rebuild32.py)提供恢复网络和核算原始损失的口径，未包含本轮新增数学界。不执行原程序的输出写入步骤。

## 复算顺序

1. 历史矩阵按无符号字节读取为 22 行 32 列。按[原映射](../../tests/verify_rebuild30.py)恢复列对应的容量类别。16 个 RAM 为 16 的节点按所需 SSD 与配置 SSD 升序对应。12 个 SSD 为 128 的节点按所需 RAM 与配置 RAM 升序对应。另 4 个节点均为 32 与 384。只计剩余 RAM 至少 2 且 SSD 至少 4 的节点数。在原布局上按两项资源同时核对。R0、R2、R4、R5 各 8 张为 31，R1、R3 各 8 张为 30。按资源需求同时等于 2 和 4 识别六行，逐行求和均为 6。
2. 在项目根目录使用原 Python、CPU 和 PyTorch 单线程推理，关闭梯度。每组按文件名字典序遍历 `actions-*.pt`。训练第一个块配 `policy-000.pt`，依次至 `policy-028.pt`，动作发生在其更新之前。两个冻结目录分别用各自的 `policy-000.pt`。用原 `encode` 和 `resources` 读取同一条记录的 observation、frame、remaining，Actor 无需参考值。以 `path_log_prob` 和已存 Decision 逐项比对 log_prob。没有重新抽样。按原策略先将 logits 转双精度再取 Sigmoid。
3. 每个时刻用当前 CPU 除以其全网最大值。逐行对概率与权重的乘积升序求前 30 项之和，减去降序前 6 项权重和。在 4032、1344、1344 个时刻分别取六行的全局最小值。对每行用从 0 到 32 的权重降序前缀和，求使式 (3) 严格成立的最小份数，逐期加总六行再求最小。另按实际动作计算余量节点数与各阶段份数，检查实际矩阵未违反式 (3)。终点最低基础概率 0.44529238。式 (4) 中单行二项分布左尾为 0.004663103825，乘积再乘以 496 得约 5.09955 × 10⁻¹²。属于解析上界，未抽取新动作。
4. 选址差异按每个时刻单独计算，只保留每个阶段自身资源可容纳的格子。第一模型使用阶段虚拟变量，第二模型同时使用阶段与节点虚拟变量，最小二乘取伪逆。报告 1 减去第二模型残差平方和与第一模型残差平方和之比，分子分母分别跨全部时刻合计。终点两者每矩阵平均分别为 0.00871583 和 0.07128594。基础概率不能解释为实际边际选中率。
5. 在同一服务链中，相邻两行逐节点相乘再求和，大于零则记一对。共 14 对，按矩阵等权。时间指标和训练目标使用[原报告](../REBUILD32/AI_RESEARCH_REVIEW.md)的请求合并方式。在训练更新的原始 estimates 与 targets 上相减并乘本路径权重，得到优势。目标扣除按路径重复的 bootstrap 得片内成本，分别求均方根。

本轮未对新策略做效果检验，未以历史布局做优化目标。旧文件留在原证据路径。复算时只应使用本地可信的 PyTorch 记录。
