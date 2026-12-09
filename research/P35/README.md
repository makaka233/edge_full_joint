# P35：Agent-D从随机权重开始的在线物理短训与Reward跳变审计

**2026-12-09；研究结果：未通过算法晋级。** 本轮不是D/S/T三模块同时从零训练，也没有完成动态T门控的168GS联合训练。

## 主要结果

- D从P30 `checkpoint-0.pt`（随机初始化部署权重）出发；**S使用P30成熟336GS冻结权重**，仅用于隔离部署优化；T不学习，物理对照各次开局部署、其后KEEP。
- 两种子均完成8轮真实物理成对比较，每轮为独立训练需求（H1040—H1047）上的8个24秒窗口；两布局各8窗口，**每种子实际结算128个训练物理窗口**。这不是同一个连续128GS回合。
- 两个改进D学习方案均处理同样的16个物理窗口/轮次、相同的布局比较和Reward，各自每轮更新12次，总96次。方案A=`decoder`（真实净Reward偏好 + 解码位置一致性），方案B=`rank`（相同真实净Reward偏好，不含位置一致性），二者不是旧P30原生联合训练算法。
- H1060/H1061独立需求，在第0、4、8轮冻结评价（每次8窗口）。第8轮`decoder`在种子13两组均获益（约0.5ms），在种子17两组均恶化（约0.5—0.7ms）。全四组净Reward平均变化−0.000531；**未达到双种子稳定进步**。
- 不仅未出现显著收益，评分-解码的布局位置变化也只有约5—16个矩阵单元；远未证明充分学到全局优质部署。不能声称已解决从零训练问题。
- P34旧冻结H1013连续168窗Reward审计：在不训练、不重部署情况下，种子13/17的D0原始Reward最大相邻差分别0.247/0.260；D0与P33相邻Reward变化相关0.935/0.941。原始环境自然波动必须保留，不得人为平滑；独立轨迹也绝不能拼接为训练曲线。
- 原始RAM/SSD覆盖合法解码在416/422/224副本合法布局上准确可重建。没有新增CPU硬掩码、副本数配额、固定候选部署池、PPO、对Reward的修改或限制D的896个决策单元。

## 源码和依赖

以P34独立交接包中的`P30_仿真环境与联合短训工程.zip`为原始物理引擎。P35脚本放到解压后P30工作根目录的`phase35/`，创建`__init__.py`。依赖`phase32.position_credit`, `phase33.build_dataset`和P30 `phase28/local.sh`，可从P34完整包配套复制。

```bash
mkdir -p phase35
cp /path/to/p35_code/*.py phase35/
touch phase35/__init__.py
export PY="$(command -v python)"
export ENGINE="$PWD/runtime/engine"
bash run.sh prepare && bash run.sh check && bash run.sh smoke
bash phase28/local.sh -m phase35.contract --out ./P35_contract.json
bash phase28/local.sh -m phase35.online_d --seed 20261113 --rounds 8 --train-cases 1040 1041 1042 1043 1044 1045 1046 1047 --eval-cases 1060 1061 --eval-windows 8 --eval-at 4 8 --updates-per-round 12 --out /tmp/p35_13
bash phase28/local.sh -m phase35.online_d --seed 20261117 --rounds 8 --train-cases 1040 1041 1042 1043 1044 1045 1046 1047 --eval-cases 1060 1061 --eval-windows 8 --eval-at 4 8 --updates-per-round 12 --out /tmp/p35_17
python phase35.reward_jump_audit --root /path/to/P34/results --out /tmp/jump_audit
```

不要复用已有的`--out`目标目录，训练会拒绝覆盖。`p35_code/summarize.py`读取两种子的已有结果后建立报告表，所有原始窗口保存在本地，不做平滑、筛选、拼接。每个种子单独从0 GS权重开始，不复用另外一个种子的优化器。

**交接注意：** GitHub无需上传历史大模型，但保留P35源码、原始结果和独立报告。若仅从GitHub获取P35，进行带成熟S的原实验需另外获取用户的P30完整历史权重包；不要把源码版当成完整的训练快照。
