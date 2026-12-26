# REBUILD173 · 首版预注册与复现约定

## 追加预算，第三至第二十任务

用户于2026-12-26授权在同一训练流继续到累计20个完整任务。恢复版本 `2784def092a90a7b270252f568a91285e43ce221`。保持首版网络、目标、观测、合法动作生成、优化器、每任务更新一次、校正系数零、四线程、每期仿真和开放结清不变。累计上限20，原始训练的两个任务包含在内。每个任务用17301加任务编号减一派生物理、动作、监督三条子流。原始快照及事件前缀保留，本次续训新增独立元数据并追加事件。

先从任务1快照在独立模型上按原始记录逐期重新抽样，校验任务2的动作矩阵、顺序、掩码、logits，再用该任务真实反馈与原监督流重算更新。必须与任务2原始快照的模型和优化器逐张量相同。通过后在原始快照上继续。两条命令用于相同的两任务结束位置，已有后续数据时会拒绝运行。

```powershell
python -B -u -m training.deployment train --run fresh01 --seed 17301 --threads 4 --resume-after 2 --tasks 20 --verify-only
python -B -u -m training.deployment train --run fresh01 --seed 17301 --threads 4 --resume-after 2 --tasks 20
```

在累计5、10、20时检查已结清的真实训练任务。比较行为模型在更新前的长期成本误差、相对零预测的误差与四类物理条件差收益。分开报告固定前缀上更新前后的概率、按阶段及节点的变化、共同方向与差异化分量。用任务2的固定8期追踪跨版本变化，标为训练内诊断。按任务报告候选通过和实际步数，拒绝时不额外加任务。后续任务已经启动时只读取分界点之前的完整记录。按请求汇总真实时延并保留重载任务，不将不同场景间的时延变化解释为策略因果收益。此次没有独立配对仿真或留出评估预算，不用诊断结果调整训练。

## 初次训练

从当前物理仿真和用户确认的全连接条件策略开始。使用现有主入口、同一检出目录，禁止旧策略、专家矩阵、历史训练配置、事后修复或用夹具训练。首轮目标是启动真实从零学习并验证闭环。一次任务固定168个7200秒周期，固定调度、外部调用时机。旧工作保留既定目的地，后续阶段重新分派。累计全部计分请求从到达到最后阶段完成的时间，末周期后以最后部署继续开放流量直到计分请求结清。缺失尾账的任务不得用于Actor更新或宣称完整时延。

首个训练种子17301，每个版本采集1个完整独立任务。首个运行预算2个完整任务，验证真实反馈和第二次收集。候选步只使用当版数据，平均每矩阵KL预算0.003、最大自由位logit变化0.1、最多3次回退检查。校正初始关闭。真实任务与机制检查分别保存。异常停止保留轨迹和已观察的成本，不以虚构终值补齐。训练、机制检查和将来的独立评估分别用独立随机流，机制检查用17391，留出场景另用以27301起始的种子。不得根据留出结果调整本次训练。

完整研究的比较项为移除前缀交互、身份差异读出、高维物理决策通路及直接标量条件差。使用相同交互预算、固定调度和配对场景。报告请求加权时延、长尾、在途和积压、数量及同数量下位置、同资源下身份、联合交互、跨周期和未见场景收益。独立任务为统计单位。单次启动和梯度非零不足以验收。后续多种子比较需另定预算。

## 复现

执行代码版本 `9e70770f75f3e8e1177765d7b59f9521ecb456e7`。工作路径为现有项目根目录。本轮在 Windows 上使用 CPU 版 torch 2.11.0、NumPy 2.4.6 和 Zig 0.14.1。若已配置可用的 C++17 编译器，可跳过工具链安装。默认本地工具链隔离于本轮结果目录。

```powershell
python -B -m pip install --target runs/results/REBUILD173/toolchain --no-deps --no-compile --only-binary=:all: ziglang==0.14.1
$env:AGENTD173_NATIVE_TESTS='1'
python -B -m unittest discover -s tests -p 'test*.py' -v
python -B -m training.deployment check --run independent01 --threads 4
python -B -m training.deployment train --run repeat01 --seed 17301 --tasks 2 --threads 4
```

原生专项检查可在同一目录使用下列命令。旧保护时钟的回归仅为物理测试。

```powershell
$out='runs/results/REBUILD173'
$env:ZIG_GLOBAL_CACHE_DIR=(Resolve-Path "$out/zig-cache").Path
$env:ZIG_LOCAL_CACHE_DIR=(Resolve-Path "$out/zig-local").Path
& "$out/toolchain/ziglang/zig.exe" c++ -std=c++17 -O2 tests/rebuild173_feedback.cpp -o "$out/native-feedback-smoke.exe"
& "$out/native-feedback-smoke.exe"
```

首轮正式运行 ID 是 `fresh01`。同一 ID、模式和种子的目录已存在时程序拒绝覆盖。原始文件在本机 `runs/results/REBUILD173/train_fresh01_seed17301/`。后续复查可在含 `audit.py` 的交接提交上执行以下命令。只读取运行目录，不向训练过程写回。

```powershell
python -B -m research.REBUILD173.audit runs/results/REBUILD173/train_fresh01_seed17301 --task 1 --count 32
```

每个任务的环境、动作、物理监督抽样从独立派生流获得。任务种子为17301、17302，环境种子记录在 `task_start`。训练分母固定为1e8以统一梯度尺度，评价用实际总完成时延除以实际计分到达量，跨任务须汇总分子、分母。选择0或1的概率与执行顺序一并记录。只有自由位有得分梯度，按固定的168×704缩放总和。价值网络独立拟合剩余成本和条件差，不能替代尾账。每次反向传播抽取最多32个自由位置并乘以自由位数与抽样数之比，保留全部前序物理影响的梯度。后缀校正系数只允许从独立数据校准，本轮为0。

### 校准记录

首个两周期机制检查中初始步过大，三个候选均被拒绝。保持 KL 和 logit 限制不变，RMSprop 学习率改为2e-6，物理 Adam 改为1e-5，Critic Adam 为1e-3。尝试步长为1、1/2、1/4，第三次只尝试Actor，不改变物理网络。全部候选拒绝则还原Actor、物理网络及其优化器，独立Critic保留更新。每个结清任务最多接受一次策略更新。在开始正式采样之前固定上述设置。
