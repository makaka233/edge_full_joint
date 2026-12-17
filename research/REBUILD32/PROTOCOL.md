# REBUILD32 · Agent-D 工程与首次学习验收协议

## 冻结范围

基线 [REBUILD31](../REBUILD31/AI_RESEARCH_REVIEW.md)。沿用 [REBUILD30 联合环境](../REBUILD30/PROTOCOL.md)、固定 S、原分配器与全部物理规则。只增加原有向路由的只读接口。每两小时按当期 CPU、RAM、SSD、阶段工作量和载荷生成一张合法矩阵。按原随机顺序、前缀可完成性和反馈概率采样，不重抽或修复。训练、评价和单次部署共用同一条生成路径。保持最后布局至自然结清，最多推进一个尾段，尾段成本并入第 168 期。没有 T、额外奖励或模板输入。

结构见 [B、C](../../toodo.md#r31-design)。两层 64 维有向 GATv2（4 头）兼顾求和，两层 32 维链消息，32 维位置联合更新一次。固定维数除数缩放节点和副本求和，维持兼容位置数量差异。上下游注意力读取真实有向路径的无竞争时间、路径负载与当期载荷。均值中心化只在当期可容纳位置计算。单标量 Critic 独立拼接剩余比例与秒制参考，Actor 不读二者。

[目标推导](../REBUILD31/PROTOCOL.md)与[方程 16–23](../REBUILD31/CRITIC_AND_UPDATES.md)。首组 8 条独立轨迹以同策略跑满 168 期后交叉估计。首次参考与权重各由本路以外的 7 条完整数据给出，结清后、更新前回算价值。第二、三组以各自上一组总时延除以总接纳数作固定参考，每 12 期在 8 路同步更新一次。非终止自举使用更新前的边界价值，折扣 1。分块大小 4，损失除以全批常规动作数，整批只裁剪和更新一次。Adam 学习率 0.003，Critic 权重 0.5，总范数上限 1。全程固定配置，不调参、追加、筛选或回退模型。

## 运行顺序与判定

1. [单元检查](../../tests/test_rebuild32.py)及旧回归不推进仿真。工程验收另用模型种子 20261217，2 路、每条 4 期，2 组。需求种子 32090000–32090003，策略种子 32190000–32190003。短窗仅用于流程核对，尺度随该窗时长换算，第二组每 2 期一次更新。共 16 期、最多 4 个尾段，分别在第 1、4、6 个共同边界恢复后继续，检查动作、计数、时延分量、交叉参考、自举与单次执行。任何硬错误阻止正式运行。
2. 使用[正式配置](../../configs/rebuild32.json)独立从零初始化，模型种子 20261216。训练 24 条连续两周轨迹，需求与策略种子分别从 32000000、32100000 递增。4032 期，更新 1+14+14 次。模型与训练状态、物理状态、参考值及策略随机流在共同边界持久化。工程权重不进入训练。
3. 冻结更新 0 和 29 的权重分别评价，每版各 8 条两周轨迹，配对需求种子 32200000–32200007，配对策略种子 32300000–32300007。先锁定终点再评价，不按中间结果选优。合计 2688 期。核对外生机会、资源和动作重放。仅在离线 Critic 误差复核时，两版均使用训练首组结清得到的参考，不反馈至 Actor。
4. 唯一主指标为全部留出计分请求结清总时延除以总接纳数。若终点更低，报告初步改善，否则报告未改善。同步披露逐对差异、吞吐、在途、分业务与分量、梯度裁剪、概率饱和、冻结 Critic 对完整剩余修正成本的误差和零预测对照。工程通过与学习效果分别判断。单条训练流、8 对环境不能证明收敛、泛化或重部署的因果贡献。
5. 工程与正式仿真共享 7200 秒上限，到共同边界保存，慢单步或当前整批更新可能跨限。超限或未结清只保留部分记录，禁止重跑补选。正式上限 6720 个计分期及 40 个尾段。原始文件仅存于本地 `runs/results/REBUILD32/`。运行提交、DLL 摘要、配置记录在 run.json 和各目录 manifest.json。

## 复现

从同一项目根目录、相同运行提交、空的 REBUILD32 结果目录开始。先用项目已有 Zig 构建专用 DLL。所有缓存与证据都留在本轮目录。工程和正式验收由 [verify_rebuild32.py](../../tests/verify_rebuild32.py) 调用原 [training.rollout.run](../../training/rollout.py)。已有 run.json 时拒绝再次运行。

```powershell
New-Item -ItemType Directory -Path runs/results/REBUILD32
$res = "runs/results/REBUILD32"
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared -DREBUILD25_ACCEPTANCE -DREBUILD29_ACCEPTANCE -DREBUILD30_ACCEPTANCE simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build.log" -First 24; exit 1 }
python -B -m unittest discover -s tests -p "test_rebuild*.py" -v
$env:PYTHONPATH = "$PWD"
python -B -u tests/verify_rebuild32.py
```

单次部署沿用原入口 `python -B -m training.deployment deploy`，由入口调用 training.rollout.main。运行提交中的协议曾把内部模块误写为直接入口，已用工程首步原始观测和种子核对下方命令。NPZ 含同一决策边界的 raw、valid、frame（157 个 float64）。输出按阶段 × 节点排列。连续执行用 Deployer 复用策略随机流。

```powershell
python -B -m training.deployment deploy engineering-deploy --config configs/rebuild32.json --weights runs/results/REBUILD32/engineering/policy-000.pt --seed 32190000 --observation runs/results/REBUILD32/deploy-input.npz
```

示例输入由本地 engineering/actions-0004.pt 的 32090000 路首个动作提取，raw 和 valid 分别取 observation 元组的两项，frame 取当步同名数组。输出 engineering-deploy.npy 以独占方式创建。命令行核对不会推进仿真。正式评估全部结清后，使用同一 PYTHONPATH 执行 `python -B tests/analyze_rebuild32.py`，复核训练目标、独立评价动作、外生记录及冻结价值误差。
