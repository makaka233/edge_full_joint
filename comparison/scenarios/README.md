# S1～S8独立冻结模型评价

基准分支为 `comparison/deterministic-scheduling`，基准提交 `f6ff0bd4fff97119f1a66a553ef2e2c899a8357b`。仅扩展comparison层；训练系统不导入本包。EXP114配置、EXP115权重、MECTF适配评分和32GS历史结果不改变。

**当前范围（2026-12-04用户收束）：只完成八场景构建，暂不开展参数扫描。** 已通过70组零GS核验及四项完整基准评价（672GS）；136项非基准评价均未启动。下面的`run/resume`是未来主动执行的能力说明，不表示当前已有扫描进程。已有源码、模型和历史文件11,675项前后哈希一致。

## 可执行入口

从项目根目录运行，使用包含原项目依赖的Python环境：

```powershell
# 当前研究机器已封存完整保护清单；首次迁移到另一工作环境时先提供本地源模型并封存。
python -B -m comparison.protect_results --root runs/results/comparison_evaluation/eight_scenarios
python -B -m comparison.scenarios.evaluate --phase prepare
python -B -m comparison.scenarios.evaluate --phase preflight
python -B -m comparison.scenarios.evaluate --phase seal
python -B -m comparison.scenarios.evaluate --phase baseline --workers 4
# baseline通过以后，run自动复用4项基准receipt，再执行其余注册点。
python -B -m comparison.scenarios.evaluate --phase run --workers 4 --backup-on-complete
python -B -m comparison.scenarios.evaluate --phase pause
python -B -m comparison.scenarios.evaluate --phase resume --workers 4 --backup-on-complete
python -B -m comparison.scenarios.evaluate --phase report
```

不能同时启动两个suite；文件锁阻止重复调度。每个job独立OS进程，最多4个、每个torch单线程。已完成结果验证receipt及execution hash后跳过。暂停在8GS完整快照边界生效，部署、队列和请求不断开。未审计工程失败不允许自动resume/retry。

`--backup-on-complete`只在全部注册结果完成、历史文件哈希复核通过后，提交源码、研究报告和public轻量统计/图，推送独立开发分支。完整物理快照、压缩请求账本、逐动作日志及成熟权重不上传。GitHub失败会留下明确错误，不重新运行物理实验。

## 参数构造与控制变量

|场景|原始配置生效点|变化|必须保持|
|---|---|---|---|
|S1|原make_world的configure回调，在World路由创建前|52条无向链路容量；104有向资源、路径秒/Mbit派生变化|拓扑、路由边权、CPU、无线AP|
|S2|同一configure回调|32节点CPU容量同比缩放|RAM/SSD、服务工作及请求过程|
|S3|UserPlan.generate前|initial/minimum/maximum/target_max_step按level/3500取round整数|人均20/3500、summary_scale=3500、活动时长与偏好规则|
|S4|UserPlan.generate前|population_sigma|总人数、用户生命周期与宏观需求随机创新；接入条件偏好可随位置派生变化|
|S5 RAM/SSD|resource_catalog.adapt输入的内存副本|仅available_ram或available_ssd|原物理设备、系统/背景占用记录、需求、CPU和业务资源需求|
|S6|原工作负载校准之后、World之前|各服务内部CPU按幂次分配，总量精确恢复|总工作、RAM/SSD、首尾及内部通信|
|S7|同一configure回调|内部边前输出与后输入同步倍率|首输入、末输出、CPU、RAM/SSD|
|S8|原CalibratedDemandWorld初始化之前|long_demand.daily_amplitude范围倍率|初始宏观相位、随机创新、热点机制、用户规则|

`WorldFactory`调用原 `make_calibrated_world`、原UserPlan和原 `resource_catalog.adapt`；构造参数注入仅在独立子进程的局部上下文有效。没有复制事件推进、KKT或Reward。

S6 alpha=1直接不操作，避免不必要舍入。其余alpha的末项采用剩余总量；若二进制舍入恰在不可表示的和边界，前一项最多移动几个ULP，再计算末项，确保Python原有求和次序的总量完全一致。此补偿只解决机器精度，不作物理调参。

S3本轮复用历史 `test.0` stable流。参考水平3500恢复原2500～4500配置；例如level4500注册区间3214～5786，实际stable流保持4500个活跃用户，但用户ID持续更替。不能宣称这条流同时测试了5786人。其余参数点保持相同外生请求随机键；每个点内P1/P3逐请求精确配对。

## 预算与去重

候选清单的实际总数为43（S5含4+5=9点），不是42。9个基准引用在有效配置、World、模型与请求协议相同后合并为1，得到35个唯一环境。两个种子、两方案、168GS共23520GS，基准672GS已包含在内，无额外自动重试预算。

每项先以原二进制覆盖MILP核验分阶段与聚合的RAM/SSD可行性；单副本证书不决定实际运行副本数。P1与P3使用同一分阶段可行域。不可行点标明无合法解，不填充延迟。P2/P4/P5没有本轮性能曲线。

## 恢复与只读验证

`state_io`保存完整物理图、队列闭包、当前候选、上下文和RNG；成熟学习对象通过已核验源模型引用加载，避免每8GS重复复制约160MB权重/Replay。源文件和完整学习状态哈希不符即拒绝恢复。每项首8GS真实状态自动往返加载，额外物理GS为0。

`worker`复用原 `physical_checkpoint.execute`，按8GS安全边界调用。边界只决定记录与暂停，物理队列保持连续。第168步使用原8秒tail，所有168个请求归属批次均结算。原始逐动作选择完整保存；P1实际合法Q值也保存，P3不调用S。1/64的因果状态样本预先固定用于复核，不根据表现挑选。

## 结果位置与解释

- `runs/results/comparison_evaluation/eight_scenarios/protocol.json`：封存候选、模型、随机键、预算。
- `preflight.json`、`zero/*/runtime.json`、`zero/*/demand_168.json`：配置差异、真实运行时、需求过程、可行矩阵。
- `jobs/<环境>.<方案>.<种子>/`：独立日志、attempts、checkpoint、逐动作和完整请求证据。
- `public/`：只对已有完整配对绘图；缺失不填值，两个种子分面呈现。
- `research/EIGHT_SCENARIO_EVALUATION/AI_RESEARCH_REVIEW.md`：自动生成已完成/未完成及真实配对结果。

这是冻结成熟模型的敏感性实验。不能将MECTF工作量估计当成真实最优Q，不能由低估计成本直接推断因果收益。若P3多场景占优，应如实报告学习型S的额外收益尚未成立，下一阶段独立验证原因；本轮不修改算法或选择模型。
