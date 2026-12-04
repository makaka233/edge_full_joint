# 八场景独立评价框架：工程交接报告

## 本轮收束决定

2026年12月4日用户将当前任务收束为“完成8场景构建即可，不必直接进入对比试验”。已遵照执行：**八场景框架建设完成，停止在基准核验之后，不启动任何非基准参数点的物理比较。** 下文140项是原预登记计划，不是本轮必须继续消耗的运行任务；其中136项暂缓，不能据此宣称八场景正式性能比较完成。先前测算的全扫描结束时间不再适用。

实际新增执行仅为四项基准评价，共672GS；无训练、无新增梯度、无失败重跑。四项均完成168个普通窗口及原8秒tail。P1与历史EXP115逐请求身份、168步动作、Reward、E2E及费用一致（数值容差atol=1e-10，rtol=0）；P1/P3每个种子逐条请求配对通过。

工程验收证据：

- S1～S8共43个名义点、35个唯一有效环境，两个种子的70组零GS配置、运行时及参数差异检查全部通过。
- 每个有效环境的28阶段和10聚合服务RAM/SSD覆盖MILP均存在合法解。证书只证明可行性，不给运行部署设置副本配额。
- 两种子的只读学习状态及完整物理状态序列化零GS核验通过；四个基准进程首8GS完整快照往返通过，无重复推进物理步。
- 受保护的11,675个文件在运行前后哈希核验无变化，包括历史源码、冻结配置、成熟模型及既有结果；结果见`protection_after.json`。
- 新代码只位于`comparison/scenarios/`。原训练入口、确定性评分、事件仿真、KKT与Reward文件无差异。

源码/零GS归档提交：`ca7c1ace7575ee6fe8db2086222e4798c17f1926`；开发分支：`comparison/eight-scenario-evaluation`。本次基准结果与收束决定另行追加提交，不改写前述提交。

独立复核入口为`python -B -m comparison.scenarios.evaluate --phase preflight`；它不推进物理时间。已有结果可使用`--phase report`重新生成，但该命令生成的是原注册计划进度报告，本节用户收束决定另保存在`runs/results/comparison_evaluation/eight_scenarios/public/scope_decision.json`。下文`run/resume`命令仅供未来明确决定开展对比时使用，本轮不执行。

完整场景适配点、控制变量及重现命令见[框架说明](../../comparison/scenarios/README.md)。轻量证据和原始曲线见[public目录](../../runs/results/comparison_evaluation/eight_scenarios/public/)，完整请求与物理状态仅在本地保留。注意`cpu_end/link_end`为最后24秒窗口边界积压；终点tail后的未完成情况应读取`terminal`，不能混同。

以下保留实际基准数据和原注册清单，未运行的参数点明确列出。

更新时间：2026-12-04T18:36:19.493663+08:00；完成 4/140 项。
新增物理尝试 672/23520 GS；完成物理窗口 672；新增梯度0。
**当前状态：尚未完成全部参数点，不声明正式比较完成。**

## 方法和保护

基准为EXP114冻结环境及EXP115两种子last。生产训练代码、Reward、KKT及确定性评分不改动。每环境/方案/种子独立进程，所有学习状态冻结。S1～S8配置在World、用户计划或长期需求初始化前应用。
P1为成熟学习型D/S/T；P3仅替换S，保留同种子D/T。本结果是冻结模型敏感性比较，不是各环境独立匹配训练，也不包含P2/P4/P5虚构结果。

## 参数和预算

实际43个参数点，包括S5的4个RAM及5个SSD点；9个基准引用经配置、运行时、模型和请求协议核验，合并为35个唯一环境。140项×168GS=23520GS，无自动重试预算。
S3按level/3500同比缩放initial/minimum/maximum/target_max_step，其他活动时间分布及20/3500人均请求率不变。本轮同配对历史test.0是stable模式，因此各水平实际总人数恒定、个体持续更替；配置上下界并不等于本流遍历了全部范围。
S4使用同一随机创新与用户活动区间；接入改变可通过原接入节点条件偏好分布改变服务构成，不能解释为完全固定业务构成下的纯集中度效应。
S6仅将CPU工作重新分配到本服务阶段，利用至多几个ULP的舍入补偿保持每服务Python求和与基准完全相等；alpha=1不做算术变换。原RAM/SSD和通信保持。S8在原long_demand初始化前缩放幅度，独立核验无额外归一化消除效应。

## 完整配对结果

|环境|种子|P1 E2E ms|P3 E2E ms|差异%|P1/P3严重负峰|P1/P3截尾|P1/P3总费用|
|---|---:|---:|---:|---:|---:|---:|---:|
|baseline|20261113|374.5662|373.4576|-0.2960|0/0|0/0|13.47847/13.47657|
|baseline|20261117|332.2217|331.1898|-0.3106|0/0|0/0|20.69381/20.69409|

## 解释边界与下一阶段

当前完整配对中，P3完成E2E较低的数量为2/2。必须同时比较惩罚E2E、费用、可靠性及逐种子结果。
学习型S的全部实际合法Q排序、与当前工作量估计器的选择差异和Q差保存在逐动作压缩日志；该估计器不是物理最优真值。状态已包含CPU容量、当前与在途CPU工作、链路状态；有这些输入不等于Q估计准确。调度导致队列和D/T反馈分化，不能把全部最终差异归于单步Q误差。
如果完整结果持续支持确定性调度优势，则已有学习型S未证明额外收益；价值估计误差、与共享KKT下长期后果的匹配程度、D/T联动及24秒代表窗口造成的决策空间限制仍需独立因果验证。本轮不改变算法或重新挑选模型。
原Reward仍按既定环境公式，任务E2E按请求分子分母汇总；原始168点曲线不平滑、不删负峰，不跨回合连线。完整末端为4032秒普通窗口加8秒tail，不以167GS替代终局。

## 运行和恢复

```powershell
python -B -m comparison.scenarios.evaluate --phase prepare
python -B -m comparison.scenarios.evaluate --phase preflight
python -B -m comparison.scenarios.evaluate --phase run --workers 4 --backup-on-complete
python -B -m comparison.scenarios.evaluate --phase pause
python -B -m comparison.scenarios.evaluate --phase resume --workers 4 --backup-on-complete
python -B -m comparison.scenarios.evaluate --phase report
```

每8GS保存完整连续物理状态，模型以校验哈希的只读源引用恢复，无需反复复制成熟权重。每项首8GS真实快照往返不增加GS。暂停在安全边界生效，已完成receipt经核验后跳过。工程失败禁止自动重试；有限性能失败完整保留。
本地结果：runs/results/comparison_evaluation/eight_scenarios/。完整请求账本、物理快照和逐动作日志不上传；public目录保存轻量统计和图。源码及协议见comparison/scenarios/。

## 尚未完成

- S1.0p25.proposed.20261113
- S1.0p25.deterministic.20261113
- S1.0p25.proposed.20261117
- S1.0p25.deterministic.20261117
- S1.0p5.proposed.20261113
- S1.0p5.deterministic.20261113
- S1.0p5.proposed.20261117
- S1.0p5.deterministic.20261117
- S1.0p75.proposed.20261113
- S1.0p75.deterministic.20261113
- S1.0p75.proposed.20261117
- S1.0p75.deterministic.20261117
- S1.1p25.proposed.20261113
- S1.1p25.deterministic.20261113
- S1.1p25.proposed.20261117
- S1.1p25.deterministic.20261117
- S2.0p6.proposed.20261113
- S2.0p6.deterministic.20261113
- S2.0p6.proposed.20261117
- S2.0p6.deterministic.20261117
- S2.0p8.proposed.20261113
- S2.0p8.deterministic.20261113
- S2.0p8.proposed.20261117
- S2.0p8.deterministic.20261117
- S2.1p2.proposed.20261113
- S2.1p2.deterministic.20261113
- S2.1p2.proposed.20261117
- S2.1p2.deterministic.20261117
- S2.1p4.proposed.20261113
- S2.1p4.deterministic.20261113
- S2.1p4.proposed.20261117
- S2.1p4.deterministic.20261117
- S3.2500.proposed.20261113
- S3.2500.deterministic.20261113
- S3.2500.proposed.20261117
- S3.2500.deterministic.20261117
- S3.3000.proposed.20261113
- S3.3000.deterministic.20261113
- S3.3000.proposed.20261117
- S3.3000.deterministic.20261117
- S3.4000.proposed.20261113
- S3.4000.deterministic.20261113
- S3.4000.proposed.20261117
- S3.4000.deterministic.20261117
- S3.4500.proposed.20261113
- S3.4500.deterministic.20261113
- S3.4500.proposed.20261117
- S3.4500.deterministic.20261117
- S4.0.proposed.20261113
- S4.0.deterministic.20261113
- S4.0.proposed.20261117
- S4.0.deterministic.20261117
- S4.0p2.proposed.20261113
- S4.0p2.deterministic.20261113
- S4.0p2.proposed.20261117
- S4.0p2.deterministic.20261117
- S4.0p6.proposed.20261113
- S4.0p6.deterministic.20261113
- S4.0p6.proposed.20261117
- S4.0p6.deterministic.20261117
- S4.0p8.proposed.20261113
- S4.0p8.deterministic.20261113
- S4.0p8.proposed.20261117
- S4.0p8.deterministic.20261117
- S5_RAM.0p4.proposed.20261113
- S5_RAM.0p4.deterministic.20261113
- S5_RAM.0p4.proposed.20261117
- S5_RAM.0p4.deterministic.20261117
- S5_RAM.0p6.proposed.20261113
- S5_RAM.0p6.deterministic.20261113
- S5_RAM.0p6.proposed.20261117
- S5_RAM.0p6.deterministic.20261117
- S5_RAM.0p8.proposed.20261113
- S5_RAM.0p8.deterministic.20261113
- S5_RAM.0p8.proposed.20261117
- S5_RAM.0p8.deterministic.20261117
- S5_SSD.0p05.proposed.20261113
- S5_SSD.0p05.deterministic.20261113
- S5_SSD.0p05.proposed.20261117
- S5_SSD.0p05.deterministic.20261117
- S5_SSD.0p1.proposed.20261113
- S5_SSD.0p1.deterministic.20261113
- S5_SSD.0p1.proposed.20261117
- S5_SSD.0p1.deterministic.20261117
- S5_SSD.0p2.proposed.20261113
- S5_SSD.0p2.deterministic.20261113
- S5_SSD.0p2.proposed.20261117
- S5_SSD.0p2.deterministic.20261117
- S5_SSD.0p5.proposed.20261113
- S5_SSD.0p5.deterministic.20261113
- S5_SSD.0p5.proposed.20261117
- S5_SSD.0p5.deterministic.20261117
- S6.0.proposed.20261113
- S6.0.deterministic.20261113
- S6.0.proposed.20261117
- S6.0.deterministic.20261117
- S6.0p5.proposed.20261113
- S6.0p5.deterministic.20261113
- S6.0p5.proposed.20261117
- S6.0p5.deterministic.20261117
- S6.1p5.proposed.20261113
- S6.1p5.deterministic.20261113
- S6.1p5.proposed.20261117
- S6.1p5.deterministic.20261117
- S6.2p0.proposed.20261113
- S6.2p0.deterministic.20261113
- S6.2p0.proposed.20261117
- S6.2p0.deterministic.20261117
- S7.0p5.proposed.20261113
- S7.0p5.deterministic.20261113
- S7.0p5.proposed.20261117
- S7.0p5.deterministic.20261117
- S7.1p5.proposed.20261113
- S7.1p5.deterministic.20261113
- S7.1p5.proposed.20261117
- S7.1p5.deterministic.20261117
- S7.2p0.proposed.20261113
- S7.2p0.deterministic.20261113
- S7.2p0.proposed.20261117
- S7.2p0.deterministic.20261117
- S8.0.proposed.20261113
- S8.0.deterministic.20261113
- S8.0.proposed.20261117
- S8.0.deterministic.20261117
- S8.0p5.proposed.20261113
- S8.0p5.deterministic.20261113
- S8.0p5.proposed.20261117
- S8.0p5.deterministic.20261117
- S8.1p5.proposed.20261113
- S8.1p5.deterministic.20261113
- S8.1p5.proposed.20261117
- S8.1p5.deterministic.20261117
- S8.2p0.proposed.20261113
- S8.2p0.deterministic.20261113
- S8.2p0.proposed.20261117
- S8.2p0.deterministic.20261117

## 工程失败记录

{}
