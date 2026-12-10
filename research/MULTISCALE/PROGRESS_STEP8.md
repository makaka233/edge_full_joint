# 第八轮：分层原生采样的双时间尺度环境及168/336GS短训

**基准** `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`，**分支** `research/dual-timescale-continuous-46676aa`。任何原始训练和失败产物保持独立。

## 1. 必须接受的第七轮真实负结果

第七轮GitHub Actions原始产物`acceptance_stage7.json`已经确认：

- Seed20261113全7200秒真实EXP112/114仿真在**4824物理秒/240.54墙钟秒/485.92MiB**处中止。
- Seed20261117在**6000物理秒/240.65墙钟秒/486.37MiB**处中止。
- 两种子8×24秒D/S/T接入测试在实验终止时均报`Consume all training transitions before exact compaction`，因此没有获得成功完成的三优化器证书。
- 原阶段的回归和工作流“success”并不等于科学验收。见GitHub Actions `48583519073`。

第六轮流体代理在持续拥塞下低估未完成请求118/117，所以流体E2E/Reward **不得**直接训练D/T；完整原生7200秒精细仿真目前也不符合规模化训练预算。

## 2. 本轮明确设计：**抽样式半马尔可夫实验环境**，而不是7200秒精确仿真

- 一个GS的业务决策与用户生命周期开启新的7200秒需求状态。168个GS形成一条14天**连续需求计划**；336GS包含两条互相独立的168周期需求轨迹，不得画成一条未中断物理队列。
- 各GS在8个等跨度时间层中抽4个24秒样本，统计不确定性超过阈值时最多扩展到8个。每个样本都使用原EXP112/114网络、完整28阶段任务链、官方CPU分配器和有线链路KKT逐请求事件仿真。抽样时刻对齐24秒网格，便于完整原生参考重放完全同一随机请求流。
- 使用`ResourceRiskLedger`从每个原生窗口实际接纳的各CPU/链路/无线工作量构建**跨GS保留的容量压力近似账本**。每个宏周期用样本中的最大资源需求率（不是最有利的均值）与真实资源容量核算可能持续增长的积压；估计超过阈值时只能**拒绝**D/T训练标签，不能把代理排队面积换算为E2E。账本在同一168GS轨迹内不清零；新独立生命周期轨迹才重置。由于未抽样时段可能存在隐藏峰值，此账本不是严格的真实队列上界。
- **未仿真的7200秒间隔不声称存在精确已知的请求队列**。当已采样窗口发现未结算请求、接近饱和资源或置信区间过宽，立即拒绝向D/T输出该GS的训练Reward，最多容忍16个连续被拒绝GS并安全终止。拒绝样本仍完整保留。
- 使用实际采样窗口的完成/截止E2E以及原研究按每GS计的持有、切换成本生成名为`reward_sampled`的代理目标。该数据绝对不能写进`reward_raw_full_7200`；原物理意义上的准确全7200秒P99、截止率和系统Reward**没有获得认证**。
- 采样假设属于**有条件的低风险、近似再生队列**，只对采样到的微观状态成立。被省略的分钟可能存在积压；端到端可靠性没有由任何局部队列消散测试无条件证明。误差门控是经验方法，不是数学严格上界。

## 3. 已实现的真实D/S/T算法接线

- D：原版`DirectMatrixPolicy`在真实39维阶段节点特征上产生可微高斯评分、一次解码28×32合法矩阵；仅执行过的部署携带原始log概率和被风险门控接纳的样本回报。每8GS尝试一次参数更新，未执行提案没有梯度。基线来自过去已观察样本，不能用未来奖励调整当前决策。
- S：原生Masked DDQN逐请求逐阶段使用原生事件仿真选择执行节点，每GS从实际物理转移更新；保留真实KKT共享资源和阶段依赖。
- T：使用原版74维`PlannedTiming`的DDQN。GS0–31仅在**训练**中采用预声明8GS尝试重新部署的探索日程；GS32起学习KEEP/REDEPLOY；原生事件窗口的事实回报被明确标记为`sampled_native_strata_not_exact_7200`。由于S每GS更新，T保留**每GS精确的D/S行为版本**，并使用明确的uniform离策略经验回放，而不是将8个不同版本假装成同一版本。
- 所有三个模块使用真实神经网络权重、优化器、物理动作。`48GS --stop-after`仅作为失败可见的工程前缀，不算完成训练；`336GS`必须包含168/336检查点和独立评价。

## 4. 原生精度校准与风险限制

`calibrate_sampled.py`在原EXP112/114配置中连续精确执行**192秒**的8个24秒窗，对照使用相同外生请求流的4个独立微窗口。各自保留排队、截尾和误差，含正常与1.35倍需求压力（压力倍率**仅用于校准实验，不进入训练环境**）。只有在预注册的正常负载绝对均值误差≤80ms，以及压力场景要么拒绝要么误差≤80ms时，才启动原型训练。

**192秒验证不代表7200秒已经认证**。正式科学验收仍需独立、状态匹配的真实7200秒参考（可以使用更小规模的压力分层），以及相应的统计偏差和风险覆盖证据。超出域外的状态必须拒绝，不允许从流体队列面积生成奖励。

## 5. 独立冻结评价与模块贡献

同一未见需求上分别测试随机参数初始化0GS、训练至168GS、训练至336GS的冻结D/S/T策略；每种子独立保留逐GS无平滑样本Reward和E2E。168和336还分别执行**相同D/S但T始终KEEP**、**相同S/T但替换为初始D权重**的对照；使用相同外生随机键、真实部署费用，不拼接轨迹。

注意：这些比较目前只涉及采样式实验目标，不能代表完整7200秒系统的真实净收益。如两种子中任一种没有出现独立冻结Reward和E2E改善、D或T贡献不足、或严重拒绝，则不得声称研究成功。

## 6. 可复现命令（要求完整历史工程）

```bash
python -m scripts.prepare_joint_inputs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_representative.py tests/test_stage8_contract.py
python -m research.MULTISCALE.calibrate_sampled --seeds 13 17 --factors 1.0 1.35 --out runs/results/MULTISCALE_STAGE8/calibration.json
python -m research.MULTISCALE.representative_joint --seed 20261113 --gs 168 --stop-after 48 --root runs/results/MULTISCALE_STAGE8/smoke_13
python -m research.MULTISCALE.representative_joint --seed 20261113 --gs 336 --root runs/results/MULTISCALE_STAGE8/seed_20261113
python -m research.MULTISCALE.representative_joint --seed 20261117 --gs 336 --root runs/results/MULTISCALE_STAGE8/seed_20261117
python -m research.MULTISCALE.stage8_summary --root runs/results/MULTISCALE_STAGE8 --gs 336 --out runs/results/MULTISCALE_STAGE8/acceptance.json
```

仓库CI使用`multiscale-stage8-sampled.yml`在校准通过后执行双种子336GS；超时、显著误差或任一轨迹拒绝过多则安全中止并保留完整前缀。

## 7. 晋级条件

真正的晋级并非“工作流绿色”：两种子全部336GS运行、三个网络有非零有效梯度、每条独立冻结需求的Reward提高与E2E下降、原始负峰/截尾保留、相同S下D与T各自具有净收益，同时在高风险状态下有独立真实物理误差证据。任何未满足项目应在报告中明确失败；**不得由本阶段源码或局部误差门槛预先宣布达到5040GS正式训练条件**。
