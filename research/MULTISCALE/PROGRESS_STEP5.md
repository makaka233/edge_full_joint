# 第五轮：正式生命周期D/S训练、原生74维T训练与非空队列校准

**基准** `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`；**独立分支** `research/dual-timescale-continuous-46676aa`。

## 研究结论使用范围

这轮不是重新重复“静态强/动态弱”诊断，而是修复上一轮原生短训入口的`DynamicWorld.user_plan`问题，并真实检查三个网络是否能够在原来的工程环境进行更新。

### 1. 正式生命周期D/S短训

`short_native_joint_corrected.py`不再采用`inventory_joint.world()`。通过`train_paired_joint.configure` + `matched_service.world`，装配EXP112生命周期、EXP114资源配置；调用原`paired_native.episode()`进行每种子2个各8 GS短训，并独立冻结8 GS评价。

- D：原生`DirectMatrixPolicy`（28×32）与Adam；S：原生`cold-outcome-ranker`与DDQN。
- T：74维真实网络**冻结**，作为D/S基础连通检查。
- 每个独立8GS训练回合单独保存原始Reward，严禁将二者视作一条连续物理轨迹。

### 2. 74维T原生短联合训练

`audit_original_74.py`审计**已经存在的历史训练入口**`research.DST_ZERO_FRONTIER.fleet`：

```bash
python -m research.DST_ZERO_FRONTIER.fleet --arm direct-matrix \
  --scheduler cold-outcome-ranker --windows 176 --seeds 20261113 20261117 \
  --jobs 2 --root runs/results/MULTISCALE_STAGE5_ORIGINAL74
```

该入口按原生策略分别完成D/S短回合与T连续24秒物理窗口；不是新的7200秒长期状态系统。审计器检查真实完成状态、D/S/T更新计数、T窗口时序、原始Reward，逐文件复制原始物理轨迹，不拼接独立训练回合。若发生严重失败、安全停止、T没有更新或原始物理奖励缺失，明确报告拒绝验收。

### 3. 非空队列原生物理精度校准

`stress_native.py`用原生`PeriodSimulator`与`NativeSparseFluid`，以两个独立种子、一个有意过载的**2节点/3阶段合成小场景**生成共同带时间戳请求；连续24秒中每6秒检查同一事件队列和聚合队列的剩余任务量与资源工作量。请求不在6秒窗口重置。

这是**精度压力测试，而不是为了让动态部署获胜而改变训练环境**。原生在途请求会被保留，严重积压不会被清零；但聚合的平均时延代理、P99、截止违约和长期Reward依然不得作为认证过的学习回报。

### 4. 一次性GitHub CI

`.github/workflows/multiscale-stage5-native.yml`在同一独立分支执行：

1. 本地原生接口和新审计单元测试。
2. 非空队列KKT与流体近似比较。
3. D/S在正式EXP112/114环境的2×8 GS短训。
4. 历史原生74维T的两种子176 GS从零训练与原始日志审计。
5. 任一步失败也上传原始日志；`stage5_summary.py`从结果文件给出严格非晋级状态。

原`multiscale-native-smoke.yml`改为仅手动触发，以避免同一次提交重复触发旧的失败入口和训练计算。

## 本地已验证范围

在不含完整历史`edge_d`源码的独立环境中，

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests
```

结果为**60通过、2跳过**（跳过的是需要完整原生仓库才能运行的物理集成）。新增脚本语法检查通过。所有远端真实训练与精度测量必须以GitHub Actions完成后的**artifact原始报告**为准，本地不得预填实测结论。

## 绝对不能声称已通过的验收

- 非空状态下聚合E2E、P99和截尾概率的严格精度；
- 7200秒时间尺度上的真实D/T Reward一致性；
- 新的连续7200秒物理模型与D/S/T真正联合收敛；
- 两种子独立冻结评价Reward持续上升、E2E持续下降；
- 已解决密集部署初始化和真实动态部署净收益不足的问题。

即使此轮原生74维T短训成功，也只能作为**原有24秒物理系统的优化器连通性及训练工程基线**。下一阶段必须补齐跨尺度长期物理回报和真实队列年龄/截止的校准，才允许把新聚合模型用于D/T训练。
