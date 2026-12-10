# P1 正式28阶段引擎：7200秒宏观时钟、迟延Reward及费用账本

## 工程身份与严格边界

- 基准：`46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`；通过以前独立 P30 runtime 归档恢复工程，并按 Git blob SHA-1 确认关键物理/需求源码与基准一致。**这不是官方仓库全部文件的逐文件比对。**
- 此 ZIP 是包含 P0 和 P1 的**纯新增路径补丁**，可以覆盖安装到单独复制的历史仓库。原始 `edge_d/_engine/edge_rl/physics.py`、`edge_joint/adaptive_training.py`、`edge_joint/adaptive_physics.py` 以及原始 D/S/T 训练入口均不覆盖。
- `FullPhysicalMacroRunner` 是**真实完整7200秒连续物理事件参考入口**，已实现到达期归属的迟延Reward发布、长期持有费用积分、每周期最多一次重部署的真实费用、跨周期任务状态延续、结构化物理+Reward联合检查点。
- **FAST 24秒近似和实际20 req/s × 7200秒/周期的高负载正式训练并未实现。** 不可信快速估计会拒绝。没有运行 D/S/T 从零联合训练，没有重新调整任何 Reward 权重。

## 安装与验证

先创建**独立工作树**（不要覆盖历史模型、结果和旧训练源码），再从本ZIP解压至该工作树根目录：

```bash
unzip edge_full_joint_physical_rebuild_P1_overlay.zip -d /path/to/separate/edge_full_joint
cd /path/to/separate/edge_full_joint
python -m pytest -q tests/test_physical_rebuild_production.py tests/test_physical_rebuild_macro_P1.py
python -m research.PHYSICAL_REBUILD_P1.smoke --out runs/results/PHYSICAL_REBUILD_P1/smoke.json
```

PowerShell：

```powershell
Expand-Archive .\edge_full_joint_physical_rebuild_P1_overlay.zip -DestinationPath C:\path\to\edge_full_joint_p1
cd C:\path\to\edge_full_joint_p1
python -m pytest -q tests\test_physical_rebuild_production.py tests\test_physical_rebuild_macro_P1.py
python -m research.PHYSICAL_REBUILD_P1.smoke --out runs\results\PHYSICAL_REBUILD_P1\smoke.json
```

安装时运行 `python -m research.PHYSICAL_REBUILD_P1.verify_overlay --root .` 检查 `SHA256_MANIFEST.json` 的全部文件哈希；详见 `P1_IMPLEMENTATION_REPORT.md`。

## 一次宏观周期的使用接口

```python
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner

sim = CancellablePeriodSimulator(
    env, valid_28_by_32_matrix, frozen_scheduler,
    step=1, version=0, collect=False,
    request_timeout_seconds=service_specific_ttls,
)
runner = FullPhysicalMacroRunner(
    sim, scheduler_identity='hash-of-frozen-S',
    environment_identity='registered-demand-and-network-id',
)

# arrivals0 是真实 [0,7200) 中已经声明完整的到达清单；
# 这不是一个24秒短片段，也不可以仅声明「剩余时间没请求」。
step0 = runner.step_macro(
    arrivals0, action='KEEP', tape_complete=True,
    decision_identity='period0-D-T-identity', advance_demand=True,
)

# 若第0周期末仍有活跃请求，step0['released_rewards'] 无此期Reward。
# 下一周期的T仍可根据当前真实物理状态决策。
step1 = runner.step_macro(
    arrivals1, action='REDEPLOY', candidate=new_legal_matrix,
    tape_complete=True, decision_identity='period1-D-T-identity',
    advance_demand=True,
)
# released_rewards 可同时含到达期0、1，但每条结果都标注原 period。
```

### 时间 / 费用 / 奖励精确定义

- 时钟：绝对物理秒 `t=7200*k`；一宏观周期**真正调用** `sim.run_until(7200*(k+1))`，不把24秒队列拼接为跨两小时队列。
- 真实请求超时：`arrival_time + timeout_for_service`；超时立即取消且计罚。**400ms是平均时延目标，不是默认TTL**。P1烟测TTL=0.5秒仅供合成压力核验。
- 计分归属：每个请求按其到达时刻归属一个周期，真实完成或超时后**恰好记录一次**，跨7200秒的请求可使原周期Reward延迟发布。
- Reward： `-(10 * 当期全部请求的惩罚E2E均值(秒) + 持有费用 + 切换费用)`；10和费用公式均继承本基准。没有请求的周期时延部分为零，其他费用仍正常计入。
- 持有费用：原部署 `sim.holding_cost()` 定义为完整2小时标准费；按真实持有秒数 `dt / 7200` 积分。常量部署完整周期严格等于原费用。
- 切换费用：`sim.redeploy(candidate)` 原实现报告的数值，一次真实执行只收一次。KEEP和相同矩阵切换不计费。第0周期初始部署已在 `sim` 中存在；如需初装费，显式传 `initial_install_cost`，防止旧费用重复计费。
- P99：从该周期完整物理请求的惩罚E2E分布计算，不取各片段P99平均。
- 物理/Reward快照：`bundle = runner.checkpoint(external_fingerprint=...)`；`FullPhysicalMacroRunner.from_checkpoint(...)` 检查SHA256、冻结调度身份、环境身份、外生流身份和**需求随机过程完整状态摘要**。需求环境必须从匹配的用户计划/RNG状态恢复，否则拒绝，不会默默假装精确。

## 快速抽样与长期状态：不得绕过的限制

P1只完成 FULL_REFERENCE 的真实物理路径。`FastMacroGate` 没有独立校准证书时拒绝FAST。持久任务与真实队列可以从原28阶段引擎的结构化检查点恢复，但这并不等于能以少数24秒片段**准确推进**之前未模拟的几千秒的CPU/链路工作量、请求失败数和迁移状态。

P1使用 caller 声明的完整外生到达清单，不能从列表本身推断是否遗漏；其SHA256用于内容复核，不代表已经证明需求生成器的统计真实性。P1 smoke 使用每周期早期短突发及跨周期到达的**稀疏合成完整清单**，只验证物理和结算正确性，不报告部署算法质量或原人口负载下的系统性能。

## 可复原日志及现阶段尚未实现项

- P0：21项；P1：23项；合计44项测试通过。双种子2×7200秒真实事件执行，对照本机相同物理环境的直接连续调用、宏观分期调用及SHA256快照恢复。试验完整数值见 `research/PHYSICAL_REBUILD_P1/evidence/P1_SMOKE.json`。
- 未集成旧 `adaptive_training.episode`（仍采用旧24+8计分）；也未训练 D/S/T；这些接口的损失、延迟信用和更新周期需要下一阶段显式迁移。
- 未实现真实镜像拉取/预热迁移、持久大规模请求记账归档、可校准的7200秒快进和各负载层分层采样。因此 **不能宣称 P1 已是每种子5040GS正式训练入口**。
- 真正负载2小时参考产生大量请求，内存和墙钟成本尚未校准；FAST必须在有完整参考的独立验证通过后才可接入。
