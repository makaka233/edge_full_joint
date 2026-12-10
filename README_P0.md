# 正式28阶段仿真工程：请求生命周期与物理快照集成 P0

**原始 GitHub 基准：** `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`。本交付是**覆盖到该基准的新增文件补丁**，不包含模型文件、不覆盖原始算法/物理参数/训练结果。离线运行验证使用了此前 P30 归档的 `runtime.tar.gz` 中的 engine 源码，并专门从该基准复原了完全一致的 `edge_joint/adaptive_physics.py`。原 `physics.py`、`model.py`、`cpu_allocation.py`、`world.py` 等经 Git blob SHA 验证一致；但 P30 归档不等于该 Git 提交的完整工作树。

## 已实际实现与验证

- `edge_joint/physical_rebuild/cancellable.py`：在正式 `PeriodSimulator`/`Simulator`/`Resource` 上**显式选择才启用**的请求到期取消；完整原28阶段串行流程；事件同一时间优先级；资源 settle → discarded work → KKT reallocate；背景任务和取消隔离；阶段记录不重复终止；`s_resource_credit`、结构化阶段观测兼容。
- `edge_joint/physical_rebuild/checkpoint.py`：恢复 live request、各资源 job、代数 KKT 工作量、arrival/deadline/resource 事件堆、S阶段观测、调用回调类型、部署矩阵与后台工作；采用 JSON + SHA256。不会把 Python 闭包持久化为不可审计的对象。
- `edge_joint/physical_rebuild/time_bridge.py`：7200秒周期和24秒样本的严格接口；只接受**实际事件检查点**；若样本穿越尚未知的下周期 D/T 决策，或缺少需参与竞争的后续外生到达流，立即报错；未经独立校准的快速路径默认拒绝。
- `tests/test_physical_rebuild_production.py`：21项底层测试，使用真实32节点、52链路、28阶段引擎。测试包括正常/取消/重复取消、跨周期、资源守恒、真正CPU抢占、背景工作、完整回调快照恢复、结构化观测和资源信用、原始未超时物理结果相等。
- `research/PHYSICAL_REBUILD_P0/smoke.py`：不用训练模型运行原网络事件引擎，保留正常完成和所有取消失败，并核对资源守恒。

### 正式工程安装

在本地**单独复制的** `46676aa...` 项目工作树中（不要覆盖历史模型、运行目录）：

```bash
# 从压缩包中直接解压新增 overlay 文件到仓库根目录
unzip edge_full_joint_physical_rebuild_P0_overlay.zip -d /path/to/edge_full_joint
cd /path/to/edge_full_joint
python -m pytest -q tests/test_physical_rebuild_production.py
python -m research.PHYSICAL_REBUILD_P0.smoke --out runs/results/PHYSICAL_REBUILD_P0/smoke.json
```

Windows PowerShell：

```powershell
Expand-Archive .\edge_full_joint_physical_rebuild_P0_overlay.zip -DestinationPath C:\path\to\edge_full_joint
cd C:\path\to\edge_full_joint
python -m pytest -q tests\test_physical_rebuild_production.py
python -m research.PHYSICAL_REBUILD_P0.smoke --out runs\results\PHYSICAL_REBUILD_P0\smoke.json
```

依赖沿用正式项目已有 `numpy`、`torch`、`scipy`、`pytest`；另外单独对归档的冻结EXP114 RAM/SSD表进行了物理映射和合法部署测试，但未执行完整EXP113/114配置生成入口；本轮可运行审查采用 Python 3.13.5、NumPy 2.3.5、Torch 2.10.0 CPU、SciPy 1.17.0、Pytest 9.0.2。

### 在物理代码中显式实例化（**不要直接替换正式训练入口**）

```python
from edge_joint.physical_rebuild import CancellablePeriodSimulator
sim=CancellablePeriodSimulator(env,valid_matrix,scheduler,
    step=1,version=0,collect=False,
    request_timeout_seconds=[1.5]*len(env.c.services))
sim.add_arrivals(arrivals)       # exogenous tape has REAL absolute seconds
sim.run_until(24.0+1.5)          # future competing arrivals must also be present
physical_error,capacity_error=sim.verify()
```

如需背景工作，`sim.add_background('name','cpu',node_index,work_cu)` 或 `('name','wired',directed_link_index,work_mbit)`；这里真实进入 KKT 任务集合，绝不通过虚构容量缩放实现。

## 现阶段不得宣称完成的功能

1. 原来的 `adaptive_training.episode` 及 `request_metrics` 仍以“24s + 8s批次结算”运行；本补丁**没有将它们偷偷改成新超时评分**，也没有验证其原训练 D/S/T 损失与新期限语义兼容。必须先建立正式 `RewardAccountant` 再显式接入。
2. **没有实现/验证高效跳过7200秒内未模拟的任务。** 全物理时间快照准确，但只从24s样本推断完整2小时仍可能漏报过载。未校准的 FAST 强制报错。
3. 真实迁移准备期、镜像传输与真实7200秒持有费用积分未接入；旧原代码仍是瞬时部署模型。
4. 快照包含完整当前 request/transition 历史，尚未实现长时间运行时的账本归档与内存回收。
5. `s_system_credit=True` 需要单独对取消后的系统级 cohort 信用适配，P0 会明确拒绝，不进行错误学习。
6. `external_fingerprint` 由调用者依据固定需求计划、未来到达表和调度策略版本计算。当前 P0 只验证其身份相等；**它不是自动验证外生流完整性的证明**。未来抽样评价必须核对真实 arrival tape。
7. 仅在此处所述的真实28阶段源码与固定网络配置上进行了回归；没有执行五种子5040GS或改进智能体性能的实验。

**接下来的必要工程环节（不是新一轮盲目实验）：** 将已完成的 P0 请求生命周期与全局期限计分正式对接；实现时间一致的宏观 `RewardAccountant`，使跨周期请求的迟到结算只计一次；建立经完整长时间参考校准的状态推进/抽样接口。之后才开启三智能体训练。
