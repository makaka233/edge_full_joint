# 当前开发架构与版本边界

本说明维护当前开发入口和模块职责。历史研究结论按 [研究索引](RESEARCH_INDEX.md) 查阅，不因本轮文档整理而重新验收。

## 当前身份

| 对象 | 身份与状态 |
| --- | --- |
| 7200 秒原生候选备份 | 提交 `2a3575739256f94d1557ee74a075f6ef830e84bd`，原分支 `research/native-7200s-rebuild-backup-20261211` |
| 候选的参考源码 | `733dbbc77d8e392e33808456efd1ed0297ab64df`，来自备份元数据 |
| 更早的冷启动研究快照 | `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`；不能与上述参考源码混用为同一物理版本 |
| 当前候选验收状态 | `UNVERIFIED_BACKUP_BLOCKED`；Windows 有限构建/接口/4GS恢复验证完成，完整物理验收尚未完成 |
| 历史正式基准 EXP116 | `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`；本次工程整理没有替换其历史身份 |

本地 Windows 适配曾中止，后经用户明确授权完成有限构建与运行验证，见[Windows交接](../research/NATIVE_7200S_WINDOWS_VERIFY_20261212/AI_RESEARCH_REVIEW.md)。实际运行仍须记录工作区差异、配置和二进制哈希；当前HEAD不能描述未提交的历史日志。原始ZIP不包含模型，新增模型与二进制也不随源码提交。

## 目录职责

| 位置 | 当前职责 | 使用边界 |
| --- | --- | --- |
| `scripts/native_7200s.py` | 当前候选的根目录命令入口 | 入口整理本身不证明物理、训练或 Windows 验收通过；支持项以该命令帮助为准 |
| `research/NATIVE_7200S_BACKUP_20261211/source/accelerated/` | C++ 原生候选、Python 接口、需求、D/S/T 适配与训练编排 | 当前仍在原位置，不与旧训练入口交叉组合 |
| `edge_joint/physical_rebuild/` | 根工程 P0–P9 Python 物理与学习接口实现 | 保留独立源参考和回归用途；具体对照必须固定对应提交 |
| 根目录 `edge_d/`、`edge_s/`、`edge_joint/` 其他模块 | 既有历史训练、调度、部署和联合运行实现 | 不是新候选代码的自动替代；不要用其旧入口启动当前候选实验 |
| 候选 `source/tests/source_reference/` | 已封存的学习、需求等源代码参考 | 保持来源及哈希，用于独立一致性检查，不随候选一起改写期望值 |
| `tests/` 与候选 `source/tests/` | 分别对应根工程与候选的测试 | 两套测试覆盖对象不同；测试通过数量不能互相替代 |
| 根目录 `configs/` 与候选 `source/configs/` | 各自版本的配置 | 暂不合并；先核对生效路径、字段、单位、精度及哈希 |
| `research/<实验编号>/` | 协议、复现说明、`AI_RESEARCH_REVIEW.md` | 后续活动代码逐步收拢，但本轮不移动核心代码 |
| `runs/results/<实验编号>/` | 原始日志、模型、检查点、失败记录、评价与图表 | 保留既有数据；新运行使用独立标识，不覆盖历史结果 |

## 当前候选的调用关系

```text
项目根目录命令入口
  ├─ 构建 / 检查 / 资源预检
  ├─ run_formal.py / restartable_train.py
  │    ├─ formal_userplan.py + formal_demand.py：外生需求
  │    ├─ strict_agents.py 等：D/S/T 决策与学习
  │    ├─ native_bridge.py → native_api.cpp → native_exact.cpp：物理执行
  │    ├─ deployment_resources.py：部署资源与费用
  │    ├─ training_checkpoint.py：原子保存、源码身份与完整状态恢复
  │    └─ training_records.py：到达期结算与稳定 CSV 格式
  ├─ audit-config → source/scripts/audit_config.py：只读来源核对
  └─ 独立评价与原始记录分析
```

`run_formal.py` 保留主循环：决策、物理推进、S 更新、已结算到达期入账、D/T 原更新、需求推进、检查点。最终尾窗仍由该循环安排。`training_records.py` 仅接收已经结算的实际到达期及其当时布局，不能使用结算时的新布局替换费用归属，也不推进物理。固定布局单 GS 评价保留自己的费用口径。

`training_checkpoint.py` 集中保存 Python 学习状态、随机状态、物理状态和源码身份。新增 helper 也加入身份校验；旧导入 `run_formal.save_cp/load_cp/code_identity` 继续有效。智能体与需求类未移动，完整状态的序列化模块名不变，但旧检查点仍会因源码哈希改变而拒载，需在原提交恢复。

`native_exact.cpp` 仍同时承担事件推进、资源竞争、原生 S 推理、阶段经验及物理状态序列化。其拆分仍待专门内部事件回归，不以本轮 Python 编排整理代替。

物理参数还出现在 `physical_inputs.json`、`scenario.hpp`、`deployment_resources.py` 和配置文件中。`audit-config` 核对主要来源：CPU/WORK/INPUT 解析后精确一致，OUTPUT 保留三处既有浮点舍入差；当前周期为7200秒、截止1.5秒、尾窗1.50001秒、AP为300Mbps。长期需求 JSON 的 `micro_seconds=24` 不控制此候选时域。报告区分已检查字段与仅记录来源的字段，不证明完整物理正确性，不生成第二份可编辑配置。

## 后续收拢原则

1. 保持一个主工作区，通过 Git 分支与提交标识版本。文档与命令统一后，再逐步迁移活动代码到既有模块。
2. 核心模块最终不得反向依赖 `scripts.exp*` 或实验专属的 `research.*`。先查实际调用链，再提取公共函数，不通过复制整套工程解耦。
3. 物理层只产生真实事件、队列与费用事实；智能体层处理观测、动作和学习；编排层安排调用时序与恢复；脚本层仅解析命令和调用模块。
4. 保留 Python 独立参考与固定测试输入。C++ 存在不构成删除参考实现的依据。
5. 不改已有检查点的身份保护。文件迁移会影响 Python 序列化模块路径与源码哈希；Windows/Linux 的二进制和 ABI 也不同。任何兼容迁移须单独验证，不能关闭校验来加载旧状态。

## 进入下一批改造前的验收

- Windows：已完成单种子降载4GS构建、加载、运行与同机恢复；边界无在途请求，尚需积压状态和正式负载验证，不能外推为全部兼容性通过。
- 行为保持：相同外生请求指纹、相同策略动作下比较请求终态、费用与 Reward 分项、跨期队列和恢复后继轨迹。
- 独立物理配对：原报告要求的七类 P9/C++ 内部事件配对仍然保留。既有请求终态配对不能替代内部事件级验收。
- 正式负载：原报告的双种子 168/336 GS 门槛仍未完成；本轮不启动这类任务，也不把短检查作为其替代。
- 发布与恢复：每批只提交自身变更；历史日志和其他未提交工作保持独立。任何归档动作都先核对远端恢复点、未跟踪数据和引用，再追加既有路径索引。

原始验收范围与限制见 [候选已验证范围及阻塞项](../research/NATIVE_7200S_BACKUP_20261211/source/docs/CURRENT_VERIFIED_SCOPE_AND_BLOCKERS.md)。其中的测试数字属于原交付记录，不是本轮 Windows 重跑结果。
