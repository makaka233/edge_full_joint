# 当前架构与版本边界

活动代码已迁入根工程核心包，运行不依赖历史研究源码。原生候选来源为 `2a3575739256f94d1557ee74a075f6ef830e84bd`，原参考源码为 `733dbbc77d8e392e33808456efd1ed0297ab64df`。迁移前恢复点为 `dfc62bfc9aa5112c3a460d3a1faef49582043aed`。

EXP116 独立历史正式基准仍为 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`。工程重构完成与完整物理验收分开；后者仍为 `UNVERIFIED_BACKUP_BLOCKED`。

## 调用关系

```text
scripts/native_7200s.py：解析、路径保护、分派
  ├─ configuration：配置和二进制身份核验
  ├─ build_native / preflight_official：构建与资源检查
  ├─ run_formal / restartable_train：连续执行与原边界恢复
  │    ├─ edge_d.native7200：D网络、合法解码
  │    ├─ edge_s.native7200：S网络、Replay、逐GS学习
  │    ├─ timing：T网络与原D/T信用编排
  │    ├─ formal_userplan / formal_demand：外生需求
  │    ├─ formal_observation / deployment_resources：观测与费用
  │    ├─ native_bridge → native/*.cpp：物理与阶段经验
  │    ├─ training_records：到达期结算与CSV输出
  │    └─ training_checkpoint / runtime_identity：恢复与身份
  ├─ evaluate_formal：原单GS固定D×S评价
  └─ validation/*：审计、比较及原验收工具
```

除明确标出的 D/S 外，以上模块均位于 `edge_joint/native7200/`。

主循环保持原顺序：D提案、T决策、真实执行、S更新、已结算期入账、D/T原更新、需求推进及检查点。最终尾窗不是新训练GS。网络、Reward、随机消费和更新时序未改。

`native_exact.cpp` 继续承担事件、资源竞争、S推理及物理序列化，本轮保留其字节。全面拆解内核不是本次六项工程验收的前置条件。Python参考仍独立保留，不与当前内核混用版本身份。

## 配置权威来源

`configs/native7200/contract.json` 登记28项活动数据和消费者，明确权威来源并严格校验，没有静默统一重算数值。

| 内容 | 来源与校验 |
|---|---|
| CPU、工作量、输入量、拓扑和服务 | 当前JSON与C++表逐项核对；路由连接检查；OUTPUT已知舍入差精确登记 |
| RAM/SSD、合法性与费用 | `deployment_resources.py` 原六位表与公式；表、系数、AST、哈希校验 |
| 生命周期与长期需求 | 两份当前JSON和实际消费者；全字段及未用元数据可导出 |
| 时域、截止、罚值、AP | 核验7200秒、1.5秒、11.5秒、1.50001秒尾窗和各AP300Mbps |
| 实际运行选择 | 每种子 `seed*_run_identity.json` 记录种子、时域、需求、分块、源码、二进制、指标单位 |

`audit-config` 导出有效参数，不生成另一套可编辑配置。旧 `micro_seconds=24` 不控制当前时域。配置漂移会失败；加载DLL前还核验成功构建回执、C++三文件、DLL/EXE，非标量Linux构建还核验BLAS依赖。

## 检查点与历史边界

当前完整状态保存规范包类名。旧研究路径只作薄转发，核心包不反向导入它们。旧状态须原提交恢复，不得改旧manifest或跳过校验。

跨迁移比较器只读可信本地状态，显式映射11个旧类名核对恢复值；正式恢复不使用该映射。没有把模型转换、从权重训练和精确恢复混为一谈。

当前测试在 `tests/native7200/`，固定输入及独立参考在 `tests/fixtures/native7200/`。历史报告保留原文，旧路径按归档索引和固定Git提交回查；大型历史数据不搬动。

## 验证边界

Windows构建、原候选回归、跨包迁移配对、同版本恢复和单GS评价均有实际证据，见[本轮交接](../research/PROJECT_CORE_CONSOLIDATION_20261212/AI_RESEARCH_REVIEW.md)。工程已可进入受控仿真环境研究。

原七类P9完整内部事件配对、正式双种子168/336GS和正式长训资源门槛仍独立验收。固定物理恢复用例通过不等于覆盖全部真实训练积压状态。
