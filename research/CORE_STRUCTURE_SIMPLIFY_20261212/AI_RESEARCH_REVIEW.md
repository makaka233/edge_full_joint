# 核心结构精简交接：训练编排、检查点和账本

## 结论与版本

本轮完成当前原生候选的第一批核心职责拆分，并通过 Windows 上的重构前后配对及同版本恢复验证。**没有完成整个项目重构，也没有新增算法或学习效果结论。**

- 起点：`2917796c8a6f96a55c322791b6fc317a296611d1`，已直接核验 GitHub 恢复点。
- 独立分支：`research/core-structure-simplify-20261212`，沿用唯一项目主工作区。
- 实际源码提交：`b7cfba8e83e489a5c1dee070e2591e9669e6a262`，已推送并直接核验远端一致。发布回执见本目录 `PUBLICATION.json`；运行时实际文件与二进制 SHA 见结果中的 `source_identity.json`，运行提交关联见 `RUN_IDENTITY.json`。回执属于后续文档提交。
- 本轮结果：`runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/`。
- 当前候选完整验收仍为 `UNVERIFIED_BACKUP_BLOCKED`。EXP116 的历史正式身份不变。

## 核心结构变化

以下 `source/` 均指 `research/NATIVE_7200S_BACKUP_20261211/source/`。

| 文件 | 现在负责什么 | 保留的边界 |
|---|---|---|
| `source/accelerated/run_formal.py` | 初始化/恢复、D/T决策、物理推进、S更新、已结算期入账、D/T更新、需求推进与终态尾窗 | 原调用顺序、随机消费和更新频率不变；现有入口和导入名保留 |
| `source/accelerated/training_checkpoint.py` | 原子保存、完整状态恢复、文件与源码身份检查 | 四个提取函数与原函数AST完全相同；新模块加入源码哈希，不放宽恢复要求 |
| `source/accelerated/training_records.py` | 到达期费用/Reward、历史记录、两种CSV格式 | 从保存的当期布局对计费；同一函数供常规结算和最终尾窗结算使用；不推进仿真、不更新优化器 |
| `source/scripts/audit_config.py` | 标准库只读来源与精度核对 | 不生成替代配置、不加载DLL、不重算物理表 |
| `source/scripts/compare_refactor.py` | 两个已完成运行的跨重构行为核对 | 只读可信本地状态；允许的源码变化明确列出；不是跨版本恢复入口 |
| 根 `scripts/native_7200s.py` | 增加 `audit-config` 命令 | 默认stdout，报告输出限制在结果目录且拒绝覆盖；不导入Torch/native |

主循环挤在同一行的语句已拆开、参数已展开并添加时序注释。机械整理前后的整个模块AST一致。拆分使主程序职责减少，不以文件总数或行数下降作为精简指标；新增代码主要用于明确边界和验证。

未移动 `StrictS`、`StrictP8`、`FormalDemand`、`UserPlan` 及网络类，保持 pickle 模块身份。未改 C++、资源/费用公式、需求、观测、合法解码、Reward 或 D/S/T 学习规则。固定布局单 GS 的 D×S 评价没有被误改成含切换费的训练口径，仍不代表完整 T 评价。分段运行程序保持原样。

## 配置核对的实际结果

最终只读检查9项PASS，详见 [config_audit_final.json](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/config_audit_final.json)。

- `physical_inputs.json` 与 `scenario.hpp` 的32个CPU、28个WORK及28个INPUT按解析后的double精确一致；服务映射及所有路由与JSON拓扑的连接关系一致。没有独立证明最短路最优性。
- OUTPUT保留三处已知舍入差，精确核对差值，不通过宽容差掩盖变化，也没有统一重算表。
- 本候选实际周期7200秒、截止1.5秒、尾窗1.50001秒、32个AP各300Mbps。它不是EXP115的24秒代表窗/8秒尾窗/AP表；配置整理没有把旧版本值填回来。
- 长期需求JSON中的 `micro_seconds=24` 等四项元数据不被当前 `FormalDemand` 直接使用。
- RAM/SSD、费用、用户计划字段的来源被记录，但未因此声称这些内容获得了新的独立物理验收。源文件一致也不自动证明任意已编译DLL一致。

## 实际验证结果

**124项选定回归测试通过，26.56秒。** 覆盖入口/Windows资源边界、原P7/P8及需求、检查点、账本、配置核对和比较器完整性。不是候选完整物理测试集。另保留30个合成Reward表达式逐值相等核对及7个比较器负对照；它们均为零物理GS工程证据，不计入物理实验数量。

本轮物理预算按 [PROTOCOL.md](PROTOCOL.md) 执行：seed13，0.001流量，source-thinning，300秒分块调用；两条各2GS轨迹，合计 **4GS、638次请求执行（每条319请求）**，每条终态时间14401.50001秒。复用上一轮build_002，没有重新编译或安装依赖。

| 核对 | 结果 |
|---|---|
| 上一轮连续运行 vs 本轮连续运行 | 原始Reward CSV、工程CSV、初始/末期布局、用户计划逐字节一致 |
| 两个GS检查点的物理状态 | `physical.bin`逐字节一致；守恒与容量校验code=0 |
| 跨重构完整学习状态 | 网络、优化器、Target、Replay、需求、布局、随机状态的恢复值精确一致；优化器绑定一致 |
| 新版本连续 vs 每GS重启恢复 | 两种CSV及物理状态逐字节一致，完整学习状态精确一致 |
| 完整状态文件本身 | 第二期`learner.pt`可能有序列化字节差，逐对象比较恢复值，未将文件哈希不同直接视作学习差异 |
| 历史检查点直接交给新代码 | 在反序列化前明确拒载，旧文件哈希不变；没有修改manifest |

两个真实GS的Reward分别为 `-3.2028164245657575`、`-3.286775099645429`；惩罚E2E为 `311.54202453266583`、`318.2350890464925` ms；到达181和138，截尾均0；BOOTSTRAP后REDEPLOY，副本393→404。**这是降载行为配对，不是正式性能成绩。** 每条轨迹S实际更新2次，D/T均未到更新时点。保存边界活动请求和事件堆均0，尚不证明积压/在途状态恢复。

比较不采用浮点容差。跨重构仅明确排除源码身份变化、`learner.pt`序列化表示及运行耗时/机器RSS字段；所有物理和学习值必须精确一致。RSS在本机原程序中为-1（不可用），不是0内存。没有单独导出这4GS的逐请求到达指纹，不能把需求生成器/RNG状态、账本和物理状态一致扩写成已做完整逐请求日志审计。

原始证据：

- [tests_002.log](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/tests_002.log)、[结构审阅](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/structure_review.json)、[机械整理AST核对](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/run_formal_readability_parity.json)。
- [跨重构配对](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/refactor_comparison.json)、[同版本恢复配对](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/resume_comparison.json)、[旧检查点拒载](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/historical_resume_rejection.json)。
- [连续轨迹原始账本](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/continuous/seed13_raw.csv)、[恢复轨迹原始账本](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/resumed/seed13_raw.csv)。
- 实际启动命令 `physical_commands.json`、运行日志 `continuous.log` / `resumed.log` 及 `resumed/segment_logs/`；测试命令 `test_command.json`（重跑仅更换pytest临时目录）。

## 失败记录与已知问题

1. 配置负对照初次14通过、1失败：将十进制字面量换成了同一个double，未产生真实漂移。修正为相邻double；未改变物理源或放宽期望。`config_audit_tests.log`保留。
2. 汇总回归初次123通过、1失败：负对照文本替换依赖格式化前无空格写法。改为匹配尾窗数值后124通过；`tests_001.log`保留。
3. 独立审阅确认旧CSV比较helper可以接受两侧空/重复账本。本轮新增跨重构比较器因此先验证非空、完整GS、真实结算、汇总和检查点时钟；原helper没有被改写。负对照证据保留，不能将旧helper单独当成完整验收。
4. C++内部事件配对、正式负载、D/T真实物理更新、积压恢复仍未补齐。上一轮资源预检NOT_READY保持为历史实测，没有重新降低门槛或宣称正式长训就绪。

源码和文档的 `git diff --check` 通过；全量检查会提示原始失败日志中两处pytest输出尾空格。为保留原始失败证据未改写该日志。单独的早期检查点测试日志保留PowerShell原UTF-16编码，最终124项汇总日志为UTF-8可直接阅读。

## 历史保护及可复现性

修改前1474个已有工作区文件SHA已封存；结束时均未改变、无缺失。352个历史模型的大小/mtime不变（这是元数据检查，不冒称全量模型内容核验）。48个历史跟踪结果改动原样保留，不纳入本轮提交；未移动历史文件，既有归档索引不变。

新物理/学习文件仍在本轮`continuous/`、`resumed/`，14个模型/状态/布局文件的路径、大小和SHA见 [model_state_manifest.json](../../runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/model_state_manifest.json)。二进制、模型、编译器和pytest临时副本不上传；源码、测试、报告和小型原始证据发布至独立分支。旧完整检查点仍需原创建提交恢复。

只读来源核对（不需要DLL）：

```powershell
python -B -m scripts.native_7200s audit-config
```

已存在证据的零GS复核（比较器读取可信本地Torch状态）：

```powershell
python -B -X utf8 research/NATIVE_7200S_BACKUP_20261211/source/scripts/compare_resume.py runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/continuous runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/resumed --seed 13 --checkpoints
python -B -X utf8 research/NATIVE_7200S_BACKUP_20261211/source/scripts/compare_refactor.py runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/continuous runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/continuous --seed 13 --output runs/results/CORE_STRUCTURE_SIMPLIFY_20261212/refactor_recheck.json
```

重新执行物理配对时，使用 `physical_commands.json` 的参数并换成新结果目录，不能覆盖本轮产物。[Windows说明](../../docs/WINDOWS.md)提供同样的可复制命令。

## 下一批工作

本轮只是核心结构精简的第一批。下一批优先建立C++事件推进、资源分配、序列化的独立回归边界，再考虑拆分内核。把活动源码迁出研究目录需要单独解决配置路径、pickle模块名、二进制默认路径及严格源码身份，不能靠复制一整套工程或放宽检查点保护实现。配置尚未统一成单一生成源，必须先完整覆盖精度和消费者；本轮提供的是可检查的来源清单。

因此现在可以继续受控工程重构；尚不能据此开展已验收的正式长训，更不能宣称部署/时机学习问题已解决。
