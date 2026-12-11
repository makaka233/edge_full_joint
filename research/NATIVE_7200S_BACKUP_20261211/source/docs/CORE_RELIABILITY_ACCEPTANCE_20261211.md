# 仿真底层重构：可靠性阻断项处理与阶段验收实录

**阶段身份：工程候选，未通过最终发布验收。** 2026-12-11。本轮只修改**诊断事件导出、发布收据校验和官方验收运行调度**。冻结节点、链路、阶段物理输入、真实7200秒推进、KKT、截止、Reward、D/S/T神经网络及优化器语义均未修改。

## 一、已实际解决的工程问题

### 1. 4 GiB容器的双进程OOM风险

新入口 `bash scripts/run_official_acceptance.sh` 默认使用 `scripts/run_official_acceptance_sequential.py`。它对 cgroup **真实**内存配额进行检查，一次只启动一个正式20req/s进程。各训练块可在真实GS边界保存完整原生物理、用户计划、回放、优化器、D/T账本与RNG检查点。`--max-new-gs` 仅限定单次执行量，**绝不降低到达率或缩短每GS的7200秒物理窗口**。独立168 GS、336 GS前168 GS、恢复至336 GS必须分别完成，再由原 `verify_official.py` 配对检查。

在最终诊断源码下执行Seed13、正式20req/s的独立1 GS结束与串行两次调用（1+1 GS）测试：

- 单GS真实请求：159,338；真实超时：2；S更新1；E2E 353.8477625 ms；Reward −3.62616886；物理守恒误差约1.28e-11；真实时间7201.50001秒（最后的截止尾段）。
- 另一个全新168GS计划的连续物理前缀，首次执行第1 GS，再从完整 `gs00001` 检查点恢复第2 GS；累计 311,212 请求，2次S更新；检查点 `gs00002` 的源代码与二进制身份和当前最终源码一致，物理守恒误差约1.93e-11。
- 遇到修改了C++诊断代码的旧检查点，恢复程序明确拒绝并保留原证据（`Code/physical input changed since checkpoint`），**未绕过保护继续加载**。

这些是真实的正式短前缀，**不是168/336 GS的长时序完成收据**。当前脚本可以从暂停状态继续，但完整1008 GS的验证没有在本次4 GiB运行环境内完成，仍有最终性能和内存风险待检验。

### 2. 原Python P9与C++内部物理事件导出缺口

新诊断路径：

- 原Python P9：`scripts/p9_original_trace_hook.py`，只允许附着在原仓库的 `CancellablePeriodSimulator` 实例上；首先校验原`physics.py`、`cancellable.py` Git Blob SHA，导出独立可复验的原代码快照与provenance。
- C++：`accelerated/native_exact.cpp` 提供 `--trace /path --trace-manifest /path --trace-limit N`；正式Python `Runner.enable_event_trace` 暴露同一诊断接口，**因此学习型24维S也可记录**。
- 双方可记录 `kkt`（资源/剩余工作/分配速率）、`arrival`、`dispatch`、`stage_finish`、`timeout` 与 `layout`（完整28×32掩码）等统一JSONL事件。诊断关闭时不改变任何真实事件或费率。
- `scripts/compare_p9_tapes.py` 逐记录、逐字段比较源与新内核，显式拒绝丢事件、身份错误、非有限值、超出容差、顺序不连续。
- `scripts/acceptance_source_integrity.py` 与 `scripts/release_gate.py` **重新读取事件原文件，重新计算SHA并比较**，原Python必须附带真实源码SHA和可移植源码快照。手工写`PASS`的JSON或把两份C++结果当源P9会被拒绝。

已实际运行的新增诊断自检：使用原历史Python已保存的真实到达输入，C++两次完整事件记录产生3174条相同事件，且开启/关闭trace的请求结果二进制完全相同；另有学习型S事件导出与7200秒布局切换记录测试通过。**这些只证明诊断接口、C++自身确定性和无干扰性；原Python P9尚未在本次环境生成七类真实对称事件文件，不能写为源端完整PASS。**

### 3. 保留的旧物理同源证据

历史GitHub Actions原P9/V1 `V1-raw-physical-validation` 已有 **5场景、705,556请求、终态零差异** 的真实Python→C++对照；最大完成时间差约1.82e-12秒。原参考物理四个核心Git Blob在`16b6e944`与`733dbbc7`之间一致。这些终态证据被保留；不将其错误升级为内部事件级证据。

## 二、实际测试证据

- 65项自动测试在7组互斥pytest命令中全部通过；`acceptance/test_shards/*.log`、`acceptance/strict_suite_shards.json`保留可校验的每组SHA、测试项集合和覆盖计数。
- `accelerated/build_native.sh`可从源码重新编译原生共享库及命令行内核。
- `acceptance/release_gate_final_candidate.json`仍为`status=BLOCKED`，因为七类源端事件配对和正式168/336双种子全时序没有完成。
- 所有旧训练源码/物理输入/Reward参数与原交接保持冻结；新增C++变更仅为可选诊断事件日志；所有改动均保留文本源码和复现脚本。

## 三、绝不能越过的正式发布门槛

1. 让**真实原Python参考运行**和C++分别执行相同外生请求、同一合法部署、同一冻结S，生成 `normal_low`、`normal_high`、`legal_bad_overload`、`keep_redeploy`、`deadline_boundary`、`learned_S`、`full_state_resume` 七类真正的事件文件与源代码provenance。每类最少1000条事件，需覆盖7200秒边界。原源码类实例及真实源码SHA是必要条件。
2. 执行正式 `traffic-scale=1.0` 双种子168 GS及336 GS，并验证前168 GS物理前缀、跨168 GS恢复、在途资源状态、持续内存与时间性能，全部请求真实结算或超时。低流量诊断不能替代。
3. 源本体、场景配置、Reward、策略实现与现场证据合并后，`python scripts/release_gate.py --strict` 返回真正的 `PASS`。只有这时可创建`simulation-core-rebuild-verified`并标注“仿真底层重构阶段成果”。

**本轮没有创建上述GitHub verified分支，没有上传模型/优化器检查点，没有改变下一阶段仿真配置或算法。**

## 四、立即可执行的命令（不会伪造完成）

```bash
python -m pip install -r requirements-test.txt
bash run.sh prepare
# CPU/内存充足时可一次执行完整测试；资源受限环境见shard日志/脚本。
bash run.sh check

# 4GiB单进程串行正式验收，自动分GS保存检查点、从上次状态续跑：
bash scripts/run_official_acceptance.sh

# 仅做一个真实GS的可恢复执行，不是正式验收完成：
bash scripts/run_official_acceptance.sh --max-new-gs 1

# 必须收齐原Python P9七类真实事件收据及正式长训，门槛才可能通过：
python scripts/release_gate.py --unit-log acceptance/strict_unit_tests_official.log --strict
```

请在原Python P9源码仓库中对原`CancellablePeriodSimulator`附着`trace_original_p9(...)`；在本工程的C++ `Runner`或CLI上开启相同的诊断记录；输入的真实request/action/layout tape与共同manifest要按`docs/P9_REFERENCE_EXPORT_CONTRACT.md`配对。原Python参考代码和冻结配置必须来自已核对的Git SHA，不允许在对照时偷偷修改物理算法。
