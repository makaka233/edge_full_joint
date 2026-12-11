# 完整7200秒 C++仿真底层与 D/S/T 接入工程（2026-12-11）

> 交付定位：可编译、可运行、已在正式负载取得10GS逐字节原始Reward回归的自包含无模型工程。
> **正式发布验收仍未完成**：正式20req/s双种子168/336GS与七类原Python P9逐事件源对照的发布门槛仍为BLOCKED。
> **研究阶段界限**：这里只重构/加速物理与训练接口，不声称D/S/T训练收敛，也未重新调整服务需求/物理参数。

## 直接运行（Linux/WSL）

```bash
python -m pip install -r requirements-test.txt
bash run.sh prepare
bash run.sh check

# 严格沿用原源代码逐请求随机路径；没有24秒代表窗口
bash run.sh train-safe --seeds 13 --steps 10 --restart-every 1 \
    --arrival-mode source-thinning --advance-chunk-seconds 300 \
    --traffic-scale 1.0 --output results/seed13_fresh10

# 正式双种子168GS/336GS：安全顺序，要求可用内存与足量执行预算
bash scripts/run_official_acceptance.sh --batch-gs 1
# 完成后release gate仍要求独立原P9七类逐事件源证据
python scripts/release_gate.py --strict
```

`--advance-chunk-seconds 300`表示一个GS内按300秒分段调用**同一个连续真实物理内核**24次。总物理时间仍为7200秒，事件堆/队列/网络/截止时间不重置；它不是24秒代表窗或流体近似。0为一次调用7200秒。`train-safe`只在GS的原子检查点边界重启进程，完整保留需求与S/D/T网络/优化器/随机流/待结算任务。所有结果有独立日志/明确身份。

泊松加速可选 `--arrival-mode poisson-batched`。它在本次登记的**周期内恒定率过程**下分布精确，但请求随机流与原顺序生成器不同，不可在历史同请求对照中混用。**默认source-thinning** 保留原源请求位级等价性。

文件结构：`accelerated/` C++内核及Python适配、`scripts/restartable_train.py` 可恢复正式入口、`tests/` 源码与事件/训练语义校验、`configs/` 冻结输入、`evidence/` 真实记录、`REBUILD_VALIDATION_REPORT.md` 最终结论、`MANIFEST_SHA256.json` 完整性清单。

历史提交身份注意：这份较成熟的7200秒P9/P7/P8自包含工程对应原参考提交 `733dbbc77d8e392e33808456efd1ed0297ab64df`，**不是**交接中更早的 `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c` 物理语义原样复制。不得跨版本直接比较性能均值。正式源P9请求档案/代码哈希验证另见 `docs/`。

---

> **2026-12-11 新候选最终复验**：已独立运行 **55 passed**；原Python P9/V1归档共705,556条真实请求跨5组场景终态配对0差异；同一物理核心源码4个Git Blob跨历史参考提交一致；容器可用内存仅4GiB，正式20req/s双种子168/336GS及七类逐事件配对仍**未通过/未完成**，release gate为`BLOCKED`；未创建verified GitHub分支。

> **2026-12-11 P9真实源物理配对补证（本轮新增）**：原Python P9/V1历史Actions真实档案与C++实测5组共705,556条已结算请求、0差异；修复原生诊断CLI在7200秒重部署边界的事件时钟回退；修复正式验收预检忽略cgroup实际4GiB内存上限的问题。详见 `docs/P9_ARCHIVED_PYTHON_REFERENCE_PARITY.md` 与 `docs/REMAINING_ACCEPTANCE_AFTER_SOURCE_PARITY.md`。严格七类事件级配对和正式双种子168/336GS仍未完成；严禁发布为verified，严禁把本轮结果冒称完整收敛。

# 协同边缘计算 D/S/T —— 336 GS 连续训练与严格一致性工程候选

**身份：尚未通过正式长时序验收的无模型候选工程；不是已验收的 GitHub 阶段成果，不代表 D/S/T 学习收敛。**

此包以 2026-12-11 `EDGE_JOINT` 源码交接为基础，保留冻结的 32 节点/28 阶段/原物理资源、真实7200秒逐事件请求、CPU及有线带宽平方根KKT、1.5秒截止、真实Reward、P7/P8学习语义。仅针对**正式需求迁移、一致性验证、336 GS连续训练时域和物理状态序列化**修复工程入口。交接版本不含模型、检查点或大规模原始请求对象。

## 环境与入口

Linux/WSL；Python3.12+；C++17 编译器；请先在隔离路径执行：

```bash
python -m pip install -r requirements-test.txt
# Linux/WSL additionally needs git + g++ (C++17)
bash run.sh prepare
bash run.sh check
# 49项语义/物理/源码直比与对照工具测试，需全部通过。
```

所有真实GS长度为7200秒。正式负载为默认 `--traffic-scale 1.0`。任何小于1的值是**明确降速的工程诊断**，其Reward/E2E不能作为正式学习或收敛证据。

```bash
# 正式20req/s 双种子2GS物理回归
bash run.sh train --seeds 13 14 --steps 2 --traffic-scale 1.0 \
    --checkpoint-every 2 --output results/check_formal_2gs

# 仅检查跨336 GS连续时钟，极低流量！0.01%正式负载
bash run.sh train --seeds 13 14 --steps 336 --traffic-scale 0.0001 \
    --checkpoint-every 168 --output results/check_diagnostic336

# 在源代码+二进制完全相同情况下，从第168GS恢复至336GS
bash run.sh train --seeds 13 --steps 336 --stop-after 168 \
    --traffic-scale 0.0001 --checkpoint-every 168 \
    --output results/check_diagnostic336_resume
bash run.sh resume --seeds 13 --steps 336 --traffic-scale 0.0001 \
    --checkpoint-every 168 \
    --resume results/check_diagnostic336_resume/seed13_checkpoints/gs00168 \
    --output results/check_diagnostic336_resume
python scripts/compare_resume.py \
    results/check_diagnostic336 results/check_diagnostic336_resume --seed 13

# 仅在源配对、内存、运行性能和中断恢复等P0项通过后，
# 用充足资源在专用机器执行真实20req/s双种子正式168/336 GS：
bash scripts/run_official_acceptance_parallel.sh
```

`run_official_acceptance_parallel.sh` 会执行正式双种子各168 GS、真正连续的双种子336 GS（168GS暂停后恢复），并调用 `scripts/verify_official.py`。**本次交付尚未执行完毕这些正式长时序任务。**脚本拒绝覆盖已有结果。168 GS独立运行在最后1.5秒会结算末GS真实截止尾巴，336 GS连续运行则进入下一实际GS；因此对照时GS167的最终Reward不能机械逐字节比较，应优先比较GS0–166、预尾部GS168的物理检查点及工程状态。

## 文件说明与数据诚实性

- `accelerated/native_exact.cpp`：真实7200秒C++物理内核及规范化结构体检查点字段字节，不改状态推进公式；依赖环境编译生成`.so`。
- `accelerated/formal_userplan.py`：336 GS时扩展正式UserPlan至350 GS（保持前182 GS不变），短训练仍沿用182 GS原计划。
- `accelerated/formal_demand.py`：修复源`regime=True`模式日周期重复调制；已完成Seed13/14、336GS全时域宏观源状态与分段真实请求抽样对照；全请求逐条同源对照仍未完成。
- `accelerated/run_formal.py`：支持336GS连续物理时域、完整持久化和单独工程诊断CSV。
- `tests/`：49项工程+数值公式+原P7/P8源码直接单步梯度/Adam/目标网络对照及长期源需求对照。
- `scripts/`：官方正式负载验收、检查点/CSV对照、原始曲线绘图脚本。
- `evidence/`：正式2GS双种子、正式10GS单种子、极低流量336GS双种子、恢复比对、少量原始日志/图。含负面结论与限制；没有任何学得很好的模型断言。
- `docs/`：原交接文档、原训练迁移报告及本阶段验收进展报告，区分原始报告与本轮新验证。

原参考源码Git commit `733dbbc77d8e392e33808456efd1ed0297ab64df`。这一候选**未创建或上传任何GitHub分支**。后续仅在源实现严格一致性和正式高负载168/336 GS双种子完整验收通过后，才允许创建 `simulation-core-rebuild-verified` 阶段分支；不覆盖历史模型/分支。

正式20req/s的Seed13/14现都完成了各40个连续GS作为336GS计划前缀，S40/D4/T1的更新路径均真实执行；两组最后一个到达GS的Reward必须保持待结算。原始Reward与真实超时详见`evidence/formal40_seed{13,14}_partial/`，**不是收敛结果，更不能代替168/336GS全程验收**。

查看 `VALIDATION_PROGRESS.md` 与 `EVIDENCE_SHA256.json` 了解验收范围和证据SHA。

## 2026-12-11 严格同源补证版（独立工程候选，仍未通过最终验收）

本轮新增了**原P7/P8/正式UserPlan/长期需求的Git SHA验证源码直比测试**与C++原生坏部署/边界恢复测试；以及正式双种子168/336GS验收脚本、原Python-P9物理事件比较器、实测环境资源审计和**明确阻止过早发布**的`release_gate.py`。原来的物理、Reward、模型架构和算法参数未作改动。

```bash
bash run.sh prepare
bash run.sh check
python scripts/preflight_official.py --output acceptance/preflight_official.json
python scripts/release_gate.py --output acceptance/release_gate.json
# 足够硬件+原P9逐事件源对照都通过后，执行正式验收：
bash scripts/run_official_acceptance_parallel.sh
```

目前`release_gate`必须是**BLOCKED**：完整20请求/秒双种子168/336GS尚未执行，原Python P9在本候选下的七类独立物理状态配对原始trace尚缺。只有它输出PASS才可标记`simulation-core-rebuild-verified`，不能将目前源码包的通过单元测试理解为正式验收或D/T收敛。技术细节见`docs/REMAINING_ACCEPTANCE_REPORT.md`。

## 2026-12-11 仿真底层可靠性补证入口（尚未正式通过）

本轮将源P9对称事件诊断、可验证的源代码provenance、C++学到的S策略事件导出与4GiB串行验收恢复入口加入候选，完整现状见 `docs/CORE_RELIABILITY_ACCEPTANCE_20261211.md`。

默认正式验收脚本已改为**单进程串行** `bash scripts/run_official_acceptance.sh`；`bash scripts/run_official_acceptance_parallel.sh`仅可在单独专用充足内存的机器上显式执行。两种模式都保持正式请求速率20req/s、7200秒/GS、原始Reward与真实失败不变。

**不要在尚未取得七类P9真实源物理事件和20req/s双种子168/336 GS完成记录时标记`simulation-core-rebuild-verified`。** `release_gate.py --strict` 在此状态下必须失败。
