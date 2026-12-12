# 7200 秒 C++ 仿真底层交接｜2026-12-12

**接手起点为 `simulation-core-rebuild-verified` 的 `7628556a6660a6668c0272f991610b5229bdc480`。** 本次依研究负责人要求停止环境 B 路线，恢复通过工程验收的源码。交接分支 `research/native7200-core-handoff-20261212` 以该提交为直接父提交，只附本文和复核记录。继续研究请从上述固定 SHA 派生独立分支。EXP116 历史研究基准另行保留。

## 接手先看

- [正式验收报告、原始 Reward 和 E2E 图、性能与复跑命令](../NATIVE7200_FORMAL_20261212/AI_RESEARCH_REVIEW.md) · [原始协议](../NATIVE7200_FORMAL_20261212/PROTOCOL.md) · [严格回执 PASS](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/gate_1797050890387337000.json)
- [入口](../../scripts/native_7200s.py) · [架构](../../docs/CURRENT_ARCHITECTURE.md) · [Windows 构建与恢复](../../docs/WINDOWS.md) · [配置契约](../../configs/native7200/contract.json) · [物理输入](../../configs/native7200/physical_inputs.json) · [C++ 事件内核](../../edge_joint/native7200/native/native_exact.cpp)
- 本机在 Windows PowerShell 中进入 `C:\Users\1\Desktop\edge_full_joint`。新机器采用完整 Git 历史，原 P9 对照需读取历史 Git 对象。正式运行使用 Python 3.11.7、NumPy 2.4.6、Torch 2.11.0+cpu，构建用便携 Zig 0.13.0。复核公开记录无需模型或重新编译。保留 Python 断言。

```powershell
git rev-parse HEAD
git diff --exit-code 7628556a6660a6668c0272f991610b5229bdc480 -- configs edge_d edge_s edge_joint scripts tests README.md
python -B -m scripts.native_7200s audit-config
python -B -m research.NATIVE7200_FORMAL_20261212.audit --stamp 1797050890387337000
```

最后两条分别核对静态配置与历史证据。入口的旧静态标记 `UNVERIFIED_BACKUP_BLOCKED` 保留用于身份兼容。验收范围以原始回执及对应文件哈希为准。

## 工程成果与边界

原物理执行提交 `394b3897c1e198022c6e315aaffebd3a87b489e3`。1 GS 连续推进 7200 秒，24 次 300 秒调用共享物理状态。末尾另推进 1.50001 秒结算，保留真实背景到达。每 8 期保存。原验收通过 216 项测试和七类 Python P9/C++ 对照，覆盖 5,739 个请求、122,693 条配对记录。两种子分别运行独立 168 GS 和第 168 期跨进程恢复的 336 GS。

| 种子 | GS | 主窗请求 | 超时 | 请求加权惩罚 E2E（ms） |
|---|---:|---:|---:|---:|
|13|168|31,637,418|3,334|375.924|
|13|336|50,415,444|3,349|356.937|
|14|168|26,417,176|284|334.332|
|14|336|51,541,254|1,150|352.210|

两个种子尾窗前的物理状态分别一致。种子 14 的独立尾窗维持布局，连续轨迹下一期重新部署，导致第 168 行惩罚 E2E 相差约 0.002 ms。保留差异及全部超时。原机串行主窗约 3.80 秒/GS，当时并行资源预检未通过。此结果不证明联合训练收敛、动态部署优于静态部署、跨平台一致性或 336 GS 以上的稳定性。

## 本次恢复核验

复核时 HEAD 为 `7628556a6660a6668c0272f991610b5229bdc480`，新增物理 GS 为 0。未重跑长程、改参数或训练模型。已执行以下命令，配置及构建文件核查通过，本机检查点和事件、账本复核所得 JSON 与原 audit_local.json 逐字段一致。[本次配置报告](../../runs/results/NATIVE7200_CORE_HANDOFF_20261212/config.json) · [本次复核记录](../../runs/results/NATIVE7200_CORE_HANDOFF_20261212/audit_local.json)

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/NATIVE7200_FINAL_PERF_20261212/tile_build audit-config
python -B -m research.NATIVE7200_FORMAL_20261212.audit --stamp 1797050890387337000 --local
```

本机原构建在 `runs/results/NATIVE7200_FINAL_PERF_20261212/tile_build/`，fast_exact.dll 的 SHA256 为 `826ba503cbf4da8d3cfc3d3e9e87dd74b9f74627016788f1c7b6f1f614eeaceb`。检查点在 `runs/results/NATIVE7200_FORMAL_20261212/<seed>/formal<GS>_seed13_14/seed<seed>_checkpoints/`。二进制及模型仅留本机。切换前后 48 份旧实验跟踪改动的合并差异摘要相同，1,271 个非忽略未跟踪文件的路径清单相同。未逐一校验未跟踪文件内容。旧日志勿随新研究提交。

## 给下一位研究员

后续探索保留在 [环境 B 归档](https://github.com/makaka233/edge_full_joint/tree/3bee5b34b9a32893ec476f92019a4cb2997999cf)。[连续性与布局排序](https://github.com/makaka233/edge_full_joint/blob/3bee5b34b9a32893ec476f92019a4cb2997999cf/research/NATIVE7200_ENV_B_CONTINUITY_20261212/AI_RESEARCH_REVIEW.md)、[阶段间传输](https://github.com/makaka233/edge_full_joint/blob/3bee5b34b9a32893ec476f92019a4cb2997999cf/research/NATIVE7200_ENV_B_TRANSFER_20261212/AI_RESEARCH_REVIEW.md)、[同状态换位](https://github.com/makaka233/edge_full_joint/blob/3bee5b34b9a32893ec476f92019a4cb2997999cf/research/NATIVE7200_ENV_B_FORK_20261212/AI_RESEARCH_REVIEW.md)仅作历史线索。该候选中共址布局在三种静态布局的 72 个配对窗口中领先 69 次。阶段间传输平均 5.666 ms，其中争用增量约 0.034 ms。这些数字属于环境 B，不能移作当前验收版的测量值。此前讨论中“18 条中 14 条不超过 1 Mbit”有误，按归档配置实为 15 条。

研究问题仍是动态调整能否在真实开销下持续超过强静态布局，以及 D、S、T 各自贡献多少。负责人倾向通用异构网络、固定硬件、分层局部网状连接、保留现有逐跳传输与 KKT。曾讨论 32 节点、4 个宏观区域和 8 个局部区域，均作为设计意向。讨论中的示例带宽、服务量和拓扑没有定版，未写入本基线。

如后续恢复研究，先从可追溯的网络工程设计、业务负载和测量资料确定参数范围，说明出处、单位、适用条件和敏感性。由研究员负责数值判断。优先在相同外生请求、冻结同一调度器和真实队列下，分别验证布局差异与切换后的持续净收益，保留不利结果。修改物理输入后需重新验证。此次交接到此结束，未授权新增长训。
