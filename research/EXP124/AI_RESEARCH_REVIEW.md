# EXP124 研究交接

本轮完成新D、D/T统一价值与新S系统级学习的源码实现；物理训练和独立性能结论必须以运行证据为准。**尚不能宣布学习成功或解决全部优化问题。** 自动结果见运行结束后生成的 [AUTO_RESULTS.md](AUTO_RESULTS.md)，其完成状态与缺失列表优先于本文件的启动说明。

## 已实现和已证实

新分支 `research/exp124-core-joint-learning` 基于先行保存的EXP123成果 b1787e1097c14930c09705dc3cec87c8ca703748。EXP116/114原物理及旧生产学习入口无改动。开始前保护14641个文件、28,948,584,255字节，SHA清单在 `runs/results/EXP124/protected_before.json`；已核验EXP123的64项模型/恢复身份。准确执行提交及逐文件SHA在运行的 `execution_seal.json` 和每份checkpoint中。

源码：`edge_joint/core_deployment.py` 实际阶段—节点Gaussian Actor及原MILP；`edge_joint/core_value.py` 候选无关KEEP/V与候选相关REDEPLOY；`edge_joint/system_scheduler.py` 全局事件masked Actor–Critic；`scripts/exp124_train.py` 连续执行、原Reward因果发布、三模块更新、完整恢复；`exp124_run.py` 协议及硬预算；`exp124_diagnostics.py` 预登记同状态干预。全部是新路径，旧物理与旧Actor文件未覆盖。

细节见 [完整架构](ARCHITECTURE.md)、[D设计](D_DESIGN.md)、[S设计](S_DESIGN.md)、[协议](PROTOCOL.md)。A保留旧D/S作为控制；B实际使用新D；C实际使用新D与新S；三者同一新T价值结构。C没有继续以阶段耗时训练主目标。D的MILP不接受伪梯度；KEEP被拒绝候选仍保留策略信用。

## 负面证据与研究边界

[EXP123零GS取证](HISTORY_AUDIT.md)确认Seed11/J0首次严重下降在GS71，持续积压阈值在GS72，长期KEEP从GS73开始。当期GS71两组完整布局相同，却有明显不同的节点20任务分配与CPU积压；其历史状态不同，不能把这种差异全归S，也不能说T拒绝触发首次失稳。

新D零GS全局求解全部合法且可恢复指定历史布局，实测最长1.157秒。但初始化采样/均值矩阵Hamming达407–443，证明推理错位仍需物理验证。正式均值推理已登记，不可在测试后切换为更有利方式。

信用守恒、非零梯度和版本反馈仅是数学/工程验收。新D是否学会资源效率、T是否正确排序、S是否改善同伴请求，须看两种子原Reward、E2E及尾部风险。有限期强制HOLD分叉不是自主T无限期Q真值；S单个分歧干预也不是全局最优证据。若无独立收益，不自动增加训练。

## 实验与接手

计划3608GS、所有尝试硬上限3800GS。A/B/C两训练种子20320111/20320112，各336GS；固定验证种子20320211/12，独立测试20320311/12。预登记烟测、验证、测试及诊断详情见机器协议。每个真实168GS世界独立画线，逐原始GS不平滑、不删负峰。

全部模型、last/best、原始请求账本、阶段事件、信用与图保留于 `runs/results/EXP124/`。`last`只覆盖本轮同一身份；GS checkpoint不可覆盖；best只用固定验证，测试使用最终GS336。最终模型SHA由自动汇总写入manifest。

一键启动：`powershell -File scripts/exp124_control.ps1 -Mode main`；烟测用 `-Mode smoke`，然后 `python -B -m scripts.exp124_smoke_gate`。暂停用 `-Mode pause`，训练在可恢复边界停止；评价允许当前有限任务结束，不伪造中间恢复。继续用 `-Mode resume`。汇总用 `-Mode report`。若失败发生于未提交GS，自动恢复会拒绝重复收费工作；先保存失败证据并审核修复，不能直接清计数或换种子。

训练启动后只确认正常一次，不长期人工轮询。独立完成处理器等待launcher退出一次，再生成原始图、配对差、保护复核与自动结果；失败不重跑。接手者先查 `failures.jsonl`、`physical_budget.json`、`learning_analysis.json` 的complete/errors/missing、`protection_after.json`，再阅读逐种子结果。运行预计结束时间将在实际烟测速度可用后登记至 `launch_estimate.json`。
