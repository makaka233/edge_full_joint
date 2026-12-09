# R0：可信基准审计

研究起点：`46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`。独立分支 `research/env-rebuild-audit-46676`，工作目录为主仓库 `runs/results/ENV_REBUILD_AUDIT/source`。历史模型和账本来自主仓库，只读；未合并 P30–P35。研究修改仅在本目录的诊断程序中。精确研究提交见 Git 历史和总交接。

## 验收结论

通过“能够解释曲线身份并明确缺失”的阶段验收；**不是历史逐请求完整复现**。五种子前 704 GS 共 3,520 个已结算窗口全部恢复，涉及 1,718,630 次请求计分。35 个指定检查点文件均与封存身份校验一致。原提交测试为 **88 passed**，日志在共享结果目录 `baseline_tests.log`。本提交不能沿用另一版本“113通过、1失败”的结果。

原始 Reward 核算误差小于 1e-8。新配对冻结试验 8 次×16窗口=128窗口，64,982次请求；另有一次8窗口、4,588请求的运行入口试验。两种子重复运行均逐请求记录、逐窗口外生指纹、汇总指标完全相同，网络哈希前后不变。新 Reward 核算阈值1e-9；原物理引擎保留资源守恒/容量检查。命令及复现见下文。

## 实际生效的机制

`matched_service.world` 调用 EXP112 用户生命周期和 EXP114 资源适配；不是仅凭 JSON 推断。动态实例配置完整列于 effective_config.json。32节点、52链路、28阶段；CPU总量366.9185126748571 CU/s。24秒物理窗口代表7200秒宏观时间，原8秒尾窗结算；已派发请求跨部署继续执行。费用与时延单位见动态配置及 `exp088_run.step`：`R=-(10×窗口平均惩罚E2E秒+holding+switch)`，holding系数0.08，switch系数0.04，撤销0.25，归一周期2小时。首期部署成本单列于新评价 initial，total包含它。

必须纠正版本混淆：本次 COLD_START 使用 **OutcomeScheduler** 的同状态物理干预回归，不是原生 Masked DDQN 的学习路径。每个 D/S 物理GS伴随4个2秒干预cohort、每cohort抽3状态、5替代动作，S更新8次。D每8GS真实终止回合更新；还有原分支的部署方向性物理校准。T连续168周期，8周期触发更新。配置中的通用Replay参数不能当作实际S学习证据。

`adaptive_training.request_metrics`的drops字段在此实现固定为0，表示没有另行记录丢弃，不证明没有请求失败。必须同时看截止截尾、实际完成和终态积压；超过期限的任务并不因此从物理队列中消失。

0–64全局GS是独立D/S回合；65–96是T连续轨迹的前32周期（shadow强制重部署）；此后T连续轨迹每执行8周期，与一条新独立D/S八周期回合交替。0–32还处于冷启动先验退出及探测准备变化附近。704全局GS对应D/S主轨迹368窗口及T轨迹336窗口，不包括所有额外物理干预预算。704检查点原生日志为D46、S2944、T550更新；这些计数不等于全部方向性优化器调用次数。

## 跳变：已解释与未解释

3,520行相邻全局GS中有415个跨物理轨迹边界。约32、48、64处均涉及独立回合/需求或训练阶段边界。例：种子13 GS32→33为−4.5928→−3.4584，请求622→436，两个独立D/S回合；GS104→105从T第40周期切换至另一条D/S回合，请求352→261，Reward −2.8438→−3.8428；GS112→113又返回T第41周期。**不能解释为同一物理队列突然改善或退化**。详见逐点 reward_jump_attribution.csv 和 trajectory_manifest.csv。

`D_LEARNED/report.training_windows` 的全局GS轴是训练调度顺序，不是一个连续环境的时间。原 stopped 绘图将这些数据画在同一轴，统计值可真实但连线的物理连续解释不成立。本次原始图按轨迹断开，不平滑、不去除负峰。

原提交 status.json 为 running；本地另有 stopped_by_user 记录及更晚账本/2384检查点。两者分别保留哈希和状态，不回写历史。原脚本的停止状态前置检查可以阻止原提交直接重画，但本次可从只读结算账本重建，不需要伪造状态。旧图片不能仅根据所在提交的running状态认定为该提交当时完整训练曲线。

尚不能分解跳变中各参数更新、冷启动退出、外生需求和尾窗的独立贡献。历史每GS P99、用户/区域服务需求、派发时S版本与更新数、CPU/链路队列均未完整保存，这些列留空。进一步从shadow_decisions和实际pairs记录补回350行T行为概率，其余3,170行未提供，未推测补齐。前160行（各种子前32GS）缺原始指纹和矩阵。终态积压仅230个D/S回合终止点可恢复，余3,290行留空，不能把中途边界队列当作终态。字段恢复率见 recovery.json。

## 固定策略物理对照

两种子704模型，同一注册需求20261219/test/201，16窗口；repeat逐请求完全一致。改变需求为202（原生decline），Reward变化分别+0.21999和+0.21176；保持同一需求、按固定物理代理对布局换位，分别+0.01667和+0.00828。对应逐项指标见 fixed_policy_controls.csv。这只是局部对照，不是全部历史方差分解；改变需求的试验固定的是策略规则，首期D的状态条件输出未强制为同一矩阵，不能把差值全称为纯需求效应。后续须用显式相同矩阵加强控制。

## 复现与证据

在独立源码根目录执行，H为原仓库绝对路径，R为H/runs/results/ENV_REBUILD_AUDIT：

```powershell
python -X utf8 -m scripts.prepare_joint_inputs
python -X utf8 -m pytest -q
python -X utf8 -m research.ENV_REBUILD_AUDIT.r0_audit --history $H --runtime "$R/R0_BASELINE"
python -X utf8 -m research.ENV_REBUILD_AUDIT.physical --tasks "$R/R0_BASELINE/registered_tasks.json" --history $H --output "$R/R0_BASELINE/physical"
python -X utf8 -m research.ENV_REBUILD_AUDIT.verify_r0
```

实际运行日志：共享结果根 r0_audit.log、r0_physical.log、R0_pilot.log、baseline_tests.log。每次物理运行保存task、receipt、periods、requests.jsonl.gz、observations、layout及完整失败文件（若有）。图在R0_BASELINE/figures。source_manifest.json记录原源码、依赖、模型和输入哈希。历史输入和大型权重保留原位，未覆盖。
