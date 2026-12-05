# EXP123研究交接

更新时间：2026-12-05T15:26:46+08:00

**状态：已完成预登记有界实验；自动汇总完成，研究结论仍需人工复核。**

本轮保留EXP116/EXP114全部原物理及EXP115/EXP122历史成果。只新增独立连续训练、D/T图价值与审计路径；没有启动7056GS或八场景扫描。

完整数学、输入、网络、信用、偏差和未来D/S接口见[架构设计](ARCHITECTURE.md)，预算与种子见[协议](PROTOCOL.md)。
J0为独立价值编码器，J1共享编码器；D仍为92维原Actor，S仍为原阶段DDQN。闭环反馈已实现，但S目标尚未统一为系统Reward。896评分MILP接口只通过零GS合法性测试，未替换训练Actor。

执行提交：烟测及GS0为6be9db6d8c77e67f82212a55d16fffa009c33e18；正式训练及后续评价为dac111cbad7ba82fdf501ad89816afff9dc7968f。记录修订见[AUDIT_AMENDMENT_1.md](AUDIT_AMENDMENT_1.md)。

两组16GS烟测均通过，每组D/T各2、S128更新；KEEP候选参与D信用，后续动作使用新版本，完整状态恢复通过。正式训练前20项零GS测试通过。

本程序仅等待已存在的启动进程退出后汇总一次，不轮询训练、不重试失败、不追加物理预算。

实际物理预算：`{'attempted': 2028, 'completed': 2028, 'tail_attempted': 64, 'tail_completed': 64, 'D': 132, 'S': 8448, 'T': 132, 'jobs': {'smoke.J0.20310111': 16, 'smoke.J1.20310111': 16, 'eval.val.J0.20310111.gs0': 25, 'eval.val.J1.20310111.gs0': 25, 'eval.val.J0.20310112.gs0': 25, 'eval.val.J1.20310112.gs0': 25, 'train.J0.20310111': 256, 'eval.val.J0.20310111.gs128': 25, 'train.J1.20310111': 256, 'eval.val.J1.20310111.gs128': 25, 'train.J0.20310112': 256, 'eval.val.J0.20310112.gs128': 25, 'train.J1.20310112': 256, 'eval.val.J1.20310112.gs128': 25, 'eval.val.J0.20310111.gs256': 25, 'eval.val.J1.20310111.gs256': 25, 'eval.val.J0.20310112.gs256': 25, 'eval.val.J1.20310112.gs256': 25, 'eval.test.J0.20310111.gs256': 168, 'eval.test.J1.20310111.gs256': 168, 'eval.test.J0.20310112.gs256': 168, 'eval.test.J1.20310112.gs256': 168}, 'completed_jobs': {'smoke.J0.20310111': 16, 'smoke.J1.20310111': 16, 'eval.val.J0.20310111.gs0': 25, 'eval.val.J1.20310111.gs0': 25, 'eval.val.J0.20310112.gs0': 25, 'eval.val.J1.20310112.gs0': 25, 'train.J0.20310111': 256, 'eval.val.J0.20310111.gs128': 25, 'train.J1.20310111': 256, 'eval.val.J1.20310111.gs128': 25, 'train.J0.20310112': 256, 'eval.val.J0.20310112.gs128': 25, 'train.J1.20310112': 256, 'eval.val.J1.20310112.gs128': 25, 'eval.val.J0.20310111.gs256': 25, 'eval.val.J1.20310111.gs256': 25, 'eval.val.J0.20310112.gs256': 25, 'eval.val.J1.20310112.gs256': 25, 'eval.test.J0.20310111.gs256': 168, 'eval.test.J1.20310111.gs256': 168, 'eval.test.J0.20310112.gs256': 168, 'eval.test.J1.20310112.gs256': 168}}`。

## 固定验证趋势（24评分GS，另1普通结算GS）

|种子|组|训练GS|原Reward|完成E2E ms|惩罚E2E ms|P99 ms|费用|截尾|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|20310111|J0|0|-4.372844|438.690179|438.690179|871.155797|0.348243|0|
|20310111|J0|128|-5.081628|510.352671|510.352671|1244.986923|0.446745|0|
|20310111|J0|256|-4.452588|445.927581|445.927581|928.460664|0.445942|0|
|20310111|J1|0|-4.372844|438.690179|438.690179|871.155797|0.348243|0|
|20310111|J1|128|-4.878525|490.649874|490.649874|1232.605123|0.446934|0|
|20310111|J1|256|-4.424938|442.977179|442.977179|910.225854|0.447323|0|
|20310112|J0|0|-5.054429|523.050679|523.050679|1569.093606|0.239342|0|
|20310112|J0|128|-4.657569|463.984464|463.984464|1179.816443|0.558599|0|
|20310112|J0|256|-5.389773|538.718249|538.718249|1775.399584|0.646956|0|
|20310112|J1|0|-5.054429|523.050679|523.050679|1569.093606|0.239342|0|
|20310112|J1|128|-4.590178|459.607765|459.607765|1227.121539|0.516911|0|
|20310112|J1|256|-5.326960|531.972670|531.972670|1795.682047|0.699197|0|

## 最终168GS独立测试

|任务|原Reward|完成E2E ms|惩罚E2E ms|P99 ms|费用|截尾|
|---|---:|---:|---:|---:|---:|---:|
|eval.test.J0.20310111.gs256|-47.770034|16261.673038|5506.001866|40489.426143|2.815997|12060|
|eval.test.J1.20310111.gs256|-6.399042|642.035870|642.035870|2029.473166|2.845613|0|
|eval.test.J0.20310112.gs256|-5.198830|568.480313|568.480313|1470.148849|4.483790|0|
|eval.test.J1.20310112.gs256|-5.115422|559.125720|559.125720|1322.001133|4.806669|0|

## 实际学习与结论边界

- train.J0.20310111：`{'gs': 256, 'D': 32, 'D_candidates': 256, 'T': 32, 'T_decisions': 254, 'macro_samples': 256, 'T_independent_samples': 254, 'value_fitted_samples': 256, 'T_pending': 0, 'S': 2048, 'S_actions': 290029, 'S_completed': 290023, 'S_replay': 25000, 'S_version': 256}`。
- train.J1.20310111：`{'gs': 256, 'D': 32, 'D_candidates': 256, 'T': 32, 'T_decisions': 254, 'macro_samples': 256, 'T_independent_samples': 254, 'value_fitted_samples': 256, 'T_pending': 0, 'S': 2048, 'S_actions': 290029, 'S_completed': 290023, 'S_replay': 25000, 'S_version': 256}`。
- train.J0.20310112：`{'gs': 256, 'D': 32, 'D_candidates': 256, 'T': 32, 'T_decisions': 254, 'macro_samples': 256, 'T_independent_samples': 254, 'value_fitted_samples': 256, 'T_pending': 0, 'S': 2048, 'S_actions': 415752, 'S_completed': 415745, 'S_replay': 25000, 'S_version': 256}`。
- train.J1.20310112：`{'gs': 256, 'D': 32, 'D_candidates': 256, 'T': 32, 'T_decisions': 254, 'macro_samples': 256, 'T_independent_samples': 254, 'value_fitted_samples': 256, 'T_pending': 0, 'S': 2048, 'S_actions': 415750, 'S_completed': 415740, 'S_replay': 25000, 'S_version': 256}`。
- smoke.J0.20310111：`{'gs': 16, 'D': 2, 'D_candidates': 16, 'T': 2, 'T_decisions': 15, 'macro_samples': 16, 'T_independent_samples': 15, 'value_fitted_samples': 16, 'T_pending': 0, 'S': 128, 'S_actions': 35385, 'S_completed': 35362, 'S_replay': 25000, 'S_version': 16}`。
- smoke.J1.20310111：`{'gs': 16, 'D': 2, 'D_candidates': 16, 'T': 2, 'T_decisions': 15, 'macro_samples': 16, 'T_independent_samples': 15, 'value_fitted_samples': 16, 'T_pending': 0, 'S': 128, 'S_actions': 35385, 'S_completed': 35362, 'S_replay': 25000, 'S_version': 16}`。

需逐种子检查Reward/E2E是否共同改善，以及P99/截尾是否恶化，不能只看loss或平均费用。256GS不能证明最终收敛；不得自动晋级896维Actor或启动正式长训。J0/J1都没有对原EXP115作同预算架构消融，因此不能把所有变化都归因于共享编码器。
新驱动在真实168GS终点纳入原end_replay产生的失败经验；原阶段奖励未变，但终末经验准入与旧EXP115路径不同，两组共同采用此规则。
训练256GS为完整168GS世界加下一世界88GS，末期未结算Reward不补造；255个已评分训练点与最后未评分期明确区分。GS0/128/256固定验证不是168GS全轨迹学习趋势。独立测试只评价最终checkpoint，不选择模型。

## 图表、产物与复现

[全部原始图表](figures/INDEX.md)；[轻量分析](evidence/learning_analysis.json)；[本地产物与模型SHA索引](evidence/local_artifact_index.json)。完整原始日志、阶段行为、宏观前后图状态、Replay、模型和恢复状态保留在`runs/results/EXP123/`。

运行入口：`python -B -m scripts.exp123_run main`；暂停：`python -B -m scripts.exp123_run pause`；恢复：`python -B -m scripts.exp123_run resume`。已完成模型按SHA验证后跳过，失败不自动重跑。
只重建结果：`python -B -m scripts.exp123_report --require-complete`；保护：`python -B -m scripts.exp123_finalize protect`；打包：`python -B -m scripts.exp123_finalize bundle`。
下一位研究员先核对learning_analysis的complete/errors、protection_after及execution_seal身份，再评估本轮是否有跨种子的可信正面证据。自动汇总不能替代对负面结果的研究判断。
