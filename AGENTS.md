# 项目任务开始前必读

本项目每项新任务按下列顺序执行。新会话、上下文恢复和交接后也要主动核对，不以用户再次提醒为前提。

1. **先复述，再等确认。** 用自己的话向用户说明真正要解决的问题、本次范围与授权、交付成果、验收标准、不可修改项和仍有歧义之处。只问影响决策的关键问题，已确认的答案直接带入。确认前仅做理解需求和核对已有指令所需的只读工作，不开展实质研究、编辑、编程、试验、训练或发布。用户已明确确认同一范围时沿用确认。沉默不算确认。若目标、验收口径或授权范围发生实质变化，先整理变化并等待确认，再开展受影响的工作。
2. **主动读取专项检查。** 涉及协同边缘仿真、Agent-D/S/T、研究设计、审查、实现、训练、评价、交接或用户纠错时，先打开 [edge-research-review](.agents/skills/edge-research-review/SKILL.md) 并执行适用检查。即使未自动发现技能，也要按路径读取。以[研究与设计规范](research/SIMULATION_RESEARCH_AND_DESIGN_SPEC.md)和用户最新确认作为依据。缺失时核对实际位置并说明未能核验的部分，不得假称已执行。
3. **执行前、变更后、交付前重复核验。** 开始前识别适用的历史问题和失败条件。执行中主动纠正根因，重新核算受影响的整条关系。交付前依次核对需求与禁令、数学与物理一致性、强对照与独立审稿反例。记录证据、未通过和未核验项，按授权范围区分理论推导、机制检查与实证验收。
4. **每次用户纠错都要防复发。** 分析错误和漏检根因，更新或新增专项技能中的可复用检查。能够机械判定的物理行为优先转为回归测试，配置与静态约束转为 Lint 规则，研究判断保留为带证据要求的审查项。无代码或运行授权时只记录检查规范和待实施状态。后续相关任务主动执行适用检查，不能把文档条目当作自动化已通过。

## 已确认的研究边界

- 可整体放弃旧候选设计。只继承用户确认的规范、核实过的现实依据与适用的数学结论。旧参数、规划规律和历史样例没有默认约束力。
- 保留完整物理可行部署、充分逐阶段调度、自主重部署和连续资源优化。要求在稳定承载后仍有可学习、可迁移的高维联合收益。理论阶段尽量严格证明，须明示适用条件、证明缺口和待实证结论。
- 高维收益覆盖按全请求收益分布与集中程度综合判断，保留负收益和极端失败。禁止将诊断分位数、覆盖比例或示例阈值升格为新的硬性验收指标。
- 强对照可使用全部合法物理信息、充分调度、图匹配、多资源优化、局部交换与等预算组合搜索。主动纳入新发现的强规律。对照独立设计，禁止直接复用本方案训练策略或部署答案。

专项检查编号见技能正文。R001–R003 涵盖数据尺度、联动时延与规划泄露，R004–R006 涵盖请求权重、强调度与证明范围，R007–R010 涵盖方案否决、试验价值、计算可行性与交付完整性。新增纠错继续使用稳定编号。

# Experiment layout and versioning

- Use the project's existing main program and a single established source checkout for every round. Keep code changes in the existing source modules. Use Git branches and commits to identify versions.
- Put the single-file handoff for each round at `research/<EXPERIMENT_ID>/AI_RESEARCH_REVIEW.md`, for example `research/EXP019/AI_RESEARCH_REVIEW.md`. Keep that round's protocol and reproduction notes in the same research folder.
- Write run results and intermediate files beneath the project's shared `runs/results/<EXPERIMENT_ID>/` directory. This includes logs, checkpoints, smoke evidence, evaluation outputs and figures. Distinguish seeds and reruns by filename within that directory.
- Publish researched code, configuration, scripts, documentation and handoff changes to GitHub with the round identifier. Record the commit SHA with the run and in the handoff. Keep raw run files in the designated results directory and link to the evidence from the handoff.
- Run experiments from the main project root. New rounds use the same source checkout and directory layout.
- Before reorganizing old files, inventory their Git status and find code, test and documentation references. Verify a remote recovery point first, keep required regression inputs in `tests/fixtures/`, and record legacy moves in the existing archive index.

## Agent-D research continuity

- For the independent Agent-D study, start with [open work](research/AGENTD_BACKLOG.md), the latest entries in the [execution log](research/AGENTD_EXECUTION_LOG.md), and the linked round handoff. Earlier plans and unchecked items in `toodo.md` belong to their original rounds.
- Design Agent-D independently from the current physical requirements. Keep retired implementations, old results, checkpoints and archived run settings out of new design and training. Physical fixtures are for simulator regression only.
- Record material decisions, reversals, work performed and evidence in the log. Keep the same task IDs in the backlog, update the next discussion point at handoff, and distinguish proposals, mechanism checks and actual training from scratch.
