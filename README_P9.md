# P9：先验证底层物理架构，之后讨论仿真设计

- 本轮只包含物理/学习接口正确性、跨周期状态保存、回归测试，不优化D/S/T算法，不改模型参数与外生需求分布。
- 验收门槛、实际测试和未完成内容见 [`P9_PHYSICAL_ACCEPTANCE_REPORT.md`](P9_PHYSICAL_ACCEPTANCE_REPORT.md)。
- 依托已有P0–P8代码；所有P9源码和测试在独立分支，不覆盖历史成果。
- P4真实全事件推进仍是物理真值，P5短片段近似 `training_authorized=False`。

一键测试见新增 `.github/workflows/p9-physical-acceptance.yml`。若未获取真实CI回执，不得标注通过。
