# P5：新部署与新调度策略的物理探针式快速宏观估计（研究版）

**用途：** 在历史 `46676aa` 的真实28阶段物理核心及 P4 状态归档上，检验带经验误差审计的快速宏观近似。不得直接作为正式5040GS强化学习训练的环境。

## P5文件

- `edge_joint/physical_rebuild/p5_surrogate.py`：独立24秒事件样本、工作量优先覆盖、尾段两次预热、近1%失败P99风险拒绝、经验校准审计；永远 `training_authorized=False`。
- `research/P5_ADAPTIVE_MACRO.py`：对比新D合法部署、新S调度下的7200秒完整P4物理及快速估计，固定外生请求，保留所有原始对照。
- `tests/test_physical_rebuild_P5.py`：P5新增12项测试。
- `P5_RESEARCH_REPORT.md`：正负结果、物理限制与具体运行命令。
- `research/P5_EVIDENCE/`：实验 JSON 证据，明确区分不同轨迹。

## 一键检查

```bash
python -m pytest -q tests/test_physical_rebuild_production.py tests/test_physical_rebuild_macro_P1.py tests/test_physical_rebuild_P2.py tests/test_physical_rebuild_P3.py tests/test_physical_rebuild_P4.py tests/test_physical_rebuild_P5.py
```

## 新建方案的限制

高覆盖新 D/S 在一个20 req/s的7200秒案例中，近似加速20.6倍，平均E2E误差3.23ms，边界聚合剩余工作一致；但另一个5 req/s冻结策略真实P99约11.5s，快速P99约1.34s，被风险门控拒绝。**没有充分留出校准，更没有普适的后继状态误差上界**，P5正式训练入口保持禁用。正式P4完整推进仍是唯一绝对物理参考。
