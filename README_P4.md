# P4 正式物理环境：有界记忆与带证书的局部快进

本包为 `edge_full_joint` 历史 `46676aa` 的独立可运行 P0–P4 无模型研究工程；**P4只作为可选研究入口，旧生产训练源码不修改**。需要 Python、NumPy、PyTorch、pytest。`orjson` 可选，用于更快压缩原始JSONL；没有它时使用标准json。

## 运行

在本目录：

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_physical_rebuild_production.py tests/test_physical_rebuild_macro_P1.py tests/test_physical_rebuild_P2.py tests/test_physical_rebuild_P3.py tests/test_physical_rebuild_P4.py
python -m research.PHYSICAL_REBUILD_P4.benchmark_168
python -m research.PHYSICAL_REBUILD_P4.benchmark_streamed --out /tmp/p4_stress20 --rps 20
```

必须从工程根目录使用`python -m pytest`或显式配置`PYTHONPATH`，避免直接`pytest`命令的导入路径差异。

## 如何打开P4

```python
from edge_d.world import make_world
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout, pick
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner

env = make_world(20261210, 0, 'holdout')
sim = StreamingFastPeriodSimulator(
    env, make_legal_layout(env), pick,
    1, 0, False, request_timeout_seconds=1.5
)
runner = BoundedMacroRunner(
    sim, archive_root='/tmp/p4_archives',
    scheduler_identity='frozen-pick', environment_identity='original32-28'
)
# 必须提供完整7200秒的固定外生到达清单，不得以24秒样本代替。
# runner.step_macro(arrivals, tape_complete=True)
# checkpoint = runner.checkpoint(external_fingerprint='input-identity')
```

恢复通过`BoundedMacroRunner.from_checkpoint(...)`，须在`archive_root`提供所有已提交归档，并提供匹配的需求状态和同一调度策略。归档的SHA256不匹配会拒绝恢复。

## 核心安全限制

- `p4_certified.certified_queue_suffix()`：仅重建满足严格无到达间隔证书的活动工作状态，不生成完整Reward。
- `p4_equivalence.ShadowActionAgreement`：同一真实基线轨迹中，若新D/S的每一次实际调度选择完全一致，可复用物理状态并重算持有/切换费。发现不同选择必须运行完整物理轨迹。
- `p4_error_gate.certified_outcome_interval()`：生成最坏情况统计量区间，不拥有未知下一状态，始终返回`reward_training_authorized=False`。
- P4完整7200秒结算 **尚未迁移到旧D/S/T正式训练接口**；不得直接启动5040GS×5种子正式训练。

结果和全部负证据见 `P4_RESEARCH_REPORT.md` 与 `research/PHYSICAL_REBUILD_P4/evidence/`。
