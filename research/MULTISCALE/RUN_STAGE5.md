# Stage 5复现步骤（请在完整GitHub仓库中执行）

```bash
python -m scripts.prepare_joint_inputs
python -m pytest -q tests/test_real_native_optional.py tests/test_short_native_contract.py tests/test_stage5_audit.py tests/test_stage5_stress_contract.py

# 两种子正式EXP112/114 D/S优化器连通检查（T冻结）
python -m research.MULTISCALE.short_native_joint_corrected \
  --episodes 2 --seeds 20261113 20261117 --output runs/results/MULTISCALE_STEP5/corrected_ds.json

# 非空队列的原生KKT与聚合近似诊断（合成小场景、非正式训练物理）
python -m research.MULTISCALE.stress_native --out runs/results/MULTISCALE_STEP5/nonempty_stress.json \
  --seeds 13 17 --duration 24 --rate 12

# 原生74维T两种子短训的真正历史入口（非新的7200秒联训）
python -m research.DST_ZERO_FRONTIER.fleet --arm direct-matrix \
  --scheduler cold-outcome-ranker --windows 176 --seeds 20261113 20261117 \
  --jobs 2 --root runs/results/MULTISCALE_STAGE5_ORIGINAL74

python -m research.MULTISCALE.audit_original_74 \
  --root runs/results/MULTISCALE_STAGE5_ORIGINAL74 \
  --output runs/results/MULTISCALE_STEP5/original_74_audit.json \
  --raw-to runs/results/MULTISCALE_STEP5/real_74_raw_periods
```

**证据规则**：独立8 GS回合的原始Reward不得绘制成连续T物理轨迹；原生T微物理连续168窗与真实7200秒宏观运行不是同一回事；`acceptance.json`不准在这些门槛未完成前设置整体研究验收成功。
