# EXP124自动结果交接

更新时间：2026-12-05T16:05:12+08:00

**本轮尚未完整完成；以下缺项均未验证，不作晋级结论。**

物理预算：{'attempted': 48, 'completed': 48, 'tail_attempted': 0, 'tail_completed': 0, 'D': 6, 'S': 257, 'T': 6, 'jobs': {'smoke.A.20320111': 16, 'smoke.B.20320111': 16, 'smoke.C.20320111': 16}, 'completed_jobs': {'smoke.A.20320111': 16, 'smoke.B.20320111': 16, 'smoke.C.20320111': 16}}。本报告新增物理GS=0，梯度=0。

未完成任务：train.A.20320111, eval.val.A.20320111.gs0, eval.val.A.20320111.gs168, eval.val.A.20320111.gs336, eval.test.A.20320111.gs336, train.B.20320111, eval.val.B.20320111.gs0, eval.val.B.20320111.gs168, eval.val.B.20320111.gs336, eval.test.B.20320111.gs336, train.C.20320111, eval.val.C.20320111.gs0, eval.val.C.20320111.gs168, eval.val.C.20320111.gs336, eval.test.C.20320111.gs336, train.A.20320112, eval.val.A.20320112.gs0, eval.val.A.20320112.gs168, eval.val.A.20320112.gs336, eval.test.A.20320112.gs336, train.B.20320112, eval.val.B.20320112.gs0, eval.val.B.20320112.gs168, eval.val.B.20320112.gs336, eval.test.B.20320112.gs336, train.C.20320112, eval.val.C.20320112.gs0, eval.val.C.20320112.gs168, eval.val.C.20320112.gs336, eval.test.C.20320112.gs336, diag.inference.mean.20320111, diag.inference.sample.20320111, diag.inference.mean.20320112, diag.inference.sample.20320112, diag.T.p9.keep, diag.T.p9.redeploy, diag.T.p85.keep, diag.T.p85.redeploy, diag.T.p129.keep, diag.T.p129.redeploy, diag.S.learned, diag.S.alternative
数据审计错误：[]
未验证诊断：[]
保留工程失败记录：0条。

## 最终168GS逐种子配对结果

|种子|比较|Δ原Reward|Δ完成E2E秒|Δ惩罚E2E秒|Δ总费用|ΔP99秒|Δ截尾|
|---|---|---:|---:|---:|---:|---:|---:|

Δ为后者减参考；Reward上升、E2E下降才是方向性改善，费用下降但时延上升属于权衡。两种子不足以证明最终收敛或普遍优越。

## 机制与证据边界

- 336GS is short trainability evidence, not mature convergence.
- 24 scored GS fixed validation and 168GS final independent test are different estimands.
- A/B isolates D replacement; B/C is a whole-S algorithm replacement, not a credit-only ablation.
- Chosen-action critic errors are factual fit, not counterfactual optimal-Q regret.
- Finite HOLD T forks do not equal autonomous full-horizon Q; no false same-estimand calibration claim.
- All physical worlds use separate raw unsmoothed lines; all failures and negative peaks retained.

## 数据与复现

原始结果：`runs/results/EXP124/learning_raw_series.json`；审计：`runs/results/EXP124/learning_analysis.json`。

命令：`python -B -m scripts.exp124_finalize --require-complete`。即使未完成也会输出完整缺项和已有原始图，但返回非零状态；不会补跑或换种子。
暂停：`python -B -m scripts.exp124_run pause`；恢复：`python -B -m scripts.exp124_run resume`。恢复必须匹配封存源码与协议；未提交物理尝试禁止自动重跑。

所有模型/恢复状态SHA记录在artifact_manifest.json；best仅由固定验证选择，最终独立测试固定使用GS336。

## 原始图表

- `runs/results/EXP124/figures/raw_smoke.A.20320111.png`
- `runs/results/EXP124/figures/raw_smoke.B.20320111.png`
- `runs/results/EXP124/figures/raw_smoke.C.20320111.png`
- `runs/results/EXP124/figures/gradients_smoke.A.20320111.png`
- `runs/results/EXP124/figures/used_versions_smoke.A.20320111.png`
- `runs/results/EXP124/figures/actual_updates_smoke.A.20320111.png`
- `runs/results/EXP124/figures/gradients_smoke.B.20320111.png`
- `runs/results/EXP124/figures/used_versions_smoke.B.20320111.png`
- `runs/results/EXP124/figures/actual_updates_smoke.B.20320111.png`
- `runs/results/EXP124/figures/gradients_smoke.C.20320111.png`
- `runs/results/EXP124/figures/used_versions_smoke.C.20320111.png`
- `runs/results/EXP124/figures/actual_updates_smoke.C.20320111.png`
- `runs/results/EXP124/figures/global_S_updates_smoke.C.20320111.png`
