# EXP124自动结果交接

更新时间：2026-12-05T20:27:26+08:00

**登记实验已结束且数据/保护审计通过；算法验收仍取决于下列收益及未验证项。**

物理预算：{'attempted': 3608, 'completed': 3608, 'tail_attempted': 144, 'tail_completed': 144, 'D': 258, 'S': 11093, 'T': 258, 'jobs': {'smoke.A.20320111': 16, 'smoke.B.20320111': 16, 'smoke.C.20320111': 16, 'eval.val.A.20320111.gs0': 25, 'eval.val.B.20320111.gs0': 25, 'eval.val.C.20320111.gs0': 25, 'eval.val.A.20320112.gs0': 25, 'eval.val.B.20320112.gs0': 25, 'eval.val.C.20320112.gs0': 25, 'train.A.20320111': 336, 'eval.val.A.20320111.gs168': 25, 'train.B.20320111': 336, 'eval.val.B.20320111.gs168': 25, 'train.C.20320111': 336, 'eval.val.C.20320111.gs168': 25, 'train.A.20320112': 336, 'eval.val.A.20320112.gs168': 25, 'train.B.20320112': 336, 'eval.val.B.20320112.gs168': 25, 'train.C.20320112': 336, 'eval.val.C.20320112.gs168': 25, 'eval.val.A.20320111.gs336': 25, 'eval.val.B.20320111.gs336': 25, 'eval.val.C.20320111.gs336': 25, 'eval.val.A.20320112.gs336': 25, 'eval.val.B.20320112.gs336': 25, 'eval.val.C.20320112.gs336': 25, 'eval.test.A.20320111.gs336': 168, 'eval.test.B.20320111.gs336': 168, 'eval.test.C.20320111.gs336': 168, 'eval.test.A.20320112.gs336': 168, 'eval.test.B.20320112.gs336': 168, 'eval.test.C.20320112.gs336': 168, 'diag.inference.mean.20320111': 13, 'diag.inference.sample.20320111': 13, 'diag.inference.mean.20320112': 13, 'diag.inference.sample.20320112': 13, 'diag.T.p9.keep': 5, 'diag.T.p9.redeploy': 5, 'diag.T.p85.keep': 5, 'diag.T.p85.redeploy': 5, 'diag.T.p129.keep': 5, 'diag.T.p129.redeploy': 5, 'diag.S.learned': 2, 'diag.S.alternative': 2}, 'completed_jobs': {'smoke.A.20320111': 16, 'smoke.B.20320111': 16, 'smoke.C.20320111': 16, 'eval.val.A.20320111.gs0': 25, 'eval.val.B.20320111.gs0': 25, 'eval.val.C.20320111.gs0': 25, 'eval.val.A.20320112.gs0': 25, 'eval.val.B.20320112.gs0': 25, 'eval.val.C.20320112.gs0': 25, 'train.A.20320111': 336, 'eval.val.A.20320111.gs168': 25, 'train.B.20320111': 336, 'eval.val.B.20320111.gs168': 25, 'train.C.20320111': 336, 'eval.val.C.20320111.gs168': 25, 'train.A.20320112': 336, 'eval.val.A.20320112.gs168': 25, 'train.B.20320112': 336, 'eval.val.B.20320112.gs168': 25, 'train.C.20320112': 336, 'eval.val.C.20320112.gs168': 25, 'eval.val.A.20320111.gs336': 25, 'eval.val.B.20320111.gs336': 25, 'eval.val.C.20320111.gs336': 25, 'eval.val.A.20320112.gs336': 25, 'eval.val.B.20320112.gs336': 25, 'eval.val.C.20320112.gs336': 25, 'eval.test.A.20320111.gs336': 168, 'eval.test.B.20320111.gs336': 168, 'eval.test.C.20320111.gs336': 168, 'eval.test.A.20320112.gs336': 168, 'eval.test.B.20320112.gs336': 168, 'eval.test.C.20320112.gs336': 168, 'diag.inference.mean.20320111': 13, 'diag.inference.sample.20320111': 13, 'diag.inference.mean.20320112': 13, 'diag.inference.sample.20320112': 13, 'diag.T.p9.keep': 5, 'diag.T.p9.redeploy': 5, 'diag.T.p85.keep': 5, 'diag.T.p85.redeploy': 5, 'diag.T.p129.keep': 5, 'diag.T.p129.redeploy': 5, 'diag.S.learned': 2, 'diag.S.alternative': 2}}。本报告新增物理GS=0，梯度=0。

未完成任务：无
数据审计错误：[]
未验证诊断：[]
保留工程失败记录：0条。

## 最终168GS逐种子配对结果

|种子|比较|Δ原Reward|Δ完成E2E秒|Δ惩罚E2E秒|Δ总费用|ΔP99秒|Δ截尾|
|---|---|---:|---:|---:|---:|---:|---:|
|20320111|B−A|2.47458|-0.261223|-0.261223|20.8732|-1.01293|0|
|20320111|C−B|-0.0713465|0.00641538|0.00641538|-0.31693|0.00889576|0|
|20320111|C−A|2.40323|-0.254807|-0.254807|20.5563|-1.00403|0|
|20320112|B−A|-137.375|1363.53|12.4722|-1.53828|0.178491|35354|
|20320112|C−B|-0.203689|469.805|0.0183523|1.75705|0|54|
|20320112|C−A|-137.579|1833.34|12.4906|0.218768|0.178491|35408|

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

- `runs/results/EXP124/figures/raw_train.A.20320111.png`
- `runs/results/EXP124/figures/raw_train.B.20320111.png`
- `runs/results/EXP124/figures/raw_train.C.20320111.png`
- `runs/results/EXP124/figures/raw_train.A.20320112.png`
- `runs/results/EXP124/figures/raw_train.B.20320112.png`
- `runs/results/EXP124/figures/raw_train.C.20320112.png`
- `runs/results/EXP124/figures/raw_smoke.A.20320111.png`
- `runs/results/EXP124/figures/raw_smoke.B.20320111.png`
- `runs/results/EXP124/figures/raw_smoke.C.20320111.png`
- `runs/results/EXP124/figures/heldout168_seed20320111.png`
- `runs/results/EXP124/figures/validation_trend_seed20320111.png`
- `runs/results/EXP124/figures/heldout168_seed20320112.png`
- `runs/results/EXP124/figures/validation_trend_seed20320112.png`
- `runs/results/EXP124/figures/gradients_train.A.20320111.png`
- `runs/results/EXP124/figures/used_versions_train.A.20320111.png`
- `runs/results/EXP124/figures/actual_updates_train.A.20320111.png`
- `runs/results/EXP124/figures/gradients_train.B.20320111.png`
- `runs/results/EXP124/figures/used_versions_train.B.20320111.png`
- `runs/results/EXP124/figures/actual_updates_train.B.20320111.png`
- `runs/results/EXP124/figures/gradients_train.C.20320111.png`
- `runs/results/EXP124/figures/used_versions_train.C.20320111.png`
- `runs/results/EXP124/figures/actual_updates_train.C.20320111.png`
- `runs/results/EXP124/figures/gradients_train.A.20320112.png`
- `runs/results/EXP124/figures/used_versions_train.A.20320112.png`
- `runs/results/EXP124/figures/actual_updates_train.A.20320112.png`
- `runs/results/EXP124/figures/gradients_train.B.20320112.png`
- `runs/results/EXP124/figures/used_versions_train.B.20320112.png`
- `runs/results/EXP124/figures/actual_updates_train.B.20320112.png`
- `runs/results/EXP124/figures/gradients_train.C.20320112.png`
- `runs/results/EXP124/figures/used_versions_train.C.20320112.png`
- `runs/results/EXP124/figures/actual_updates_train.C.20320112.png`
- `runs/results/EXP124/figures/gradients_smoke.A.20320111.png`
- `runs/results/EXP124/figures/used_versions_smoke.A.20320111.png`
- `runs/results/EXP124/figures/actual_updates_smoke.A.20320111.png`
- `runs/results/EXP124/figures/gradients_smoke.B.20320111.png`
- `runs/results/EXP124/figures/used_versions_smoke.B.20320111.png`
- `runs/results/EXP124/figures/actual_updates_smoke.B.20320111.png`
- `runs/results/EXP124/figures/gradients_smoke.C.20320111.png`
- `runs/results/EXP124/figures/used_versions_smoke.C.20320111.png`
- `runs/results/EXP124/figures/actual_updates_smoke.C.20320111.png`
- `runs/results/EXP124/figures/global_S_updates_train.C.20320111.png`
- `runs/results/EXP124/figures/global_S_updates_train.C.20320112.png`
- `runs/results/EXP124/figures/global_S_updates_smoke.C.20320111.png`
- `runs/results/EXP124/figures/final_paired_differences.png`
