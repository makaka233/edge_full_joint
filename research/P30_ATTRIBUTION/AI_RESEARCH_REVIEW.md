# P30 部署、调度与时机的收益归因

后续研究以 `research/p30-source-only-336gs` 提交 `2cd3d839dbb5a7d94055baac9603cc9f937fc282` 为起点。该分支的 P30 实现位于源码归档的 `phase24` 至 `phase30` 与 `runtime/engine` 中。仓库顶层的同名模块属于另一套历史实现。阶段性 EXP116 结果继续用 `milestone/exp116-cold-start-2384gs` 回查，两套实验的性能各按自身环境解释。[P30 基线归档](https://github.com/makaka233/edge_full_joint/blob/2cd3d839dbb5a7d94055baac9603cc9f937fc282/research/P30/README.md)

研究目标是在独立需求上确认部署 D 改善了布局质量，时机 T 在扣除重部署费用后取得可重复的净收益，同时保留调度 S 的已获改善。深度强化学习允许前期快速改善。判断依据是固定请求下各模块的边际贡献、联合收益和可靠性。

## 本地核验

源码压缩包 SHA-256 为 `62cd9a7b59d3f21fb9a5091ef7298ddb5760dce7c9e1d195864b85c5d6f0a140`。本机验证了包内 516 个文件及四项冻结物理输入。Windows 默认 GBK 在导入基准 JSON 时失败，以 CPython 3.11.7 的 `-X utf8` 模式重跑后，P30 原生物理烟测完成四窗，前三窗摘要与归档逐项一致。测试使用 PyTorch 2.11.0 CPU。归档原始训练使用 Linux、Python 3.12.16 和 PyTorch 2.10.0 CPU。烟测覆盖静态物理入口，完整训练和旧模型重放仍待本地验证。

本轮新增 0 训练 GS、4 个烟测物理窗。归档提供源码、协议和实验摘要，原始检查点、优化器和逐窗训练日志另存。下一轮可以从随机初始化产生新检查点。可用的本地汇总与输入校验值见 `runs/results/P30_ATTRIBUTION/baseline_audit.json`。

## 现有证据

从 `phase30/joint/summary.json` 和 `phase30/validation/learning_audit.json` 独立复算四组指标。每组按保存的请求指纹和数量核对配对。时延为请求加权惩罚 E2E，Reward 为每窗等权平均。

| 种子 / 留出 | 前 32 GS 占 0→336 GS 时延改善 | 168→336 GS 时延变化 | 168→336 GS Reward 变化 | 固定 S336，D/T336 相对 D/T0 的时延变化 |
|---|---:|---:|---:|---:|
| 20261113 / H986 | 94.35% | +10.903 ms | −0.11942 | +1.731 ms |
| 20261113 / H987 | 95.23% | +12.104 ms | −0.13215 | +1.445 ms |
| 20261117 / H986 | 91.46% | +2.130 ms | −0.02521 | −0.070 ms |
| 20261117 / H987 | 91.74% | +2.552 ms | −0.02915 | +0.325 ms |

四组 336 GS 的贪心运行在首窗后均改变布局 0 次，并与固定自身首窗布局的 `KEEP` 组共享逐窗文件 SHA-256。固定相同 S336 时，归档 `summary.json` 中的 409 副本静态对照比完整 336 GS 策略快 7.52–18.77 ms。归档 `RESEARCH.md` 另报告训练侧 224 副本对照快 14.30–39.43 ms，Reward 提高 0.2450–0.4837。前者读取 `controls/selected.json`，后者读取 `controls/observed_static.json`，须独立记录两个固定布局的身份。224 副本对照的逐窗证据待从完整证据包取得或用新检查点重做。

归档还记录了六个同物理状态的 8 窗 KEEP 与 REDEPLOY 分支。用 D336 自己的提案时，时延收益为 −0.284 至 +0.538 ms，每窗平均付费 Reward 差为 −0.00325 至 +0.00620。六处均选择 KEEP。现有提案能提供的净收益小，优先检验 D 是否能找到更好的初始布局，并构造有实质净收益的合法提案。归档中加观测、提高 S 拟合频率和增加 D/T 抽样的结果一并保留，它们的已测结果缺乏稳定改善。

## 源码与待验证机制

- P30 的 S 在真实连续仿真轨迹上收集已执行节点的请求结算标签。此外还用策略梯度更新。物理特征、拥塞先验和大量请求级标签解释了 S 有条件更快学习。实现见归档 `phase25/scheduler/outcome.py` 与 `phase25/dt/trust.py`。
- P30 的 D/T 也执行原生策略梯度。D 训练时为全部部署格子采样高斯潜变量，`sigma=0.35`，T 从两动作概率抽样。`DeadlineUpdate` 以 `0.9` 维护资格迹，用已结算的总 Reward 及决策时已知的滑动均值基线累积梯度，每 8 窗更新。D/T 行为在冻结评价时分别用确定性布局与贪心动作。P30 的机制不同于旧冷启动版的事实价值分离及滚动 ridge。实现见 `runtime/engine/research/FRAMEWORK_CONTINUITY/joint.py` 第 24–27、141–156、190–249 行及同目录 `joint_credit_clock.py` 第 85–147 行。
- 两种子的 84 次 D 更新均触及范数 1 裁剪。源码在当前实际命令为 KEEP 时仍保留采样 D 的 score。这在候选影响 T 决策概率时可以传递该间接路径，但整轨迹 Reward 也包含需求、S 和旧布局的影响。可用同一物理状态下的配对收益验证标签方向与信噪，不能只凭裁剪比例或 KEEP 数认定梯度公式错误。
- 原 `phase30/validation/timing_forks.py` 使用 `os.fork()` 保存共同队列起点。Windows 静态烟测已通过，该分支对照需要 Linux/WSL 或先核验可确定性复现的逐分支前缀回放方案。用后者时逐项比对快照时钟、在途请求、队列、实际布局和请求身份。

## 下一轮实验顺序

1. 先登记 P30 原生训练与固定请求的归因对照。可用原始可信检查点时直接做冻结评价，或用新输出目录从零跑公开入口的两种子。对 `0/32/168/336 GS` 保留每个模块和全部原始结果。冻结轮次将 D、S、T 的低/高训练端点交叉组合，报告各模块在不同伙伴状态下的成对收益和交互。同时保留 409 与 224 副本静态、固定首窗 KEEP、固定周期和 D/T 原生组合。初始布局学习用固定 S 和部署周期测量。时机学习用相同 D、S、初始布局及外生请求测量，布局随各自命令自然演化。
2. 在训练侧真实锚点对原候选与合法局部编辑配对评估。固定 S，采用相同到达、初始队列、费用规则和随机键，对 KEEP 与 REDEPLOY 计算原始系统 Reward 差，按 8 窗及更长持有区间检查符号和实际收益。分析 D 训练抽样与均值布局是否有可重复的质量差、原生梯度与真实配对信号是否方向一致。强静态基线由训练侧确定，留出需求仅用于测试。
3. 存在可重复收益后，以单因素对照研究 D 的候选信用。比较原生整轨迹信用和实测配对信用，独立评价仍由 D 自行输出一个候选。候选质量有实测提高后，再单独检验 T 对完全相同候选的采用价值。T 的收益对照使用同一起点持续 KEEP，允许零切换成为有效结果。
4. 验收时用原始付费 Reward 判定改进，同时报告惩罚/完成 E2E、P99、截尾、积压和分项费用。逐种子记录成对差异，按独立需求统计方向与变异。优先证明固定 S 后 D 能稳定超过旧 D 或缩小对强静态的差距，并证明有可利用变化时 T 能相对同一初始布局的 KEEP 增加净 Reward。两种子短训用于机制筛选，正式扩训另行登记。

本地烟测复现命令如下，在项目根目录运行，`source_2cd3d839` 为校验后解包的 P30 源码。

```powershell
$p30 = (Resolve-Path 'runs/results/P30_ATTRIBUTION/source_2cd3d839').Path
$engine = Join-Path $p30 'runtime/engine'
$env:PYTHONPATH = "$engine;$p30;$p30/phase24/env;$p30/phase25/scheduler"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
Push-Location $engine
try {
    & C:/tool/python/python.exe -X utf8 -m scripts.prepare_joint_inputs
    & C:/tool/python/python.exe -X utf8 -m phase30.release.entry smoke
} finally { Pop-Location }
```
