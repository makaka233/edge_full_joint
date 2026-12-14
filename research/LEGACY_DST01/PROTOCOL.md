# LEGACY_DST01　重构前冷启动联合训练的首次接入

分支 `research/legacy-dst01`，当前环境基准 [7ba4760b0c274a7d34f837942da06ce1f4d5b00b](https://github.com/makaka233/edge_full_joint/tree/7ba4760b0c274a7d34f837942da06ce1f4d5b00b)。只试首个历史种子，不比较多套方案，不因首装失败重抽矩阵。暂停中的 D05 已隔离。

## 预先确定的版本和顺序

采用 [2d86f127 的实际入口](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/DST_ZERO_FRONTIER/train.py)，采用 direct-matrix、cold-outcome-ranker 与 PlannedTiming。历史 [176 GS 流程](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/COLD_START/RESEARCH_REVIEW.md) 的前 64 GS 是八个各自独立的八期 D/S 训练单元。首期从空队列和空历史开始。旧版首个 S 更新在第一期结束，首个常规 D 更新在整个八期单元结清后，第一次 D 辅助配对在 32 GS 后。前 64 GS 不执行 T。再用 32 个时机周期按原安排收集，随后才由 T 自主决策。历史 GS 只推进 24 秒，不能直接移用其时延和训练耗时。

本次按照可达阶段依次接入。先执行第一个完整八期训练单元，若顺利结清则同种子保留状态再继续后续单元，逐步接入原来的配对更新和时机训练。当前试训入口只覆盖首个单元，初始化并保留 T 与目标网络，不提前训练 T。若任一目标批在 30 秒检查点未完成数严格超过 2,500，保留现场并终止整个尝试。禁止为抵达更新点而跳过失败或改用空队列。该数是本次计算预算，不是请求超时线。

## 保持和适配

- 历史模型种子 20261113。以 [旧初始化记录](https://github.com/makaka233/edge_full_joint/blob/46676aa13c1702d09ba8d23ab5a6f89f88ebd87c/runs/results/DST_cold_v2_4400/training/workers/paired/20261113/initial.json) 和 [原权重摘要方法](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/scripts/exp060_run.py#L55) 核对 D、S、S 目标、T、T 目标、价值基线及全部计数。随机初始化，不加载旧训练权重。初始参照存放在 [initial.json](initial.json)。
- 将旧首个 DS.0 实例的 traffic 键 3861000420 用作现版 evolving 的外生种子。population 3917176484、scene 4093173015 沿用旧版 D 高斯探索和 S 行为随机流。D 读当前环境 39 维特征，包括随存储单位调整后的归一化和仅已发生的历史。896 个分数按标准差 0.5 加噪，先覆盖后按正分和存储添加。无 CPU 硬掩码。
- S 读当前原生 24 维瞬时观测，转换为旧版 14 维特征。保留 [按请求和阶段取随机数](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/S_LEARNED/ranker.py) 的抽样，首期头权重为零，主机选择权重正比于 1/(1+CPU 驻留任务数)。完整 GS 结束才允许从已发生的整期流中采四段各 2 秒的原 S 辅助干预，同状态只换一次派发，等小批全部结清。主轨迹始终连续，辅助样本不计入主成绩。
- 用当前正式 V4 引擎、7,200 秒时钟、原强度和原始回报。首装按当前正式入口收持有费、无切换费。后续切换按矩阵真实差异计费。没有旧截止时间与罚时。D 的折扣信用中，跨边界仍受后续动作影响的批次以实际最后完成时刻判断。未完整结清不报告本批均值、原回报或虚构训练梯度。
- 每个检查点保存原始到达摘要、逐请求阶段的合法集合与 CPU 驻留量、实际派发、完成事件和各到达批统计。停止时单独保存矩阵和分数、原生物理快照、模型、优化器、在途请求、需求发生器与物理工作快照。工程测试用自造小数据，不能计入本次尝试。

## 复现

从根目录使用当前经验证的构建。没有本地构建时，先执行 `python -B main.py prepare --build-dir runs/results/LEGACY_DST01/build01`，后续相应替换构建目录。输出路径需尚未占用。

```powershell
$env:FAST_NATIVE_BUILD_DIR = (Resolve-Path 'runs/results/D01/build01').Path
$r = 'runs/results/LEGACY_DST01'
New-Item -ItemType Directory -Force -Path $r | Out-Null
python -B -m pytest tests/native7200/test_legacy_dst.py tests/native7200/test_formal_training_semantics.py -q --basetemp "$r/check-new" -p no:cacheprovider --junitxml "$r/tests-new.xml"
python -B main.py train --legacy-cold --output "$r/replay-new"
```
