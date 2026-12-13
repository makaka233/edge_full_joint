# 核对步骤和下一次最小实现边界

## 已完成的零新增物理检查

仓库根目录、Windows、Python 3.11、NumPy、PyTorch CPU、SciPy 和 pytest。工作分支 `research/urban-dst-model-20261213`。删除前提交 `f4d9d2c35eb9036a6a92919e209b0bd17adeafbf`，源代码和测试 `c00671ccfbc895540352e3fe8a0944a1fdfea8a8`，证据 `e31893b3e03a59087f6bb4520416ba674095187d`。使用同一检出目录，保留 Git 文件字节。本轮没有启动城市训练或独立物理试验。

复跑命令中的目录为新名字。不要对已有目录使用 pytest 的 --basetemp。单测包含物理公式、历史记录读取、解析构造和极小可行域求解，不要求运行原生仿真。

```powershell
$r='runs/results/URBAN_DST_MODEL_20261213'
if (Test-Path "$r/verify-temp") { throw 'Select a fresh test directory' }
python -B -m scripts.native_7200s audit-config --output "$r/verify-config.json"
if ($LASTEXITCODE -ne 0) { throw 'Config check failed' }
python -B -m pytest -q -s -p no:cacheprovider tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py tests/native7200/test_urban_dst_contract.py tests/native7200/test_prototype_city.py tests/native7200/test_parameter_study.py tests/native7200/test_environment_b_fork.py tests/native7200/test_environment_b_pair.py tests/native7200/test_config_audit.py tests/native7200/test_migration_boundaries.py --basetemp "$r/verify-temp"
```

原执行文件名为 static.json 和 final-temp。引用扫描、恢复点和 13 项既有夹具哈希见[清单](../../runs/results/URBAN_DST_MODEL_20261213/inventory_public.json)。[删除验收](../../runs/results/URBAN_DST_MODEL_20261213/verification.json)中的 prior status 相同是指原来已修改及未跟踪的状态列表一致，未将其纳入提交。旧档案索引使用带 BOM 的 CSV，读取时用 utf-8-sig。核对发现 418 个在场的 Python 文件中不再有对撤出模块的静态导入；扫描范围包括本机未跟踪源文件。13 项夹具文件哈希未变。

保留的历史 score、density、position 取证代码读取固定矩阵与封存哈希，不能生成被删除的策略。audit-d-score 默认只读历史评分并输出统计，只有显式指定 --physics-from 才可能重放归档矩阵。真正的第一期允许无历史，后续缺失已装布局不得默认为新系统。旧的冷启动训练命令已失效。复核历史版本可执行 `git show f4d9d2c35eb9036a6a92919e209b0bd17adeafbf:<旧路径>`。

## 设计审查后的第一项实施

**本节未执行。** 不启动长训。沿用单一主程序，在同一物理时间轴接通城市决策边界和阶段采集。先执行决策接口验证，不能把离线预制布局重放标记为在线学习。所有未知的物理预算、模型超参数、随机流、延迟估值误差容限和回放策略须在实际试验前记录。无需改动 CPU、KKT、服务参数、请求生成或计费。

|次序|核对事项|失败判据|
|---|---|---|
|1|从给定历史前缀读状态，替换未来请求或未来随机键|决策前输入或冻结动作随未来内容变化|
|2|同一历史下生成单一候选，记录提案、命令、矩阵与版本|未调用 T 却记 KEEP，实装与候选不符，或 S 选择不在派发时掩码中的节点|
|3|请求横跨部署、训练更新和恢复边界，包含无线即截止|清队列、重发、改目的地、提前终止、虚构 S 经验、两种账本总量不等|
|4|按真实时间结算，跟踪 D 的全部提案、T 的真实后继、S 的真实派发版本|跳过旧布局下的合法未决经验，未采用候选取得旧布局的质量标签，未更新被计为已更新|
|5|锁定相同外生流与随机版本重放|请求 ID、工作量、已装矩阵、终态、费用、更新样本或恢复状态不一致|
|6|用独立完整续程核对末决策备份偏差，和截断估计并列|估值误差或方向误判不满足事先登记的标准，不能接入 D|

## 效果验证的最小对照

- **验证 D。** 固定同一 S、接管时点、初态和请求，比较有序历史 D、相同参数下的历史次序干预、同预算无时序对照、强静态和初始 D。区分统计特征改变、实际矩阵改变和长期净收益。冻结均值为主，独立记录采样差异。不能使用测试带选布局。
- **验证 S。** 固定真实布局与请求，对比同一资源先验下初始化和训练后的 S。先验消融单报，禁止通过主动削弱 S 扩大部署收益。
- **验证 T。** 固定 D/S，比较自主 T、始终保持和每两小时安装同一 D 所给候选。报告真实切换、命令和同矩阵重部署。对随机选定的完整状态，区分固定持有质量与首步分叉后恢复自主的净收益。
- **验证系统。** 共享需求、初始化和独立测试流，隔离网络初始化、外生需求、D 探索、S/T 探索、回放和反事实抽样。原始逐窗奖励、按请求加权 E2E、P99、超时、终态、持有和切换成本全部保留。优先看严重新增风险和两类时延，不把平滑曲线、切换次数或参数变化作为成功判据。
- **验证频率。** 仅在以上信用和时序核对成立后，独立比较 4 与 8 GS，不夹带结构或奖励变化。报告每步实际有效样本、总参数位移和物理开销，禁止在新参数上复用旧 D 样本充当新动作。

单窗改善、个别种子胜出和零窗口单测都不支持稳定联合学习结论。
