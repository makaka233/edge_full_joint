# EXP122 Agent-S 源码、成熟 Replay 与同状态证据审计

本文件是 EXP122 总报告的 S 专项附件。结论截止于本轮零 GS 审计；新增物理反事实由主研究程序另行执行，不在这里预报结果。研究起点为回退 EXP116 的 `d2f6cbbd4ab0b5c76926d367660ff846935b577a`，研究分支 `research/system-level-diagnosis`。未修改任何原网络、物理规则、奖励或训练函数。

## 1. 已确认与尚未确认

1. **不能把 P3 的优势归因为“它有剩余 CPU/在途工作/链路积压，而 S 没有”。** 成熟 S 的 24 列特征已经保留计算 P3 分数所需的聚合量。P3 分数可从这些特征代数重建；Replay 中受 float32 精度限制，应称为观察重建代理，不能称原始高精度物理真值。
2. **S 的内部目标不是原系统 Reward。** S 学习当前请求从本阶段到终点的折扣剩余阶段耗时，不直接接收其他请求受到的延迟变化，也不直接学习部署成本。下一阶段 bootstrapping 确实存在，不能称其为纯单阶段贪心；但这仍不足以等价于系统平均惩罚 E2E。
3. **资源先验与 P3 的排序公式不同。** 先验把通信清空时间与 CPU 清空时间相加；P3 取两者最大值后加本任务计算时间。两者都只是共享系统的代理，不能宣布谁一定正确。
4. **网络确实会改变资源先验排序，但额外全局收益尚未证明。** 完整训练尾部 Replay 中，S 与先验分歧约 11.56%–14.54%；两个既有同状态干预中，S/P3 各胜一个。
5. **现有状态确实压缩了 finish_pf 所需的工作分布。** 同样任务数和总剩余工作，不同单任务剩余工作分布可改变实际分配。这个部分可观测问题同时影响 P3，尚不能解释 P1 与 P3 的约 1 ms 差距。
6. **不能把未完成阶段惩罚未进入 Replay 直接当作本次根因。** 代码确实排除末端未完成经验，但 EXP115 两种子各 672 个 D/S 回合中，被排除数量和评分截尾均为 0。更准确的证据是：这些训练回合没有覆盖严重失败尾部。

因此目前应保留学习型 S，先做固定部署/时机下的同状态动作诊断。没有证据支持立即替换为 P3、盲目加状态维数或只增加 DDQN 更新次数。

## 2. S 实际输入、网络与动作

源码：`edge_d/_engine/edge_rl/physics.py:248` (`observation`)，`edge_s/agent.py:34`、`:41`、`:55`，`edge_d/_engine/edge_rl/agents.py:28`、`:73`。

观察为 **32 个候选节点 × 24 列**。观察产生于某请求本阶段 ready 时、调度动作预留 CPU 在途工作之前；上阶段结束时建立该请求上一阶段的 transition。

| 列（从 0 开始） | 内容 |
|---|---|
| 0–2 | 节点 CPU 容量 /20、当前 CPU job 数 /10、剩余 CPU work /20 |
| 3–7 | 当前源节点到候选节点跳数 /10、沿路排队 job 数 /20、当前输入的独占有线传输时间、同源指示、当前阶段合法部署掩码 |
| 8–11 | 当前阶段 CPU work /2、输入 Mbit /4、输出 Mbit /4、全局阶段序号 /27 |
| 12–15 | 候选节点是否有下一阶段副本、到下一阶段副本最短独占传输、最短传输加独占计算、是否存在下一阶段 |
| 16–19 | `log1p` CPU 剩余 work/容量、已经承诺但仍在链路中的 CPU work/容量、沿路链路剩余 work/容量之和、沿路最大链路剩余 work/容量 |
| 20–23 | `log1p` 节点负载代理、当前阶段负载代理、下一阶段最小通信/积压/计算代理、当前请求年龄 |

列 20–21 的负载由当前已公开需求强度与布局计算：阶段工作到达率除以其所有副本 CPU 容量和，再把同节点各阶段代理相加；不是未来已实现请求，也不是每个真实 job 的工作分布。来源 `physics.py:187 refresh_pressure`。

网络有 **18,306 个在线参数**（目标网络同结构）。每节点编码 `24→64→64`，ReLU；所有节点编码均值作全局表示；优势头输入本节点及全局表示 `128→64→1`，价值头 `64→64→1`。优势减去合法节点的优势平均，最终选择合法 Q 最大节点。非法节点不能被选择，但它们的编码仍参与全局池化。

未启用实验性 structured/reservation/system-credit/local-auxiliary 等分支。24 列并不包含完整部署图、每个排队 job 的剩余大小/所属阶段/后继链，或其他请求的完整状态。网络是共享参数的节点编码与均值汇聚；这限制可分辨的关系，但不能仅凭 24 维就断言其无法完成良好调度。

## 3. 目标、先验、DDQN 与经验时序

原环境每宏观评分期：

\[
R_t=-10\bar L^{penalty}_t-C_t.
\]

S 对请求 i 第 k 阶段的实际训练奖励（正常完成）：

\[
r^S_{i,k}=-(t^{finish}_{i,k}-t^{ready}_{i,k})/L_{ref},\quad L_{ref}=1s.
\]

它包括该阶段有线传输、排队和 CPU 执行耗时；首次无线上传发生在第一个 S 决策之前。S transition 的后继是**同一个请求的下一阶段**，不是全系统下一个任意调度事件。`physics.py:351 ready`、`:399 record`、`:407 finish_stage`。

若暂时忽略函数近似与其他策略变化，S 想学习的量接近

\[
Q^S(o_{i,k},a)\approx \mathbb E[-\sum_{j=k}^{K_i-1}.99^{j-k}\Delta t_{i,j}\mid o_{i,k},a].
\]

折扣按阶段跳转计，不按真实经过秒数/宏观 GS 计。它不是逐宏观期请求平均 Reward 的价值。以两个假设合法后继耗时 `(1,0)` 与 `(0,1.005)` 为代数反例：无折扣 E2E 前者 1 秒更小，而 `.99` 阶段折扣给后者 `.99495` 更小的代价。这是**目标不等价的解析反例**，不是宣称冻结基准中出现过这两条轨迹。另一差异是动作对其他请求的外部性：当前请求快 1 ms、其他请求合计慢 10 ms 时，S 的直接信用与系统总时延可取相反方向。

对候选节点 n，记 `c_n` 为当前任务独占计算时间、`u_n` 为已在 CPU 与承诺在途工作的清空时间和、`v_n` 为当前数据独占有线传输加路径已有工作清空时间。实际使用：

\[
b_n=\overline{\log(1+(c+u+v)/L_{ref})}_{legal}-\log(1+(c_n+u_n+v_n)/L_{ref}),\qquad Q=Q_\theta+b.
\]

P3 使用 `max(u_n,v_n)+c_n`。例如 `(u,v,c)` 为 A=`(.2,.2,.1)`、B=`(0,.3,.1)` 时，先验偏 B（.4 对 .5），P3 偏 A（.3 对 .4）。该反例仅证明排序不同，未证明哪一个共享物理结果更好。

P3 分数由 S 观察重建：

\[
\widehat E_n=\max(x_5+\operatorname{expm1}(x_{18}),\operatorname{expm1}(x_{16})+\operatorname{expm1}(x_{17}))+(2x_8)/(20x_0).
\]

P3 纯公式核验来源：`comparison/deterministic-scheduling` 提交 `f6ff0bd4fff97119f1a66a553ef2e2c899a8357b`，文件 `comparison/deterministic_scheduling/method.py`，SHA256 `546e9fde76fd653a36b56357dad805a81d2d2bcf97ed56d764204daeb694a7d2`。没有切换工作区分支。100 组随机 CurrentWork 与固定 Git 源码逐分数完全一致；另 3200 个候选节点的观察代数重建通过 float32 误差检验。

DDQN 的目标为

\[
a^*=\arg\max_{legal}Q_\theta(o'),\quad y=r+.99(1-d)Q_{\theta^-}(o',a^*).
\]

在线与目标均包含上述先验。Huber 损失；Adam lr=.0003；梯度范数裁剪 10；每更新一次，目标网络按 `.01` Polyak 移动。每真实 D/S GS 8 次更新，batch=128；8GS 回合 64 次。正式末端每种子 43,008 次 S 更新、5,376 个 D/S GS。训练 epsilon 从 .25 衰减到 .05，评价为 0。源码 `agents.py:157 update`；`adaptive_training.py:69 PeriodUpdates`、`:326`；配置由 `matched_service.Learners` 的实际 settings 核验。

Replay 为 25,000 条 FIFO 环；最大年龄 128 个 **D/S 物理计数 GS**；普通采样均匀且有放回。`version` 只是记录字段，并不禁止跨 S/D 策略版本取样。完成 transition 在对应 GS 边界入库，先 prune，再执行更新，S.version 随一组 GS 更新递增。普通完成 transition 保留其 dispatch 时版本和 collection_step；参见 `adaptive_physics.py:61–69`。不能把 T-only 训练的时间也误算成 S replay 的 collection_step。

末端还有一个需要记录但不能夸大的实现事实：`adaptive_training.py:534` 在 tail 后先执行最后一次 `PeriodUpdates.advance`，`:535` 再 `end_replay()` 追加未完成阶段的终端惩罚；`:699` 的 period-update 分支仅复用已经消费的 cursor/metrics，不再入库追加项。该项明确记录为 `s_unfinished_expiry_excluded`。两种子各 672 个原始 compact DS 文件中它的总数都是 **0**，评分 censored 也均 **0**，所以当前历史上没有遗漏失败 transition 的实际数量证据。

## 4. 完整成熟 Replay 普查（本轮新执行、零物理 GS）

运行前封存 `runs/results/EXP122/s_audit/protocol.json`，4 个成熟 checkpoint 全部 25,000 条均参与，不按 Reward、压力或是否分歧删样。压力分组使用预先写入协议的 `.05/.5 s` 阈值。模型均来自 `runs/results/EXP115/multi/seed*/models/`，只读加载；没有训练函数或 optimizer.step。

| 模型 | 有效训练 GS | 合法节点均值 | S/P3观察代理分歧 | S/先验分歧 | 在线/目标分歧 | Q与去先验网络选点分歧 | 一步 TD MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seed13 best | 6720 | 10.614 | 12.684% | 14.544% | 3.848% | 75.156% | .014153 |
| Seed13 last | 7056 | 11.007 | 9.340% | 12.944% | 3.204% | 72.212% | .009821 |
| Seed17 best | 7056 | 26.211 | 7.712% | 11.560% | 3.344% | 81.256% | .007981 |
| Seed17 last | 7056 | 26.211 | 7.712% | 11.560% | 3.344% | 81.256% | .007981 |

Best 文件的 GS 存在 `validation.training_gs`，不是顶层；初始 census JSON 的该顶层字段为 null，补充元数据明确给出正确位置，没有把 null 猜成 0。Seed17 best/last 的在线网络、目标网络以及所有 census 数组完全相同，**不是两个独立样本**。两个 checkpoint 容器 SHA 不同也不等于模型不同。

四文件 SHA256 分别为：

| Seed / checkpoint | SHA256 |
|---|---|
| 13 best | `a112e4462fb30a3416a070e4c1834395c2d400d4abec06274e2e6682db206994` |
| 13 last | `657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad` |
| 17 best | `13c6ab28206cb62bdb689b0ce9872158c473647696cefb58e4af631b0f337513` |
| 17 last | `07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3` |

完整 Replay 没有非法行为动作，观察掩码与 replay mask 一致。Seed13 best 只覆盖最近 0–14 个 D/S GS、15 个 S 版本；其余覆盖 0–18 GS、19 个版本；包含多个同请求阶段，不是 25,000 个独立请求。Seed13 last 9,162 个请求，Seed17 last 8,698 个请求。

去掉先验后选点大幅变化**不等于网络无价值**：网络本来就在学习与先验共同组成的 Q，其单独输出不是独立训练的调度器。更有解释力的分解：Seed13 last 中，有 1,190 条先验/P3分歧被 S 改成 P3 选点，同时有 1,885 条先验/P3一致被 S 改成其他节点；Seed17 为 1,452 和 1,260 条。这里“改成 P3”不等于纠正，因为 P3 不是动作真值。

Seed13 last / Seed17 last 的 S-P3 分歧 Q gap 中位数为 .002358 / .001451。全体合法首二 Q margin 小于 .01 的比例为 50.54% / 63.968%。这说明相当多排序差幅度小；TD MAE 大于某些 margin 只提示需要校准，**不能把 TD 误差当动作真实 regret 或直接断言这些排序错误**。

所选节点 CPU 清空代理 `.05–.5s` 时，Seed13 last / Seed17 last 的 S/P3代理分歧分别 33.50%（991条）和40.29%（340条）；小于 `.05s` 时为8.34%和7.26%。这是条件相关性，所选节点压力本身与动作有关，不能当因果压力效应。四份 Replay 均没有所选节点代理 CPU 或传输时间 `≥.5s` 的条目。不能凭此证明长期严重积压时 S 足够可靠。

所有阶段/服务、压力组和 replay年龄组完整结果在 `*_summary.json`；逐条网络 Q、目标 Q、先验、P3观察代理、动作、TD 与元数据保存在 `*_census.npz`，没有截掉极端值。图 `ranking_disagreements.png`、`q_margin_td_cdf.png` 对应上述原始数据；CDF 的横轴使用 symlog，只改变坐标，没有删除样本。

## 5. 正式决策记录与现有同状态因果证据

正式决策原文件为 `runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.proposed.{seed}/decisions.jsonl.gz`。它记录 request/user/stage/time、合法集、全部合法在线 Q、S选择、P3选择及两者代理代价，**没有完整24维观察、目标Q、原始工作队列或可恢复的物理快照**。因此不能从这些日志直接计算真实动作后继，也不能假装能重新构建全部队列。

本轮 `--formal-only` 对两份正式日志全量重读并核验选择确实是合法在线 Q 最大值。封存清单 `formal_log_protocol.json`，结果 `formal_decision_census.json` 与逐条 NPZ；对应历史 EXP117 汇总：Seed13 182,158 次决策，14,880 次分歧（8.1687%）；Seed17 315,550 次决策，29,345 次分歧（9.2996%）。这是正式执行分布，与上一节训练尾部 Replay 不同。原 EXP117 “high load”是该宏观期请求数高于轨迹中位数，不能改称真实高 CPU/高链路积压。

既有同状态物理实验：`runs/results/EXP117/counterfactual.{seed}/result.json`，执行代码从 Git `research/joint-learning-optimization:scripts/exp117_counterfactual.py` 只读核对。

| Seed | P3 − S：目标请求E2E | P3 − S：其他请求总惩罚时延 | P3 − S：当期平均惩罚E2E | P3 − S：原Reward |
|---|---:|---:|---:|---:|
| 20261113 | +11.5677 ms | +0.183009 s | +0.598697 ms | −0.00598697 |
| 20261117 | −6.0517 ms | −0.228016 s | −0.311260 ms | +0.00311260 |

抽样规则是 GS5 内，第64次决策之后且物理时间119s之前的第一个 S/P3 分歧。两分支从同一宏观边界完整对象图恢复，目标 ready 状态 physical hash、观察 hash、request id/user一致；GS5–6 外生身份hash一致。只强制一次节点，随后使用相同冻结 S/T 策略（策略相同不等于之后动作必然相同）。原评分终点是 GS5 的128s，实际仿真正常推进GS6，无额外 tail。每seed原实验12GS包含T分支，本轮只复用，新增0GS。

这两个样本支持：**某次 S/P3 分歧会真实改变目标请求及其他请求延迟；不同状态可以各自占优。** 两个样本都没有“目标更快却其他请求更慢”的反向例子；不能捏造这种现象已被验证。它们来自已见开发轨迹、只覆盖一种选择机制，不能把1/2写成总体胜率。有限期限之外的积压后果也尚未识别。

两个正式 P1/P3 平均E2E差为1.1086ms、1.0319ms，是整段策略替换后的条件结果。S改变队列后也可能影响后续T动作，尚不能把所有差距唯一分解成神经网络误排序毫秒数。新增固定部署/时机对照会进一步辨别。

## 6. 状态压缩的可验证边界

冻结 CPU 使用 `edge_d/_engine/edge_rl/cpu_allocation.py:8 cpu_rates` 的 **finish_pf**：

\[
v_j=C\frac{1/(1+w_j/w_{ref})}{\sum_l1/(1+w_l/w_{ref})},\quad w_{ref}=.5798491863881264.
\]

两个节点队列分别有剩余任务 `.2,.8` 与 `.5,.5`，都为2个任务、总工作1；当前 S 对这些字段的压缩相同。再放入剩余工作 `.1` 的新任务，容量10时其瞬时份额分别为4.229281和4.426432。这里不是替换了CPU公式，而是调用冻结公式检查信息损失。两组是**代数状态别名证据**，未声称属于已保存真实完整决策状态，也未给出其 E2E因果差。

当前请求的一阶剩余工作量与所有job的总量不足以恢复该分配；P3也只用总量，所以这项问题不能单独解释P3略快。后续若要增强状态，应先用真实同状态分歧检验工作分布/共用CPU阶段信息是否能识别动作后果，再决定是否值得加入。

## 7. 新增诊断 hook、选样与适用范围

`scripts/exp122_s_controls.py` 提供 `scheduling_control(agent, mode='learned'|'p3', state=s, forced=...)`，挂在原 `exp088.ForkableMeasuredSimulator.ready`。必须在建立该期scheduler之前进入context；不修改原环境源码。

常规 learned 决策调用原 epsilon=0 S 一次；完整 P3 模式直接读取合法当前资源状态、不执行 S 前向。单动作干预必须给出实际 request_id、全局stage、目标动作，以及基准分歧的完整物理fingerprint、观察hash、时间、S/P3节点；逐项校验后只替换一次，未到达目标则失败。参数、Replay、优化器不更新。完整状态与RNG恢复及预算由 `exp122_diagnosis.py` 负责，24维观察不冒充物理快照。

主研究协议登记的选样：Seed13/17各在 D0_KEEP_S 的GS2–16，按时间先后只选实际 S/P3 分歧；优先级 highlink→highCPU→shared→mid→low，每次决策至多归一个未选类别，每seed每类别只选首次：

- highlink：合法路径已有排队工作清空时间最大值 ≥.05s，不把本任务独占传输算作积压。
- highCPU：合法节点已有+在途 CPU 清空时间最大值 ≥.1s；mid 为 .01≤值<.1；low 为<.01。
- shared：至少一个合法CPU节点的实际在执行队列含≥2种全局阶段；从job.stage_id、owners或真实CPU callback请求恢复，不能用静态副本同节点替代真实竞争。

未出现的类别应报告未覆盖，不能补刷种子。这里的选样阈值与零GS描述性Replay `.05/.5s` 分组不同，两个协议分别登记，不混用。

每GS输出 28×32 的真实 dispatch_stage_node，以及逐节点在S决策前观察到的不同CPU阶段数峰值；明确是**决策时观测峰值，不是所有物理事件时刻的连续最大值**。暂停恢复通过state的`_selected_categories`继续，避免类别重复选择。快照前移除 sim.scheduler；hook/controller没有挂在sim其他字段上，防止保存完整模型进物理快照。

零GS测试覆盖固定P3源码100组精确对照、S动作保留、单次强制动作、错误fingerprint拒绝、原方法恢复、首次low分歧与类别不重复、P3无需神经网络前向；结果 `s_controls_zero_gs.json`。这些不是物理有效性证明，正式分叉仍须通过前态/外生身份/完整队列核验。

## 8. 可证伪的下一步判断

| 可疑机制 | 已有证据 | 尚缺什么 | 最小可证伪检查 |
|---|---|---|---|
| 先验相加结构使一部分排序偏移 | sum/max公式与真实分歧 | 哪种排序在共享物理下更好 | 固定后续策略，对真实分歧比较目标/其他请求总惩罚；若没有一致方向，不据此修改先验 |
| S缺少其他请求的系统信用 | stage-reward与请求链transition代码 | 外部性是否实质解释性能差 | 代表性分叉分别报告目标与peer；若总体差很小且没有反向外部性，不优先重做信用 |
| 高负载状态/经验覆盖不足 | Replay仅最近18GS、正式DS无截尾、高chosen压力尾部空缺 | 独立高压条件下是否错误排序增加 | 已登记压力分层反事实；若S依旧稳定且收益相当，应转向D/T交互 |
| 目标网络/小Q间隔导致不稳 | 约3%在线/目标选点分歧、小margin | 哪一排序更符合真实后继 | 同状态记录在线/目标及真实有限期后果；TD下降本身不作为晋级标准 |

本轮没有足够证据判定“只要再训练就会超过P3”，也没有证据判定“学习型S方向失败”。下一轮只应选择有物理因果证据支持的一项能力缺口；不能同时改输入、信用和网络后再把改善归给某一个因素。

## 9. 复现与保护

从项目根执行：

```powershell
python -m scripts.exp122_s_audit
python -m scripts.exp122_s_audit --supplement-only
python -m scripts.exp122_s_audit --formal-only
python -m scripts.exp122_s_audit --plots-only
python -m scripts.exp122_s_controls
```

首次全Replay命令若已有protocol会拒绝覆盖，复现者应先在新登记结果目录运行或只重绘现有证据。补充/正式日志命令只重算同一只读数据的派生统计，不执行物理GS。初次实际 census 源码备份 `executed_census_source.py` 的SHA与protocol一致；其后增加了补充统计与物理hook接口，补充协议独立记录新的脚本SHA，没有重写原逐条census。

输出均位于 `runs/results/EXP122/s_audit/`。`protection_after.json` 已证明四checkpoint、八个S相关源码/配置前后SHA一致；全部网络前后tensor摘要相同，参数grad为空、updates/version不变；无模型best/last写入。1344个历史DS compact文件SHA在`historical_failure_credit.json`。正式日志全读的前后SHA也相同。合并到EXP122主提交与GitHub发布由主研究员负责，本附件不独立提交代码。
