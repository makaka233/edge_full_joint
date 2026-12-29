# REBUILD192 · 在研交接

**状态**　独立环境开发，未验收。当前尚无可交付的正式模型。研究范围、证据和停止条件见 [协议](PROTOCOL.md)。本轮输出位于 [共享运行目录](../../runs/results/REBUILD192/)。上一版本未完成工作不续训。

## 精简审阅版

**L099**　[H7 结果与边界](H7_RESULTS.md) · [6144 回合原始曲线与共同验证](../../runs/results/REBUILD192/trajectory_h7_verified/evidence.png)。八条长流从 512 到 1536 次时延降 46.33%，第 1000 次曾失稳。首次自然平台未确认。单日对照增益不达标。联合时钟的[原生结清核查](STREAM_CLOSE.md)完成。

**L098**　[同臂真实分叉](../../runs/results/REBUILD192/stopcase_a/summary.json)与[486 条结清分支](../../runs/results/REBUILD192/complement_a/summary.json)证明单改停止不够。覆盖后某些高负荷行概率已近零，且双位置共同改变才可能改善。参见[请求长尾](TAIL_COST.md)、[风险分母](AFTER_ENTRY.md)、[阶段覆盖](CATEGORY.md)及 [H9 开发方案](H9.md)。

**L097**　[逐系统归一化对照](../../runs/results/REBUILD192/weighttest_b/summary.json)方向对后继系统的影响集中在少数源批。[H8 风险路径](../../runs/results/REBUILD192/laterow_a/summary.json)、[S 计时](../../runs/results/REBUILD192/eventmeter_a/)、[三时钟核验](CLOCKSCORE.md)均为开发检查，尚无验收证据。

**L096**　[同一起点的 74 条分支](../../runs/results/REBUILD192/interrupt_a/summary.json)中干预只解决当步，两个系统共 17/24 次随即复发。[48 系统追踪图](../../runs/results/REBUILD192/retention_all_a/evidence.png)及[原始时延分解](../../runs/results/REBUILD192/retention_all_a/requests.csv)。执行 `python -B -m research.REBUILD192.retention_all --out repeat_all`、`python -B -m research.REBUILD192.row_trace --out repeat_rows --at 48 512`。见[晚期更新对照协议](WEIGHTTEST.md)，8c873542 结果在 weighttest_b。

**L095**　[H6 末次复核、全部证据与复现命令](H6_RESULTS.md)和[完整曲线](../../runs/results/REBUILD192/trajectory_h6_verified/evidence.png)。固定 27 系统第 896→1536 次时延下降 16.12%，48 系统全量却升至 24.847 秒。两条 28 天失稳的部署在任意调度下都存在过万的物理缺口。H6 不通过。H8 重复长流物理一致，已单计。另见[同状态复验协议](INTERRUPT.md)。

**L094**　[热态分段账本](../../runs/results/REBUILD192/singleton_a/summary.json)中 38 个末位单副本段在最后选择前已经存在同阶段供给缺口。命令为 `python -B -m research.REBUILD192.singleton_audit --run h6_joint --first 897 --through 1240 --out singleton_repeat`。另见[步幅复演](GEOMETRY.md)、[简单对照](PLAIN.md)。H8 第 48 次长流有独立新增文件早于 Git 提交入清单，保留[原始目录](../../runs/results/REBUILD192/h8_dev_36_48/)和[重复目录](../../runs/results/REBUILD192/h8_repeat_36_48/)，须逐位一致才能归档。

**L093**　H5 末次[八条长流](../../runs/results/REBUILD192/h5_dev_36_1536/summary.json)全请求由第千次 606 毫秒反弹到 11984 毫秒，3/8 过万。另见 [H5 逐步影响](../../runs/results/REBUILD192/pressure_h5_1536/summary.json)和[1537 个预测器状态对账](../../runs/results/REBUILD192/field_check_1536/report.json)。H8 从 49fa8f7b 独立运行，首批与 H7 动作及全部物理记录相同，复核命令 `python -B -m research.REBUILD192.balanced_audit --through 48 --out repeat_balanced_0048`。

**L092**　[48 个独立系统的配对图](../../runs/results/REBUILD192/chart_retain_0896/paired.png)及[原始报告](../../runs/results/REBUILD192/retain_0896/summary.json)验证 H6 第 512→896 次 Actor 的独立贡献。46 个共同稳定系统均值下降 48.0%，双方积压均不超过 20 的 27 个下降 24.1%。随后[第 1000 次长期评估](../../runs/results/REBUILD192/h6_dev_36_1000/summary.json)仍有过万。复核命令为 `python -B -m research.REBUILD192.retention_figure --run retain_0896 --out repeat_figure`。另见 [H7 第 48 次审计](../../runs/results/REBUILD192/admission_review_0048/report.json)、[未覆盖阶段对照](../../runs/results/REBUILD192/rowmass_a/summary.json)、[H8 协议](H8.md)。[三时钟探针](../../runs/results/REBUILD192/s_clock_a/evidence_25gmn73x/summary.json) 用 `python -B -m research.REBUILD192.s_clock --run repeat_s_clock` 重现，人工小负荷及压力只验证计算。

**L091**　H6 千次确有非零位移，尚不能认定存在合格平台。[H6 真实训练曲线](../../runs/results/REBUILD192/h6_joint/curves_1031_8/returns.png)、[H7 早期曲线](../../runs/results/REBUILD192/h7_login/curves_105_8/returns.png)。[H6 极端影响](../../runs/results/REBUILD192/pressure_h6_1000/summary.json) 的末 100 批中，10 个严重回合贡献 98.21% 的真实成本，对应系统对贡献 4.38% 位移平方投影。命令为 `python -B -m research.REBUILD192.gradient_pressure --run h6_joint --through 1000 --block 100 --out repeat_pressure_h6`。[交叉项](../../runs/results/REBUILD192/crossnoise_a/summary.json) 方差比 0.557，删一批可到 1.367，未通过。复核见 [CROSS_NOISE](CROSS_NOISE.md)、[ROW_MASS](ROW_MASS.md)。

**L090**　[512 物理下界](../../runs/results/REBUILD192/frontier_a/evidence_jfpi7lol/summary.json) 和 [896 同外源实测](../../runs/results/REBUILD192/frontier_0896/evidence_ziaybgxs/summary.json) 中 24 个单日系统均改善，合计 795.133→432.476 毫秒。固定均匀 S 的 D 下界 176.139 毫秒，差额不等于可达收益。命令为 `python -B -m research.REBUILD192.frontier --run repeat_bound` 和 `python -B -m research.REBUILD192.frontier_next --run repeat_bound_896 --at 896 --short-only`。冻结强化学习与物理估计交叉见 [RETAIN](RETAIN.md)，本机采用 1 worker。[H3 与共享对照](../../runs/results/REBUILD192/shared_1536/report.json) 末次均未通过。H7 从 745a25f4 启动。

**L089**　[session_0512](../../runs/results/REBUILD192/session_0512/summary.json) 支持受管租户在首次部署前提供匿名会话数，空间配对价值尚不成立。独立[试验协议 H7](H7.md) 冻结于 55d9476f，含首次真实回合前如何生成并核验观测。接口 [login_replay](../../runs/results/REBUILD192/login_replay/summary.json) 和 [H6 交叉项试验](CROSS_NOISE.md) 不纳入训练。

**L088**　[首部署的四因素](../../runs/results/REBUILD192/origin_0640/summary.json) 见 [ORIGIN](ORIGIN.md)，两个面板均指向需求预报漂移。[首发过载](../../runs/results/REBUILD192/last_coverage_a/summary.json) 显示 H5 热态有完全不同的原因。`python -B -m research.REBUILD192.last_coverage --out repeat_last`。独立 [S 探针](../../runs/results/REBUILD192/s_proof_a/evidence_0vj6z2xx/summary.json) 由 `python -B -m research.REBUILD192.s_proof --run repeat_s_proof` 复现，尚未联训。[H3 简单对照曲线](../../runs/results/REBUILD192/h3_linear/curves_1536_8/returns.png) 保留所有原始回合。29ba89ea 新增限受管租户可用的[首步登录汇总](SESSION.md)诊断。

**L087**　[transfer_0512](../../runs/results/REBUILD192/transfer_0512/summary.json) 同源前缀 KL 匹配，7 个严重源和 12 个对照源的方向不同。[wire_0512](../../runs/results/REBUILD192/wire_0512/summary.json) 有线项放大八倍在 21/24 系统降低有线时延，但全请求时延仅 12/24 改善。各项均未通过。命令见 [TRANSFER](TRANSFER.md) 和 [WIRE](WIRE.md)。[条件贡献复核](../../runs/results/REBUILD192/components_h5_512/report.json) 的 340 个同前缀位置对中，移除 CPU 分量损失 7.142 毫秒，仅一组占四分之三。运行 `python -B -m research.REBUILD192.prefix_components --out repeat_components`。后续首次部署诊断见 [7e2b3696](ORIGIN.md)。

**L086**　[第 512 次 H6 长期](../../runs/results/REBUILD192/ensemble_review_05/report.json)计 0.806 秒，最高积压 4,942。相比 384 次两个单日面板继续下降 32.69%、18.16%，但 640 次均回升。[H5 第 1000 次长期](../../runs/results/REBUILD192/h5_duration_review_04/report.json)计 0.606 秒，最高积压 3,542，随后第 1024 次单日仍有失败。两组均未验收。H6 的 [五项独立干预](../../runs/results/REBUILD192/dep_0512/summary.json)均未达到预登记条件。[H5 的条件反转](../../runs/results/REBUILD192/prefix_cross_h5_512/summary.json)中，两侧位置偏好同时正确仅 17/68。H6 前 512 次有 27/132 个严重回合在首次出现问题的两小时步中存在[任意调度下的必要算力缺口](../../runs/results/REBUILD192/assignment_0512/summary.json)。复算 `python -B -m research.REBUILD192.assignment_floor --out repeat_assignment`。[H5 失败影响](../../runs/results/REBUILD192/impact_review_h5/summary.json)、[S 采样验证](../../runs/results/REBUILD192/s_entropy_a/summary.json)与[接口核对](../../runs/results/REBUILD192/compact_interface_a/report.json)均为开发证据。

**L085**　[第 384 次检查](../../runs/results/REBUILD192/ensemble_review_04/report.json) H6 的 24 个单日系统中 21 个优于第 256 次。两组均无积压过万及额外结清超过 900 秒，合并 1.113 秒。第二组 755→673 毫秒、10/12 改善。[14,000 以上时段的 CPU 核验](../../runs/results/REBUILD192/cold_load_0256/summary.json)揭示冷态预报失察和暖态有预警仍过载并存。[H3 真实影响](../../runs/results/REBUILD192/impact_review_h3/summary.json)显示失稳反馈降低后继全请求均值，但没有降低过万频率。[反序例](../../runs/results/REBUILD192/ordering_a/report.json)否证逐系统单位化一般保向的说法。复现命令为 `python -B -m research.REBUILD192.impact_audit --run impact_h3 --out repeat_impact_h3` 和 `python -B -m research.REBUILD192.ordering --out repeat_ordering`。后续登记见 [980e1865](DEPENDENCE.md)、[ecc32b1a](PREFIX_CROSS.md) 和 [d76613cd](COMPACT.md)。

**L084**　同一组 8 个全新开发系统各 28 天、共 240,524,479 个请求。[H5](../../runs/results/REBUILD192/h5_duration_review_03b/report.json) 第 48 到 512 次从 17.004 秒降至 2.138 秒，过万 6→1，但两个单日组第 512 次均落后于 H3。[H6 第 48 次](../../runs/results/REBUILD192/ensemble_review_02/report.json) 4.017 秒，过万 2/8。独立 [S 成本实测](../../runs/results/REBUILD192/s_cost_a/summary.json) 的固定调度、神经采样、再加流式梯度分别每阶段 1.159、2.215、2.569 微秒，含真实事件演进。命令为 `python -B -m training.deployment study192 dispatch --run s_cost_repeat`。后续 [真实更新干预](IMPACT.md) 见 2b3771d4，S 测量及 H6 核验见 1eeba1a1。当前只验证了成本和部分学习趋势。

**L082–083**　H3 已从零跑完 1,536 次更新，6,144 个回合，73,728 张真实部署，64.41 亿次请求执行。实耗 101.40 分钟。[全量原始回合和 8 次更新窗口](../../runs/results/REBUILD192/h3_duration/curves_1536_8/returns.png)与[共同场景](../../runs/results/REBUILD192/h3_duration_review_10/checkpoints.png)均保留极端失败。最后 128 次更新回合中位时延降到 377 毫秒，但过万的 69 个回合占成本 99.498%。长期末次 6/8 失稳，不能验收。H5、低维对照和 [H6](H6.md) 独立训练中，尚未做正式盲测。

| H3 更新 | 单日面板一均时延 s | 单日面板二均时延 s | 28 天均时延 s | 长流过万系统 | 长流过万时段 |
|---:|---:|---:|---:|---:|---:|
| 512 | 6.49 | 0.99 | 84.00 | 4 | 67 |
| 1536 | 170.43 | 50.37 | 912.98 | 6 | 220 |

两组单日分别 12 个系统，长期 8 个系统，每检查点完整 240,524,479 次请求。[边界核算](../../runs/results/REBUILD192/h3_final_a/summary.json)中，两次在 2,688 个同期内共有 2,179 个起点及全部帧末积压均不超过 20。计入在途请求跨步延迟的保守界后，其中 2,169 个支持按到达时段分组的时延至少降低 10%。这个事后子集只覆盖 74.98% 请求。没有任何一个系统满足两次全程积压均不超过 20，不能把该子集当作正式性能。长期失稳与低积压时段的持续进步同时出现。[第 512 次低维对照](../../runs/results/REBUILD192/shared_0512/report.json)长期均值为 33.47 秒，4/8 过万。完整模型未证明长期优势。

[H5 早期失稳](../../runs/results/REBUILD192/h5_failure_a/summary.json)与[必要工作量](../../runs/results/REBUILD192/load_floor_a/report.json)表明 79 个首步过万样本中至少 31 个可由本次实际部署下 CPU 工作量证明超过一万个。448 个系统的全局放松未能证明系统本身无法承载，也不保证必有稳定部署。[独立复演](../../runs/results/REBUILD192/bracket_audit_a/report.json)在 64 个开发系统中用真实历史需求的业务波动分布改变条件计算，49 个系统优于单点需求。合计收益 57.11%，其中 83.04% 来自至少一侧过万的配对。只是一次冷启动干预，不代表 H6 能够学会。版本 0feeb0ca、fe993b12、651c01cb。命令见 [冷启动协议](BRACKET.md)及 [H6 协议](H6.md)，离线脚本为 `python -B -m research.REBUILD192.h3_final --out repeat_h3_final`、`python -B -m research.REBUILD192.gradient_pressure --run h3_duration --through 1536 --block 128 --out repeat_pressure`。

**L081**　[H5 第 48 次检查](../../runs/results/REBUILD192/field_check_0048/)和 H3 采用同一组 240,524,479 个外部请求，8 个系统的 28 天平均时延均降低，加权 362.56 → 17.00 秒，仍有 6 个系统过万。第 96 次单日复核两组变化方向不同。仅是开发检查，未达到可靠性要求。首批相同初始状态、首批完整物理轨迹和之后 97 个需求预测器及其优化器已匹配。来源 ca428a7d、f41883f1，见 [验证](../../runs/results/REBUILD192/field_check_0096/)。

614639b8 [旧请求转移](../../runs/results/REBUILD192/cascade_a/summary.json)显示 H3 第 1000 次系统 42 连续 16 步把重阶段留到最后且只生成一个副本。稍后 5 步同一有向链路上仅这一批旧请求的阶段间流量下界已超过供给。系统 37 有 CPU 失稳却未发生链路过载。[同外源历史重放](../../runs/results/REBUILD192/history_shift_a/summary.json) 的 15 个晚期失稳起点，受损业务预测全部比第 512 次更准。预测精度不足以保证部署质量。[冷启动干预](START.md) H3 第一臂完成，128 个系统仅把总量分到各接入点后有 114 个总成本相同。H5 仍在独立训练。复核命令为 `python -B -m research.REBUILD192.cascade --out cascade_a` 和 `python -B -m research.REBUILD192.history_shift --out history_shift_a`，已存在的输出请指定新名称。

**最近进展，L080**　H3 前 1000 次均为真实非零更新，实际 48,000 张矩阵，4,192,534,342 次请求执行，重放最大误差 5.29×10⁻¹⁴。独立长期开发复测 6/8 严重失稳，均时延 968.227 秒，比第 512 次显著退化。[共同检查点](../../runs/results/REBUILD192/h3_duration_review_07/checkpoints.png)包括第 1152 次，训练有改善亦有真实退化，不能认定可靠承载、自然收敛或摆脱早期平台。H3 的独立低维对照已在最初 256 批验证 257 个需求估计和优化器状态一致，开发性能各有胜负。另起的 [H5](H5.md) 是单项读出干预，不借用任何模型。长程验收仍未通过。

**迄今仍未达到可靠承载**。192-C 已证实在两组帧末积压均不超过 20 个时，使用历史需求分布的诊断策略相对仅使用总量的同结构策略，按系统配对中位改善 16.46%。各业务总量已解释多数改善，尚无额外时空联合学习证据。开发试训 D5c 仍有 32/192 回合出现严重积压。H1 在 8 个 28 天新系统上，学习 Actor 比冻结对照从 6.272 秒降到 0.861 秒，仍有 1 个过万。H2 移除指定符号后仍能学习，但另外 12 个开发系统有 5 个过万。H3 正在独立从零做 1536 次更新的时长检查。首次进入平台至少在 1000 次实际更新后才满足时间条件，48、256 次检查均不能验收。

### 第 512 次更新的长期风险

9160fe63 的 H3 使用新种子从随机权重开始，和 H2 完全隔离。各步代表 2 小时，回合 12 步，真实 4 回合一批，Actor 一次更新，外源按两组配对，结清后不跨系统传递状态。已核验的开发面板见 h3_duration_review_04 和 ledger_h3_duration_512_128.json。两个单日面板每组 12 个独立系统。长期面板 8 个另外的系统各 336 步，每个检查点 240,524,479 条真实请求。

| 更新 | 第一组均值 s | 第二组均值 s | 单日过万系统共计 | 28 天均值 s | 28 天过万系统 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1248.781 | 867.982 | 17 | — | — |
| 48 | 637.890 | 128.791 | 11 | 362.562 | 8 |
| 96 | 59.936 | 7.448 | 2 | — | — |
| 160 | 44.193 | 18.957 | 3 | — | — |
| 256 | 32.883 | 11.995 | 3 | — | — |
| 384 | 16.456 | 1.770 | 2 | — | — |
| 512 | 6.490 | 0.988 | 0 | 83.996 | 4 |

累计 2,130,859,394 次训练请求执行，304/2048 回合帧末过万，原始梯度平方和的 99.954% 来自至少有一个严重回合的对。逐对单位化后这些对的实际位移平方投影占比 21.68%，不能据此推断对行为和后续收益影响同样低。训练有明显进展，尚不满足可靠承载，不能据此验收稳定后优化或自然平台。

* e2ae8607 [H4](H4.md) 同种子另起训练，96 次耗时 450.71 秒。h4_dev_0 与 h4_dev_24 相对原组各赢 10/12，但全请求均值分别为 5.697 对 59.936、13.143 对 7.448 秒，后一面板过万从 0 增至 1，不能采纳。
* 5b7d6074 [交叉实验](CROSSED.md) crossed_a 固定状态，同一批自主部署以四条外源排序再独立四条评价，均时延 276.828 降至 85.357 秒。实现依赖额外仿真，未作为训练信息。c37da778 [风险诊断](UNCERTAINTY.md) risk_a 的联合波动、固定比例只变总量、平均负载分别 75.925、46.245、115.482 秒，尚无联合波动增量证据。
* [条件化消融](COLLAPSE.md) collapse384 和 collapse512 均精确复演两面板。第 512 次，基础偏好和动态系数一起取跨单元均值使 24 系统合计 3.898 升至 14.123 秒，但保留每业务总量只抹掉接入点差异仍约 3.898 秒。第 384 次条件化对单系统效果不一致。冻结扰动不能替代 780a1bf6 [独立 30 参数对照](SHARED.md) 的从零训练。
* speed_solo_a 全账本逐项相同，单独编译的快路降低环境耗时 33.69%。pipeline_solo_a 两侧各 51,354,484 请求，12 对真实更新 11 对更快，动作、梯度、检查点一致，总耗时 50.10 降至 44.45 秒。有效源码快照见运行记录和 07ff0218，原实验中途不换库。版本混用核查见 compatibility.py 及 h3_compat_96。快路尚未用于两组 1536 次试验。

### 512–896 的能力分化

h3_duration_review_05、h3_dev_0_896、h3_dev_24_896。两个单日面板第 640 次均值 169.435 和 3.879 秒，768 次 63.420 和 0.494 秒，896 次 8.421 和 0.439 秒，帧末过万系统合计 2、2、1。896 次中位数 0.397 和 0.444 秒。训练第 641–768 次的全请求均值 268.678 秒，回合中位 0.563 秒，61 个严重回合贡献 99.39% 驻留面积。只看有界读数会严重低估退化。[原始回报](../../runs/results/REBUILD192/h3_duration/curves_910_8/returns.png)和[训练过程](../../runs/results/REBUILD192/h3_duration/curves_910_8/training.png)是当时保存的固定快照。独立共享系数对照的最初 49 个需求网络与优化器状态匹配，详见 shared_0048。

* long_loss_a 从已有账本还原 8 条长流。512 次首日占总驻留面积的 0.19%。7 段帧末过万起点均发生在首日以后，最重资源为 CPU，主导工作量的阶段只有一处副本，部署完成时可估计的负荷已超过供给。2,220 步有某行单副本，1,864 步所有帧末低于 20。物理风险不能按副本数独立判定。
* [同起点复演](FORK.md)（8b223c07，fork512_a）每个失稳现场用原状态分出 64 条独立部署路径，原始分支另存。四起点分别 5、18、28、63 次再次过万。四个原始 STOP 时受影响阶段仍有 19、3、23、2 个合法新位置。条件风险与剩余空间依情况差异很大。步成本为当前及继承请求尚待发生的驻留面积除以本步新增请求数，末帧后完全排空。
* [交叉替换](DRIFT.md)（a613c81e，drift_a）六个有历史的现场，固定其余组件，仅把 512 的 Actor 换至 640，六个系统各四种条件下每组 16 臂的平均成本均恶化。三个冷启动现场固定其他组件仅换需求预测，12 个条件也都变差。所选状态有事后偏差，不能把这些条件当作独立泛化样本。
* [响应核验](response_audit.py)（response_a）第 42 号系统第 12 臂仅 1.122 秒、峰值 42，第 58 臂 24,127 秒、峰值 88,825，原 CPU 响应和却分别最高和最低。代入事后实际到达率和平均供给仍反序。由回归 Gram 矩阵得到训练样本负荷上界 7.907，重采样 256 臂中受损阶段首副本有 108 臂超出这个上界。该和没有直接决定动作。必须区分观测、表的外推、策略使用及长期信用。
* pressure512 与 [复核脚本](gradient_pressure.py) 核对 513 个检查点。第 385–512 次严格双臂帧末不超 20 的 83 对中，直接合并两个系统的梯度会与其中 21 对方向相反，逐对单位化后为 0。两对都严格稳定的批次只有 16 个。位移变小或同批内积改善不证明跨状态收益。

### 千次更新和物理反证

ledger_h3_duration_1000_100.json 与 pressure1000。第 1–100、401–500、901–1000 批各 400 回合。全请求加权均值为 366.204、47.301、749.081 秒，回合中位数为 36.220、0.691、0.454 秒，帧末严重回合分别为 152、24、60。最后一个区间严重回合占原始成本 99.743%。只用回合中位数或有界展示会遗漏这项失败。h3_dev_36_1000 最高帧末 932975 个，长流中系统 36 与 43 改善至 0.499 和 0.344 秒，42 退到 4290.354 秒，所有系统纳入。

01ba6d70 [冻结干预](COVERAGE.md) 在 9 个实际起点各 16 个随机键和两组一昼夜开发系统上复演。coverage_a 中，6 个带历史现场都改善，按工作量读出的分支帧末过万从 82/96 降至 16/96，全部剩余过万来自在部署前已有 49584 个未完成的同一状态。3 个冷起点均值反而升高。第一组完整一日平均 63.420→0.562 秒，第二组 0.494→0.542 秒。第一组中位数也从 0.486 升到 0.524 秒。合法分数跨度最大 1089，17 个线性指数为零，实际采样全程采用对数竞争，不裁剪这些行为；统计上其出现概率可能极低，仍须验证探索有效性。首次覆盖单独重标定与工作量读出联合，在 42 现场比单独用工作量更差。未采用机械叠加。

ca428a7d cap_bound_a 核验 8 个 28 天系统的所有请求数量、实际输入倍率和供给，在不受竞争及部署限制下，每个请求在出生帧和下一帧的资源峰值上松弛串行链。若运行超过后续一帧，至少已发生 900 秒；逐请求取与 900 秒的较小值，仍为下界。两帧松弛为 180.335 毫秒，全程取峰值为 150.283 毫秒。放松了争用和部署，不能认定前者可达。复现命令 `python -B -m research.REBUILD192.cap_bound --out cap_bound_b`。

shared_0256 首次审核拒绝新增命令分支的版本差异。ca428a7d 的严格 Git 内容核查只允许控制组入口添加其他实验，重新按 shared_0256_b 审核全 256 批。e0c79a93 的 queue_a 串行派发随后预登记的 54 组评估，按状态完成而非墙钟时间安排。每次只读取固定的已提交检查点，无训练或恢复入口。每组运行证据在独立目录，队列写入命令、进程、状态与指纹。使用主入口 `python -B -m training.deployment study192`。

## 版本与物理证据

主程序为 `python -B -m training.deployment study192`。分支 `rebuild/REBUILD192`。场景随机域、真实连续物理时钟与精确掩码见 [协议](PROTOCOL.md)，业务来源、标定边界见 [物理依据](PHYSICS.md)，活动、装载和接入规划分别见 [活动](ACTIVITY.md)、[激活](ACTIVATION.md)、[容量规划](PROVISION.md)。系统注册人口、拓扑、节点与服务异构参数均从指定随机域重新生成，绝不拼接。统一 S 按本阶段已装载位置等概率指派，若所需镜像尚未就绪则在目标处等待。D 独立外部间隔 2 小时，联合任务中 T 可在各相同机会保持原部署。每 15 分钟外源统计，事件和连续资源分配不按统计块离散完成。外部到达停止后结清全部在途工作。

| 开发检验 | 结果 | 原始数据目录 |
|---|---|---|
| 105e416e 终端活动，四路共同 28 天 | joint 3.360 s、flat 205.477 s，过万分别 2、4 个系统，完整共同未过载 0 个 | active_joint_b、active_flat_b |
| 0377358c 冻结失败重放，单步自然结清 | 800 两个单增均改善，双增积压 10915 变 64。802 一个新增即从 31964 降至 12 | matched_failure_b |
| ebd9bc43 按建网时信息规划无线接入 | 800 接入下界 761 变 7.48 ms，另三系统不变。四路全请求均时延仍达 2.560 s，另两次计算和链路过万均保留 | provision_joint_c、access_floor |
| ebd9bc43 48 个新系统 192 组同状态短分支 | 共同未过载 44 系统中 40 胜，中位 21.62%，额外轻载口径 45 系统中 42 胜。不可当完整流性能 | branches_c/contrast.json |

## 完整试训记录

初始机制、梯度及奖励口径见 [D0](D0.md)，另见单因素对照 [D1](D1.md) 和 [D2](D2.md)。同一新随机初始化种子 192911，配对独立重训，不继承。每组 96 个不同在线系统，每系统 2 条独立采样轨迹，48 次更新，固定 12 步短回合，每组 2304 张部署、203575660 个请求（同外源两次执行）。各回合在同一系统内保留在途状态并自然结清。

| 版本 | 全量加权均时延 | 过万回合 | 平均副本 | 总墙钟 |
|---|---:|---:|---:|---:|
| 4fbb2e9c D0 | 50218.07 s | 188 | 203.58 | 176.51 s |
| 7ac02dd7 D1 | 711.66 s | 118 | 101.42 | 163.86 s |
| 43c11e11 D2 | 638.87 s | 100 | 108.14 | 155.45 s |
| 63fc2480 D3 | 2030.94 s | 101 | 96.15 | 138.85 s |
| 10483394 D4a | 528.45 s | 65 | 97.43 | 178.35 s |
| 10483394 D4b | 930.82 s | 46 | 60.89 | 160.23 s |
| 3ea026f3 D5a | 497.88 s | 48 | 77.67 | 149.34 s |
| 71ac379d D5b | 259.01 s | 37 | 72.68 | 165.55 s |
| 71ac379d D5c | 113.11 s | 32 | 76.45 | 169.39 s |

### 后续检查

[D3](D3.md)、[D4](D4.md)、[D5](D5.md) 依次检查已有副本分流、拟合响应尺度和预测。各自证据位于小写版本名加 _fresh 的目录。九组重放最大误差 <6e−14。D5c 过万回合占 97.43% 的原始成本。仅把回合读数变有界或限制某次更新范数都无法证明训练已摆脱支配。D5b 在 matched_d5_log 的 12 个共同开发系统上，8、24、48 次全量分别 29.019、0.372、1.307 秒，后段反转。D5c 对应为 42.77、18.03、18.42 秒。dev_long5 为另外四个系统各 336 步自然结清，两组各执行 104580869 次请求，D5b 401.14 ms，D5c 508.48 ms。均无帧末过万，后者仍有请求超过 1189 秒。

matched_d5 首次核验因线性权重下溢失败，原样保留。b82d66bd 改用对数值并记录异常，旧采样器的有限尾部仍有极小概率支持限制。D0–H1 有固定成本方向，属于混合策略诊断。5ea49ca8 [H1](H1.md) 和 0b35f68c [H2](H2.md) 为新的独立机制试验。H2 使用可延伸随机字，数值具有有限精度。重放相符不证明极罕见动作易探索。

[联合干预](TARGETED.md) 的 joint_rescue 中，系统 7 同一真实起点，A、B、AB 的全日时延分别约 135、148、29 秒，基准约 839 秒。三处同时变化当期改善却令全日回升至约 356 秒。部署价值会随联合选择和后续重部署改变。未证明两个单独有害动作联合有益或策略已学会这一能力。

D0 的 2256 张非首批矩阵中有 2251 张直到最后一个动作才首次覆盖全部阶段。第一份副本与后续分流按物理响应差直接跨阶段比较会惩罚未被覆盖的大工作量阶段。D1 保持每个阶段的概率质量，只在同阶段内使用差值定位置。D2 用实际进入节点和有向链路的工作及原有工作量拟合，而非让需求预测错误长期改变拟合横坐标。三组均未解决失稳。

前三组最大选中动作对数概率重放误差小于 8e−15。小型枚举中真实原始梯度误差 2.66e−15，实际每系统单位化改变期望方向。D0 自然结清单独贡献约 71% 原始成本。回合有界读数 −D/(1+D) 接近饱和，不能作为优化成功证据。详见 learningcheck。全量原始与窗口 8 曲线均在各组 curves_48_8/，保留每次权重、所有采样路径、物理账本、命令行、文件哈希和版本。实验输出不提交 Git。

## 复现

根目录运行，限制 OMP、MKL、OpenBLAS 为单线程，工作单元按命令并行。复现给出新的输出名，已有目录禁止覆盖。物理试验原始命令见各自 run.json。旧版本的数值复核必须使用对应提交，不得续训。

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_bound192.py tests/test_activation192.py tests/test_prefix192.py tests/test_forecast192.py tests/test_learning192.py
python -B -m training.deployment study192 branches --planned --run repeat_branches_c --start 1000 --systems 48 --workers 4
python -B -m training.deployment study192 learn --run repeat_d2 --seed 192911 --steps 12 --pairs 2 --updates 48 --workers 4 --factor --metered
python -B -m research.REBUILD192.learning_curves --run repeat_d2 --window 8
```

D1 去掉 --metered，D0 再去掉 --factor。以上命令用于复现本轮在研版本。主程序不提供从检查点恢复训练的开关。各比较只适用于开发阶段，不作验收依据。

## H1、H2 已完成机制证据

| 对照 | 物理证据 | 适用边界 |
|---|---|---|
| H1 从零 256 批，学习 Actor vs 冻结随机 Actor。各 1024 回合、12288 张矩阵 | h1_full、h1_frozen 全训练均值 36.929 vs 41.143 s，帧末过万 95 vs 122 回合。墙钟 945.52 vs 1063.34 s | 两组都更新需求和响应，均带有手定方向 |
| 两组末次，共同 8 个新系统，分别 28 天自然结清 | h1_long 每组 233017305 请求，860.71 vs 6271.99 ms，过万 1 vs 6。按系统配对差值 −5.411 s，重抽 95% 区间 [−9.241,−1.885] | h1_paired_final 单种子，完整组仍有 14946 峰值边界。h1_dev 的 12 个一天系统另计，末次 352.70 vs 1235.20 ms |
| h1_behavior_a 第 65–128 次内 256 条训练轨迹全部逐字段复演，独立审计 128 个新系统 | 14/128 源对任一臂过万，占面积 94.31%、有界读数绝对值 25.24%、原始梯度平方和 99.96%、实际步长平方的内积份额 13.31% | 单步改变 72 张部署。全量 −37.811 s，按更新重抽 95% 区间 [−114.453,+0.031]。第 94 次一个样本解释净收益 98.23%。不得把方向份额视为长期真实贡献 |
| H2 自主带符号 Actor，48 批 | h2_signed 195477006 请求、192 回合。全量 168.50 s，前后各 32 回合 397.86→36.02 s。共 59 回合过万，耗时 233.32 s | h2_dev 12 个共同系统末次 137.88 s，重置 Actor 634.94 s，清零响应 1109.22 s。无可靠承载 |
| h2_inspection_b 成本分解 | 末次 CPU 137.377 s，有线 0.444 s、接入及镜像各约 0.032 s。6 个首步 CPU 局部超容系统占总驻留时间 90.46% | measured 带入既有工作和末步结清的下游负荷，只有逐期 exposure 是真实分段驻留面积。完成时回填的阶段累计耗时不能当作本期独立产生的成本 |
| h2_cv_a 以冻结 Actor 做 4 系统 800 次 2 h 自然结清 | 按各前缀实测响应差或仅行内差构造带全合法项补偿的零均值对照，每系统 40 对估系数、60 对留出。合计方差迹比 1.0184 和 1.0207 | 数学核对通过，未见稳定降方差，不采纳两种校正。仅检验一次冷起点 |
| 618de45d [冷起点对照](COLD.md) | census_a 的已用 12 系统原始 137.88 s、注册分布 117.37 s。新增 12 系统 118.05→233.78 s，过万 4→5 | 单纯补登记信息未过。按区估计与同总数均分的 24 条路径相同，详见 [H4](H4.md) |

H3 从零独立种子、版本 9160fe63，按 [H3](H3.md) 运行。H4 为独立对照。首轮平台核查代码见 77e9008b，已测早平台、迟发失稳、证据不全、恢复反转等反例。数据不全不验收。各图保留未裁剪回合，时间窗口为 8 批。原始面积、负平均时延和有界诊断分别标识。

### 复核入口

原始命令、SHA、动态库标识与源码哈希见各在线实验 run.json。以下离线复算使用新目录，项目根目录运行。物理实验先完成对应的独立训练。

```powershell
python -B -m research.REBUILD192.paired_runs --out repeat_paired --dev h1_dev --dev h1_long
python -B -m research.REBUILD192.behavior_effect --run h1_behavior_repeat --workers 2
python -B -m research.REBUILD192.signed_audit --fit h2_signed --dev h2_dev --name h2_inspection_repeat
python -B -m research.REBUILD192.paired_cv --run h2_cv_repeat --workers 2
python -B -m training.deployment study192 census --run repeat_census --workers 2
python -B -m research.REBUILD192.sensitivity
```
