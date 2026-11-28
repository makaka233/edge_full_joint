# EXP090 长期目标对齐与日尺度价值验证

状态：registered。更新时间：2026-11-29T01:41:15+08:00。无新T模型，D/T/S更新全部0；只使用四条已见开发世界。

## 先回答研究问题

1. 固定策略在epsilon=[0,0.5%,1%,2%]四列的全世界可行性：

|策略|0|0.5%|1%|2%|

|---|---|---|---|---|

|2h|True|True|True|True|

|24h|False|True|True|True|

|keep|False|False|False|False|

|A|True|True|True|True|

|B|True|True|True|True|

这是新任务的任务均值/可靠性口径；未把EXP089旧协议2/4改判。P99仍显示，旧13.00的24h P99约+1.2878%仍未过历史门槛。A与2h完全重复，不增加独立样本数。

4. 真实Replay长龄覆盖（每种子4008事实/250分支/125独立配对；抽样曝光来自994×64原索引，没有更新）：

|种子/集合|n|年龄最大h|≥24h|≥48h|≥72h|>24h|≥24h抽样曝光/总曝光|

|---|---|---|---|---|---|---|---|

|20261113/factual|4008|110.0|247|89|37|224|2524/59937|

|20261113/branch|250|92.0|12|4|2|12|91/3679|

|20261113/pair_openings|125|92.0|6|2|1|6|91/3679|

|20261113/all_replay|4258|110.0|259|93|39|236|2615/63616|

|20261117/factual|4008|110.0|339|115|39|307|3872/59956|

|20261117/branch|250|84.0|20|8|2|18|289/3660|

|20261117/pair_openings|125|84.0|10|4|1|9|289/3660|

|20261117/all_replay|4258|110.0|359|123|41|325|4161/63616|

真实布局年龄由实际矩阵历史重建，no-op不重置；命令年龄另存完整分位数/阈值/世界覆盖及曝光，绝不把两臂前状态当两次独立访问。

5. 53维有总量、短期/anchor漂移、压力分布、队列摘要、成本和两类年龄，但不保留4×10联合需求及其增量，也不保留瓶颈阶段/节点身份和12槽历史。开口另存这些影子字段，不进入任何策略。8点不足以证明状态不可学或足够。

6. 主后继方向将在全部预算内结果完成后依据完整世界及24/48h分项决定；本轮不会自动实施新目标、数据采集或网络。

7. 计划上限1872主GS+96秒尾部；固定八点的实际计划见opening_manifest.json；中断/恢复重复也计入physical_budget.json。最终独立流未打开。

## 目标与统计合同

资源目标=完整世界holding+初始部署+后续switch。holding_rate_per_hour=原holding_weight/2=0.04，乘归一化footprint与2h等于旧每GS费用；不是能耗/货币，也不乘300。原switch_weight=0.04、removal_ratio=.25，所有容量与计价保持原值。

完成任务均值按真实有限终点完成请求汇总；cohort原截止内完成均值另列。全请求惩罚与P95/P99直接从每个请求原绝对截止评分，不平均各槽P99。期末晚完成不会删除原截尾。分子/分母与可知时间导出cohort_statistics.json；sum(delay_sum−L_budget*N)可用于以后目标，但本轮未训练它。

epsilon四列是本轮事前开发分析网格，不是已确认SLA；基础可行性含完成/惩罚均值、截尾率、dropped、末端残留不增。P99差、原severe≤−20、积压作为完整诊断；原含P99/severe的1%历史判定并列。主结果未折扣；原Reward/period_mean/gamma=.99折扣回报仍保存，不替换为主任务均值。

持续平均成本需要长期到达权重/时间归一化及真实状态连续性；本轮14天有限终点仅是有界测量，不能据此把DDQN gamma直接改1或宣称平均成本收敛。24s代表窗口不是完整7200s事件等比例仿真。EXP086仅三个24/48/96s短片段及age8诊断，不能推出所有队列/时域等价，本轮只归档未重跑。

## 已有策略完整世界结果

|世界/策略|Reward|任务E2E/惩罚E2E|P99|holding/初始/switch/总费|变化/R/no-op|截尾/drop/terminal/severe|ε可行|旧1%性能/基本|

|---|---|---|---|---|---|---|---|---|

|validation.20261113.00/2h|-6.7663767|0.669004854/0.669004854|1.176656553|42.789906/0.124007/1.544474/44.458388|167/167/0|0/0/0/0|1/1/1/1|True/False|

|validation.20261113.00/24h|-6.7689263|0.670648818/0.670648818|1.191810095|42.700771/0.124007/0.227498/43.052277|13/13/0|0/0/0/0|0/1/1/1|False/False|

|validation.20261113.00/keep|-6.7717161|0.673157214/0.673157214|1.231584005|41.666487/0.124007/0.000000/41.790494|0/0/0|0/0/0/0|0/0/1/1|False/False|

|validation.20261113.00/A|-6.7663767|0.669004854/0.669004854|1.176656553|42.789906/0.124007/1.544474/44.458388|167/167/0|0/0/0/0|1/1/1/1|True/False|

|validation.20261113.00/B|-6.7637094|0.668966962/0.668966962|1.176812710|42.787121/0.124007/1.414097/44.325225|130/130/0|0/0/0/0|1/1/1/1|True/True|

validation.20261113.00可行后费用排序（不等于严格Pareto支配）：{'0.0': ['B', '2h', 'A'], '0.005': ['24h', 'B', '2h', 'A'], '0.01': ['keep', '24h', 'B', '2h', 'A'], '0.02': ['keep', '24h', 'B', '2h', 'A']}。严格四维被支配关系：{'2h': ['B'], '24h': [], 'keep': [], 'A': ['B'], 'B': []}。逐世界最优仅为回顾参照，不拼成在线方法。

|validation.20261113.01/2h|-6.4278016|0.616547812/0.616547812|1.080038788|44.731802/0.132028/1.524066/46.387896|166/167/1|0/0/0/0|1/1/1/1|True/False|

|validation.20261113.01/24h|-6.3959765|0.614559166/0.614559166|1.068807960|44.731227/0.132028/0.264298/45.127553|13/13/0|0/0/0/0|1/1/1/1|True/True|

|validation.20261113.01/keep|-6.4623598|0.622787901/0.622787901|1.073367010|44.361460/0.132028/0.000000/44.493488|0/0/0|0/0/0/0|0/0/0/1|False/False|

|validation.20261113.01/A|-6.4278016|0.616547812/0.616547812|1.080038788|44.731802/0.132028/1.524066/46.387896|166/167/1|0/0/0/0|1/1/1/1|True/False|

|validation.20261113.01/B|-6.4240201|0.616443953/0.616443953|1.077662811|44.698932/0.132028/1.270833/46.101793|117/118/1|0/0/0/0|1/1/1/1|True/True|

validation.20261113.01可行后费用排序（不等于严格Pareto支配）：{'0.0': ['24h', 'B', '2h', 'A'], '0.005': ['24h', 'B', '2h', 'A'], '0.01': ['24h', 'B', '2h', 'A'], '0.02': ['keep', '24h', 'B', '2h', 'A']}。严格四维被支配关系：{'2h': ['24h', 'B'], '24h': [], 'keep': [], 'A': ['24h', 'B'], 'B': ['24h']}。逐世界最优仅为回顾参照，不拼成在线方法。

|validation.20261117.00/2h|-6.4380614|0.639267876/0.639267876|1.157072477|44.756870/0.133060/1.646813/46.536743|165/167/2|0/0/0/0|1/1/1/1|True/False|

|validation.20261117.00/24h|-6.4370790|0.639503966/0.639503966|1.153905707|44.902340/0.133060/0.306831/45.342231|13/13/0|0/0/0/0|0/1/1/1|True/True|

|validation.20261117.00/keep|-6.5544951|0.652430499/0.652430499|1.168515999|44.708155/0.133060/0.000000/44.841215|0/0/0|0/0/0/0|0/0/0/0|False/False|

|validation.20261117.00/A|-6.4380614|0.639267876/0.639267876|1.157072477|44.756870/0.133060/1.646813/46.536743|165/167/2|0/0/0/0|1/1/1/1|True/False|

|validation.20261117.00/B|-6.4380614|0.639267876/0.639267876|1.157072477|44.756870/0.133060/1.646813/46.536743|165/167/2|0/0/0/0|1/1/1/1|True/False|

validation.20261117.00可行后费用排序（不等于严格Pareto支配）：{'0.0': ['2h', 'A', 'B'], '0.005': ['24h', '2h', 'A', 'B'], '0.01': ['24h', '2h', 'A', 'B'], '0.02': ['24h', '2h', 'A', 'B']}。严格四维被支配关系：{'2h': [], '24h': [], 'keep': [], 'A': [], 'B': []}。逐世界最优仅为回顾参照，不拼成在线方法。

|validation.20261117.01/2h|-6.7988037|0.669526313/0.669526313|1.143706498|42.328451/0.123050/1.473362/43.924864|164/167/3|0/0/0/0|1/1/1/1|True/False|

|validation.20261117.01/24h|-6.8003149|0.670147514/0.670147514|1.151426141|42.411296/0.123050/0.292567/42.826914|13/13/0|0/0/0/0|0/1/1/1|True/True|

|validation.20261117.01/keep|-6.8762498|0.679230349/0.679230349|1.129588823|41.344911/0.123050/0.000000/41.467961|0/0/0|0/0/0/0|0/0/0/1|False/False|

|validation.20261117.01/A|-6.7988037|0.669526313/0.669526313|1.143706498|42.328451/0.123050/1.473362/43.924864|164/167/3|0/0/0/0|1/1/1/1|True/False|

|validation.20261117.01/B|-6.7988037|0.669526313/0.669526313|1.143706498|42.328451/0.123050/1.473362/43.924864|164/167/3|0/0/0/0|1/1/1/1|True/False|

validation.20261117.01可行后费用排序（不等于严格Pareto支配）：{'0.0': ['2h', 'A', 'B'], '0.005': ['24h', '2h', 'A', 'B'], '0.01': ['24h', '2h', 'A', 'B'], '0.02': ['keep', '24h', '2h', 'A', 'B']}。严格四维被支配关系：{'2h': [], '24h': [], 'keep': [], 'A': [], 'B': []}。逐世界最优仅为回顾参照，不拼成在线方法。

## 保持时间（真实布局变化，非命令）

|世界/策略|完整段数|均值/中位/最长h|2h比例|≥24/48/72h|右删失h|实际变化/宏观日|

|---|---|---|---|---|---|---|

|validation.20261113.00/2h|167|2.0/2.0/2|1.0|0/0/0|2|11.928571|

|validation.20261113.00/24h|13|24.0/24.0/24|0.0|13/0/0|24|0.928571|

|validation.20261113.00/keep|0|None/None/None|None|0/0/0|336|0.000000|

|validation.20261113.00/A|167|2.0/2.0/2|1.0|0/0/0|2|11.928571|

|validation.20261113.00/B|130|2.5692307692307694/2.0/14|0.8769230769230769|0/0/0|2|9.285714|

|validation.20261113.01/2h|166|2.0120481927710845/2.0/4|0.9939759036144579|0/0/0|2|11.857143|

|validation.20261113.01/24h|13|24.0/24.0/24|0.0|13/0/0|24|0.928571|

|validation.20261113.01/keep|0|None/None/None|None|0/0/0|336|0.000000|

|validation.20261113.01/A|166|2.0120481927710845/2.0/4|0.9939759036144579|0/0/0|2|11.857143|

|validation.20261113.01/B|117|2.8547008547008548/2.0/14|0.8461538461538461|0/0/0|2|8.357143|

|validation.20261117.00/2h|165|2.0242424242424244/2.0/4|0.9878787878787879|0/0/0|2|11.785714|

|validation.20261117.00/24h|13|24.0/24.0/24|0.0|13/0/0|24|0.928571|

|validation.20261117.00/keep|0|None/None/None|None|0/0/0|336|0.000000|

|validation.20261117.00/A|165|2.0242424242424244/2.0/4|0.9878787878787879|0/0/0|2|11.785714|

|validation.20261117.00/B|165|2.0242424242424244/2.0/4|0.9878787878787879|0/0/0|2|11.785714|

|validation.20261117.01/2h|164|2.0365853658536586/2.0/4|0.9817073170731707|0/0/0|2|11.714286|

|validation.20261117.01/24h|13|24.0/24.0/24|0.0|13/0/0|24|0.928571|

|validation.20261117.01/keep|0|None/None/None|None|0/0/0|336|0.000000|

|validation.20261117.01/A|164|2.0365853658536586/2.0/4|0.9817073170731707|0/0/0|2|11.714286|

|validation.20261117.01/B|164|2.0365853658536586/2.0/4|0.9817073170731707|0/0/0|2|11.714286|

None表示N/A；全KEEP只有336h右删失，没有一个已完成336h保持周期。R no-op不重置实际年龄；更多副本的holding不隐藏。

## 53维观测语义

|索引|量|单位|变换|

|---|---|---|---|

|0|total_rate|requests/s|sign(x)*log1p(abs(x))|

|1|one_slot_demand_L1|requests/s|sign(x)*log1p(abs(x))|

|2|anchor_demand_L1|requests/s|sign(x)*log1p(abs(x))|

|3|actual_layout_age|GS|sign(x)*log1p(abs(x))|

|4|R_command_age|GS|sign(x)*log1p(abs(x))|

|5|changed_bits|bits|sign(x)*log1p(abs(x))|

|6|added_footprint|normalized resource|sign(x)*log1p(abs(x))|

|7|removed_footprint|normalized resource|sign(x)*log1p(abs(x))|

|8|switch_cost|resource proxy|sign(x)*log1p(abs(x))|

|9|old_holding|resource proxy/GS|sign(x)*log1p(abs(x))|

|10|new_holding|resource proxy/GS|sign(x)*log1p(abs(x))|

|11|active_requests|requests|sign(x)*log1p(abs(x))|

|12|old_stage_pressure_p50|ratio|sign(x)*log1p(abs(x))|

|13|old_stage_pressure_p90|ratio|sign(x)*log1p(abs(x))|

|14|old_stage_pressure_p99|ratio|sign(x)*log1p(abs(x))|

|15|old_stage_pressure_max|ratio|sign(x)*log1p(abs(x))|

|16|new_stage_pressure_p50|ratio|sign(x)*log1p(abs(x))|

|17|new_stage_pressure_p90|ratio|sign(x)*log1p(abs(x))|

|18|new_stage_pressure_p99|ratio|sign(x)*log1p(abs(x))|

|19|new_stage_pressure_max|ratio|sign(x)*log1p(abs(x))|

|20|stage_pressure_difference_p50|ratio|sign(x)*log1p(abs(x))|

|21|stage_pressure_difference_p90|ratio|sign(x)*log1p(abs(x))|

|22|stage_pressure_difference_p99|ratio|sign(x)*log1p(abs(x))|

|23|stage_pressure_difference_max|ratio|sign(x)*log1p(abs(x))|

|24|old_node_offered_mean|ratio|sign(x)*log1p(abs(x))|

|25|old_node_offered_p90|ratio|sign(x)*log1p(abs(x))|

|26|old_node_offered_max|ratio|sign(x)*log1p(abs(x))|

|27|new_node_offered_mean|ratio|sign(x)*log1p(abs(x))|

|28|new_node_offered_p90|ratio|sign(x)*log1p(abs(x))|

|29|new_node_offered_max|ratio|sign(x)*log1p(abs(x))|

|30|node_offered_difference_mean|ratio|sign(x)*log1p(abs(x))|

|31|node_offered_difference_p90|ratio|sign(x)*log1p(abs(x))|

|32|node_offered_difference_max|ratio|sign(x)*log1p(abs(x))|

|33|node_CPU_pending_over_capacity_mean|seconds|sign(x)*log1p(abs(x))|

|34|node_CPU_pending_over_capacity_p90|seconds|sign(x)*log1p(abs(x))|

|35|node_CPU_pending_over_capacity_max|seconds|sign(x)*log1p(abs(x))|

|36|wired_pending_over_capacity_mean|seconds|sign(x)*log1p(abs(x))|

|37|wired_pending_over_capacity_p90|seconds|sign(x)*log1p(abs(x))|

|38|wired_pending_over_capacity_max|seconds|sign(x)*log1p(abs(x))|

|39|expected_path_difference_mean|seconds/request|sign(x)*log1p(abs(x))|

|40|expected_path_difference_p90|seconds/request|sign(x)*log1p(abs(x))|

|41|expected_path_difference_max|seconds/request|sign(x)*log1p(abs(x))|

|42|stage_CPU_pending_mean|CU|sign(x)*log1p(abs(x))|

|43|stage_CPU_pending_p90|CU|sign(x)*log1p(abs(x))|

|44|stage_CPU_pending_max|CU|sign(x)*log1p(abs(x))|

|45|old_replicas|count|sign(x)*log1p(abs(x))|

|46|new_replicas|count|sign(x)*log1p(abs(x))|

|47|max_stage_inflight_work|CU|sign(x)*log1p(abs(x))|

|48|day_sin|unitless|identity|

|49|day_cos|unitless|identity|

|50|previous_cohort_arrivals|requests|sign(x)*log1p(abs(x))|

|51|previous_cohort_unfinished|requests|sign(x)*log1p(abs(x))|

|52|previous_cohort_observed_completed_delay_sum|seconds|sign(x)*log1p(abs(x))|

## 原始图与复现

`python scripts/exp090_run.py --phase all`；同命令按原子checkpoint/已验证缓存恢复，不重新清算物理预算。`--phase report`仅重画图/报告。

证据：research_contract.json、input_manifest.json、opening_manifest.json、existing_frontier.json、holding_intervals.json、replay_coverage.json、observation_audit.json、full_world_counterfactuals.json、completion_audit.json。physical/与ledger/完整本地账本；openings/*.pkl及physical/*.resume.pkl含全队列/RNG；compact/与figures/备份远程。manifest.json记录所有本地产物大小与SHA256。旧资产只读，不ZIP，不合并默认分支。

源码基准73bbe08f088b66f78a48c1373874cbf6a4835eed；报告生成来源{'commit': '73bbe08f088b66f78a48c1373874cbf6a4835eed', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}。运行身份绑定完整执行依赖；仅显示修改可重画。
