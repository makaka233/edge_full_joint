# EXP091 任务平均时延预算下的长期时机学习

实际状态：{'status': 'registered; not running', 'at': '2026-11-29T11:40:29+08:00'}。更新时间：2026-11-29T11:40:29+08:00。只有完成的物理结果才进入下表。

## 七个研究问题

1–4. 正式训练/开发评价尚未全部结束；尚不能判断B的独立收益、基本目标、日尺度保持或相对简单方案的额外价值。不能将注册、共享采集或工程验证称为T学习成功。

5. 尚无已完成的lambda校准；不以共享数据或探索行为替代当前确定性策略的校准。

6. 共享6行为模式与闭环访问分开统计；其覆盖改进尚不证明旧覆盖是失败主因。53维摘要加有限剩余时长仍未被证明Markov充分。旧实验数据未入新Replay。

7. confirmation尚未开放；必须等待两个B F开发世界同时满足事前条件。

## 配置、恒等式与模型身份

H=168、macro=7200s、micro=24s、tail=8s；仅完整世界真正终止，无GS169。p1 BOOTSTRAP不由T控制，p2信用包含cohort1，p168释放167及168。普通批次不清队列。

A: u=−(cost+released_legacy_delay_cost)/A0；B: u=−cost/C0−lambda*released_P/P0。缩放仅由各配对6条共享事实世界确定。sum uA=(完整Reward和+c1)/A0；sum uB=−(总费−c1)/C0−lambda*Ptotal/P0。原Reward和原失败评分不改。

q网络54→32→16 ReLU dueling；Q=q+h*b；gamma=1，target=u−b+(1−done)q_target(s_next,argmax q_online)。终止仍减b，无b/(1−gamma)。lr3e-4，Huber1，clip5，batch64，容量20000，无淘汰，每64更新同步。lambda变后warm start不宣称旧Q已适应新目标。

共享2048更新；闭环1336更新（每8新事实8批，余数跨世界）；每臂3384、常规target52次、块间3次。共享同索引，闭环只同外生身份，不强求动作不同仍同状态。lambda1起、eta100、范围0–20，前3块应用；第4块仅报告。

1%是开发约定非SLA；完整展示0/.5/1/2%。完成均值用真正完成请求作分母，惩罚均值用所有到达作分母；P99从请求级样本计算。原severe是raw Reward≤−20，非独立服务SLA。

有限任务及剩余时长依据 [Pardo等](https://proceedings.mlr.press/v80/pardo18a.html)；约束惩罚调整参考 [Tessler等](https://arxiv.org/abs/1805.11074)。本实现不是论文算法复现，不能套用其收敛保证。

## 实际评价（所有检查点，不以best代替F）

|case/点/策略|Reward|完成/惩罚E2E|P95/P99|holding/初始/switch/总费|变化/R/no-op|截尾/drop/terminal/severe|ε四列|旧1%|基本|
|---|---|---|---|---|---|---|---|---|---|

## 真实Replay覆盖与实际抽样曝光

|配对/臂/来源|事实或分支条数|最大实际年龄h|≥24h条数/曝光|≥72h条数/曝光|≥240h条数/曝光|
|---|---|---|---|---|---|

分支两臂不是两个独立起点；命令年龄、世界覆盖和逐条索引曝光详见replay_coverage.json。共享行为不是在线动作约束。

进度/估时：{'stage': 'starting register', 'at': '2026-11-29T11:40:29+08:00', 'full_worlds_complete': 0, 'physical_gs_attempted': 0, 'physical_gs_complete': 0, 'formal_gradient_attempts': 0, 'remaining_formal_gradients': 13536, 'remaining_unique_physical_gs': [17472, 19488], 'seconds_per_gs_observed': 0.9208506172839507, 'estimated_finish_beijing': ['2026-11-29T15:15:00+08:00', '2026-11-29T20:03:59+08:00'], 'note': 'Conditional confirmation and snapshot/optimization/IO variation; not a guaranteed deadline'}

## 原始曲线与复现

`python scripts/exp091_run.py --phase all` 支持同命令恢复；`--phase report`只重画图/报告。状态、完整checkpoint、账本与Replay在runs/results/EXP091；manifest记录文件哈希。

源码基准=5174aca20f8b8e8b0a62214a775b4ad92afaca12；实际来源={'commit': '5174aca20f8b8e8b0a62214a775b4ad92afaca12', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}。旧资产只读；不ZIP、不合并默认分支、不自动开始EXP092。模型/配置/物理身份不匹配会停止，不通过旧register绕过。
