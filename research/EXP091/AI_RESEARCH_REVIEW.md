# EXP091 任务平均时延预算下的长期时机学习

实际状态：{'status': 'ready to resume', 'restored_update': 286, 'reconstruction_optimizer_steps': 30, 'additional_physical_gs': 0, 'at': '2026-11-29T13:30:47+08:00'}。更新时间：2026-11-29T13:30:47+08:00。只有完成的物理结果才进入下表。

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

### engineering.json

```json
{
  "contract": "2ded396300253731c986d43e0b2b13b4b8dc685df2043cdb0a21017410270bc7",
  "passed": true,
  "discarded_optimizer_steps": 5,
  "extra_physical_gs": 0,
  "synthetic_failed_penalty": {
    "requests": 3,
    "completed": 1,
    "censored": 2,
    "drops": 0,
    "e2e_completed": 2.0,
    "e2e_penalized": 25.0,
    "p95": 36.9,
    "p99": 36.98,
    "completed_delays": [
      2.0
    ],
    "penalized_delays": [
      2.0,
      37.0,
      36.0
    ],
    "censored_requests": [
      {
        "id": 1,
        "arrival": 5.0,
        "final_finish": null
      },
      {
        "id": 2,
        "arrival": 6.0,
        "final_finish": 40.0
      }
    ]
  },
  "centered_mapping_max_error": 1.8596235662471372e-15,
  "same_initial_tensors": true,
  "shared_indices_equal": true,
  "next_update_restore_exact": true,
  "raw_components_relabelled": true,
  "first_formal_world": "shared_collect.20261113.00",
  "finite_credit_verified": true,
  "source": {
    "commit": "5998c322def23fff8582fe54fccd4199c283221a",
    "dirty": true,
    "tracked_dirty": true,
    "python": "3.11.7",
    "os": "Windows-10-10.0.26200-SP0",
    "torch": "2.11.0+cpu",
    "numpy": "2.4.6"
  },
  "hard_target_boundary_test": {
    "counter_fixture_initial": 63,
    "actual_optimizer_steps": 1,
    "hard_sync_exact": true,
    "block_lambda_sync_preserves_online": true
  }
}
```

### sealed_scales.json

```json
{
  "20261113": {
    "C0": 43.483369522205756,
    "P0": 52233.99844154184,
    "A0": 1117.0163152395303,
    "bA": -0.005985974123533528,
    "mean_cost_C0": 0.005935367224416467,
    "mean_P_P0": 0.005988023952095809,
    "factual_count": 1002,
    "shared_worlds": [
      "shared_collect.20261113.00",
      "shared_collect.20261113.01",
      "shared_collect.20261113.02",
      "shared_collect.20261113.03",
      "shared_collect.20261113.04",
      "shared_collect.20261113.05"
    ],
    "replay_hash": "fd4424e8a1895887be9ae022d399d20c3f59812d0cc839970631211be20ad15f"
  },
  "20261117": {
    "C0": 44.429521943843184,
    "P0": 57976.150585061616,
    "A0": 1115.2106294912055,
    "bA": -0.005985945681433128,
    "mean_cost_C0": 0.005935857972526842,
    "mean_P_P0": 0.005988023952095808,
    "factual_count": 1002,
    "shared_worlds": [
      "shared_collect.20261117.00",
      "shared_collect.20261117.01",
      "shared_collect.20261117.02",
      "shared_collect.20261117.03",
      "shared_collect.20261117.04",
      "shared_collect.20261117.05"
    ],
    "replay_hash": "1f9b68ae11c606be619374a5334769e31457d6e168cb69cb2fc593550d413784"
  }
}
```

## 共享采集和闭环训练逐世界结果（不同世界不冒充连续学习收益）

|case/臂|原Reward|任务/惩罚E2E|P99|总费|变化/R|截尾/drop/terminal/severe|CPU/有线峰值|
|---|---|---|---|---|---|---|---|
|shared_collect.20261113.00.shared|-7.04381425|0.684864635/0.684864635|1.20183847|44.395772|167/167|0/0/0/0|44.105472/9.759757|
|shared_collect.20261113.01.shared|-6.17295911|0.591970066/0.591970066|1.01172042|43.922667|15/15|0/0/0/0|21.418621/6.560645|
|shared_collect.20261113.02.shared|-7.07518875|0.687496345/0.687496345|1.33390535|43.216981|3/3|0/0/0/0|37.679085/9.795610|
|shared_collect.20261113.03.shared|-6.69864941|0.647418382/0.647418382|1.53977740|43.004605|0/0|0/0/0/0|47.537099/7.418700|
|shared_collect.20261113.04.shared|-6.43211240|0.626244623/0.626244623|1.21066323|43.747961|5/5|0/0/0/0|44.014790/6.639324|
|shared_collect.20261113.05.shared|-6.47071591|0.636080716/0.636080716|1.25927083|42.612232|2/2|0/0/0/0|44.194743/7.501642|
|shared_collect.20261117.00.shared|-6.14842102|0.606841057/0.606841057|1.07049347|45.399598|165/167|0/0/0/0|40.429871/6.705165|
|shared_collect.20261117.01.shared|-6.26693201|0.605075080/0.605075080|0.97674877|44.361637|13/13|0/0/0/0|35.560553/6.586981|
|shared_collect.20261117.02.shared|-6.74655463|0.659141499/0.659141499|1.12629100|44.788449|3/3|0/0/0/0|42.105052/12.492572|
|shared_collect.20261117.03.shared|-6.70462240|0.661998245/0.661998245|1.13778486|43.277822|0/0|0/0/0/0|56.899418/13.859990|
|shared_collect.20261117.04.shared|-6.81931629|0.660599290/0.660599290|1.19468134|44.595445|5/5|0/0/0/0|44.274231/8.537735|
|shared_collect.20261117.05.shared|-7.14310471|0.691027660/0.691027660|1.19945243|44.154180|3/3|0/0/0/0|48.392720/10.577354|

## 实际评价（所有检查点，不以best代替F）

|case/点/策略|Reward|完成/惩罚E2E|P95/P99|holding/初始/switch/总费|变化/R/no-op|截尾/drop/terminal/severe|ε四列|旧1%|基本|
|---|---|---|---|---|---|---|---|---|---|

## 真实Replay覆盖与实际抽样曝光

|配对/臂/来源|事实或分支条数|最大实际年龄h|≥24h条数/曝光|≥72h条数/曝光|≥240h条数/曝光|
|---|---|---|---|---|---|

分支两臂不是两个独立起点；命令年龄、世界覆盖和逐条索引曝光详见replay_coverage.json。共享行为不是在线动作约束。

进度/估时：{'stage': 'completed shared_collect.20261117.05.shared', 'at': '2026-11-29T12:32:08+08:00', 'full_worlds_complete': 12, 'physical_gs_attempted': 2160, 'physical_gs_complete': 2160, 'formal_gradient_attempts': 0, 'remaining_formal_gradients': 13536, 'remaining_unique_physical_gs': [15312, 17328], 'seconds_per_gs_observed': 1.233285283888849, 'estimated_finish_beijing': ['2026-11-29T16:43:55+08:00', '2026-11-29T22:29:49+08:00'], 'note': 'Conditional confirmation and snapshot/optimization/IO variation; not a guaranteed deadline'}

实际物理尝试/完成=2160/2160GS，tail=96s，事件=14455263。含恢复尝试，不是单条连续1652天世界。

## 原始曲线与复现

![20261113.shared_raw](../../runs/results/EXP091/figures/20261113.shared_raw.png)

`python scripts/exp091_run.py --phase all` 支持同命令恢复；`--phase report`只重画图/报告。状态、完整checkpoint、账本与Replay在runs/results/EXP091；manifest记录文件哈希。

源码基准=5174aca20f8b8e8b0a62214a775b4ad92afaca12；实际来源={'commit': '102b0b418c973688f56b019a179260cba6dca87e', 'dirty': True, 'tracked_dirty': True, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}。旧资产只读；不ZIP、不合并默认分支、不自动开始EXP092。模型/配置/物理身份不匹配会停止，不通过旧register绕过。


## 2026-11-29 中断恢复

12条共享物理采集保留，不重跑。第256次检查点恢复到第286次：额外重算30次未落盘更新，独立计入恢复开销。正式模型每臂仍为3384次、合计13536次逻辑更新；全部正式执行加恢复最多13566次，另有7次丢弃副本工程更新。这30次是恢复造成的额外实际计算，不冒充零开销或新增训练收益。

仅增加有界Windows文件替换重试和共享预训练每8次保存；未改原算法、目标、物理、已登记案例或原合同。适配器身份及原错误、原检查点见 recovery_audit.json / recovery_20261129/。

恢复入口：`python scripts/exp091_resume.py --phase all --backup`。

```json
{
  "status": "complete",
  "contract": "2ded396300253731c986d43e0b2b13b4b8dc685df2043cdb0a21017410270bc7",
  "adapter_sha256": "d2a7f05eea02c5f89be5ee1f755e7b9a94ebcbfd273cb6d9adfb41b157c9d659",
  "restored_update": 286,
  "saved_update_before": 256,
  "reconstruction_optimizer_steps": 30,
  "formal_logical_budget_unchanged": 13536,
  "additional_physical_gs": 0,
  "engineering_attempts_total": 7,
  "recovered_checkpoint_sha256": "90f1564038c54619dd6e130f34f869fa98e76b96eac804e0f67213c0d5ffed15",
  "reconstruction_seconds": 4.037996099999873,
  "maximum_total_formal_and_reconstruction_executions": 13566,
  "interpretation": "30 additional recovery executions are real cost, not extra logical training steps; no new worlds or labels.",
  "at": "2026-11-29T13:29:46+08:00"
}
```
