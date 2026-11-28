# EXP089 固定价值基线初始化对照

结论：尚未完成物理验证；不能凭共同Q尺度或loss判断成功。

状态：offline replay complete; physical evaluation pending；更新时间：2026-11-29T00:42:00+08:00。

|世界/臂|原Reward|任务E2E/相对2h|P99/相对2h|严重/截尾/末端|K/R/实际变化|后续switch/总费|性能/基本目标|
|---|---|---|---|---|---|---|---|---|
|validation.20261113.00/2h|-6.766377|0.669005 (+0.0000%)|1.176657 (+0.0000%)|0/0/0|0/167/167|1.544474/44.458388|True/False|
|validation.20261113.00/24h|-6.768926|0.670649 (+0.2457%)|1.191810 (+1.2878%)|0/0/0|154/13/13|0.227498/43.052277|False/False|
|validation.20261113.00/keep|-6.771716|0.673157 (+0.6207%)|1.231584 (+4.6681%)|0/0/0|167/0/0|0.000000/41.790494|False/False|
|validation.20261113.01/2h|-6.427802|0.616548 (+0.0000%)|1.080039 (+0.0000%)|0/0/0|0/167/166|1.524066/46.387896|True/False|
|validation.20261113.01/24h|-6.395977|0.614559 (-0.3225%)|1.068808 (-1.0399%)|0/0/0|154/13/13|0.264298/45.127553|True/True|
|validation.20261113.01/keep|-6.462360|0.622788 (+1.0121%)|1.073367 (-0.6177%)|0/0/0|167/0/0|0.000000/44.493488|False/False|
|validation.20261117.00/2h|-6.438061|0.639268 (+0.0000%)|1.157072 (+0.0000%)|0/0/0|0/167/165|1.646813/46.536743|True/False|
|validation.20261117.00/24h|-6.437079|0.639504 (+0.0369%)|1.153906 (-0.2737%)|0/0/0|154/13/13|0.306831/45.342231|True/True|
|validation.20261117.00/keep|-6.554495|0.652430 (+2.0590%)|1.168516 (+0.9890%)|0/0/0|167/0/0|0.000000/44.841215|False/False|
|validation.20261117.01/2h|-6.798804|0.669526 (+0.0000%)|1.143706 (+0.0000%)|0/0/0|0/167/164|1.473362/43.924864|True/False|
|validation.20261117.01/24h|-6.800315|0.670148 (+0.0928%)|1.151426 (+0.6750%)|0/0/0|154/13/13|0.292567/42.826914|True/True|
|validation.20261117.01/keep|-6.876250|0.679230 (+1.4494%)|1.129589 (-1.2344%)|0/0/0|167/0/0|0.000000/41.467961|False/False|

这是固定旧数据的离线离策略重放，不是新增4032主物理GS。A/B统一last，无验证选步，无最终独立流。

固定b=-6.628711397522646，C=-662.871139752263957，来源旧训练8016条factual。B网络输出q，Q=q+C；共同初值改变，初始动作差不变。没有改变原Reward权重，不能声称优化路径完全相同。

软件={'python': '3.11.7', 'torch': '2.11.0+cpu', 'numpy': '2.4.6', 'threads': 1}；执行基准=b1a22aa7cc157a1d768e8705c33a3e5da4098407。全数据路径/大小/SHA256、核心依赖、随机种子和门槛见protocol.json与PROTOCOL.md。

## 工程验证

{'passed': True, 'strict_mapping_target_error': 1.616484723854228e-13, 'td_error': 2.2737367544323206e-13, 'gradient_error': 0.0, 'initial_action_difference_identical': True, 'baseline_is_fixed': True, 'restore_next_update_exact': True, 'engineering_optimizer_calls': 3, 'formal_optimizer_calls': 0, 'physical_gs': 0}

## Seed 20261113 的价值与训练证据

EXP088-last：common MAE=3.462673，relative MAE=1.751527，DeltaQ/Delta y符号一致=0.9520。这些是自身Bellman目标一致性，不是物理最优动作真值。

A-last：common MAE=3.462673，relative MAE=1.751527，DeltaQ/Delta y符号一致=0.9520。这些是自身Bellman目标一致性，不是物理最优动作真值。

B-last：common MAE=0.400507，relative MAE=0.143792，DeltaQ/Delta y符号一致=0.6000。这些是自身Bellman目标一致性，不是物理最优动作真值。

{'seed': 20261113, 'arm': 'A', 'updates': 994, 'target_syncs': 15, 'pool': 4258, 'main_gs_replayed': 4032, 'new_training_physical_gs': 0, 'new_pair_physical_gs': 0, 'exact_EXP088_state': {'online': True, 'target': True, 'optimizer': True, 'replay': True, 'position': True, 'behavior': True, 'sampling': True, 'counters': True, 'pair_uses': True}, 'collection_q_max_error': 0.0, 'index_sequence_hash': 'af5a4ed60c0219ae3ced043f1d38200b0af6b1e77a98f4bee5adef68449590ed', 'initial_hash': '79969ef6cb57a1fd90d946fe1cc63f36fe57dd1ddc1a4ec090dac9b3b90c97cc', 'last_hash': '425afb7a75ff24d5d77c26b04b5ae9328323e153dc582f7d1f9b5384ea8482cb', 'b': 0.0, 'C': 0.0, 'seconds': 7.78721239999868, 'source': {'commit': 'b1a22aa7cc157a1d768e8705c33a3e5da4098407', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}}

{'seed': 20261113, 'arm': 'B', 'updates': 994, 'target_syncs': 15, 'pool': 4258, 'main_gs_replayed': 4032, 'new_training_physical_gs': 0, 'new_pair_physical_gs': 0, 'exact_EXP088_state': None, 'collection_q_max_error': None, 'index_sequence_hash': 'af5a4ed60c0219ae3ced043f1d38200b0af6b1e77a98f4bee5adef68449590ed', 'initial_hash': '79969ef6cb57a1fd90d946fe1cc63f36fe57dd1ddc1a4ec090dac9b3b90c97cc', 'last_hash': '520270869c483d6addea18d7020f9cd84f6222ef177142e2f2382c90f7dafcc9', 'b': -6.628711397522646, 'C': -662.871139752264, 'seconds': 5.3133770000131335, 'source': {'commit': 'b1a22aa7cc157a1d768e8705c33a3e5da4098407', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}}

## Seed 20261117 的价值与训练证据

EXP088-last：common MAE=2.927098，relative MAE=2.604312，DeltaQ/Delta y符号一致=0.9760。这些是自身Bellman目标一致性，不是物理最优动作真值。

no-op train.20261117.10.59：采集DeltaQ=0.670888901，本次重算DeltaQ=0.201477051，Delta r=0.000000000，bootstrap差=0.392934952，Delta y=0.392934952；next差维度=[4]，后续贪心动作=[1, 1]；物理末态相同=True。

A-last：common MAE=2.927098，relative MAE=2.604312，DeltaQ/Delta y符号一致=0.9760。这些是自身Bellman目标一致性，不是物理最优动作真值。

no-op train.20261117.10.59：采集DeltaQ=0.670888901，本次重算DeltaQ=0.201477051，Delta r=0.000000000，bootstrap差=0.392934952，Delta y=0.392934952；next差维度=[4]，后续贪心动作=[1, 1]；物理末态相同=True。

B-last：common MAE=0.551633，relative MAE=0.198158，DeltaQ/Delta y符号一致=0.7840。这些是自身Bellman目标一致性，不是物理最优动作真值。

no-op train.20261117.10.59：采集DeltaQ=0.670888901，本次重算DeltaQ=0.174372435，Delta r=0.000000000，bootstrap差=-0.050150228，Delta y=-0.050150228；next差维度=[4]，后续贪心动作=[1, 1]；物理末态相同=True。

{'seed': 20261117, 'arm': 'A', 'updates': 994, 'target_syncs': 15, 'pool': 4258, 'main_gs_replayed': 4032, 'new_training_physical_gs': 0, 'new_pair_physical_gs': 0, 'exact_EXP088_state': {'online': True, 'target': True, 'optimizer': True, 'replay': True, 'position': True, 'behavior': True, 'sampling': True, 'counters': True, 'pair_uses': True}, 'collection_q_max_error': 0.0, 'index_sequence_hash': '24672d39ba0d1b0dfa9268d2810bc90e2f1a320ae4c3bb6a1ab2543d9fa17ce5', 'initial_hash': '9c60889278427bacd53b89eb31f09c4a1bab8b980d624f567a3b558d6a4ada8f', 'last_hash': 'cfc2582fa440ea228d3d0630ae8aa67d4cf5144b907c3724fd5ee1bec76bb7d4', 'b': 0.0, 'C': 0.0, 'seconds': 7.830821199997445, 'source': {'commit': 'b1a22aa7cc157a1d768e8705c33a3e5da4098407', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}}

{'seed': 20261117, 'arm': 'B', 'updates': 994, 'target_syncs': 15, 'pool': 4258, 'main_gs_replayed': 4032, 'new_training_physical_gs': 0, 'new_pair_physical_gs': 0, 'exact_EXP088_state': None, 'collection_q_max_error': None, 'index_sequence_hash': '24672d39ba0d1b0dfa9268d2810bc90e2f1a320ae4c3bb6a1ab2543d9fa17ce5', 'initial_hash': '9c60889278427bacd53b89eb31f09c4a1bab8b980d624f567a3b558d6a4ada8f', 'last_hash': 'f122e2f82a18bf35540e6e9e8a91c46646c40abda18dc10a4edb62c54d3b0a57', 'b': -6.628711397522646, 'C': -662.871139752264, 'seconds': 5.38506359999883, 'source': {'commit': 'b1a22aa7cc157a1d768e8705c33a3e5da4098407', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}}

## 解释限制与停止

共同误差、相对Bellman误差和物理收益分别判断。Delta r只含当前费用和上cohort已成熟信用，不是KEEP标签；本cohort延迟主要进入下一步。8步已观察回报和剩余target bootstrap分列，有限停流回报不是无限期最优Q。所有逐对值、年龄/no-op分组和同策略校准保存于audit目录。

本轮不能据此认定共同价值初始化是唯一根因，也不把动作出现正负号当成功。不修改b、更新次数、Reward或门槛；不打开EXP088最终流。下一轮若研究配对相对值loss或目标表达，应另登记，本轮不实施。

本地复现：`python scripts/exp089_run.py --phase all`。原始逐更新/逐槽与模型在runs/results/EXP089；大权重本地，manifest记录SHA256，不ZIP。

报告生成源码：{'commit': 'b1a22aa7cc157a1d768e8705c33a3e5da4098407', 'dirty': True, 'tracked_dirty': False, 'python': '3.11.7', 'os': 'Windows-10-10.0.26200-SP0', 'torch': '2.11.0+cpu', 'numpy': '2.4.6'}。物理/训练数据自身包含执行版本；显示更改不触发重跑。
