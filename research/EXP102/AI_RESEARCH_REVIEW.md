# EXP102：成熟D/S/T联合更新的最小验证

执行状态：**registered**。尚未完成全部登记评价，不能判断稳定联合更新。

本轮使用EXP093 Seed20261113完整成熟D/S恢复状态与EXP100 fixed_lambda成熟T。目标是在同一连续物理环境中继续联合更新且不破坏性能，不重新设计环境或奖励。

## 恢复与实验协议

D/S采用resume_latest，保留D/S在线参数、S target、两者优化器、原小型价值基线及其优化器、D优势偏置、S Replay、全局随机状态与历史计数。T按EXP100原协议先核验身份，完整复制online/target/Adam/Replay/采样及行为RNG。新实验episode计数从0开始，物理训练时钟从历史5040继续，避免S年龄过期规则错位。新阶段D采样及S抽样独立随机流事前登记，三组相同；不是复演EXP093原先独立8步回合的未来随机轨迹。

A固定2h且D/S更新；B成熟T控制且只更新D/S；C更新D/S/T。B/C训练T探索均沿成熟计数为0.05；S均0.05，固定评价探索0。A/B的T权重、target、优化器和Replay保持不变，行为RNG及决策计数随采集推进。每8步更新，队列跨批次连续；每168步真实终止并8秒尾部。

D保留原period均值Reward及gamma=.99、既有Gaussian策略梯度/小型基线/校准偏置；S保留原阶段奖励与掩码Double DQN；T保留归一化cost/C0+P/P0、lambda1、gamma1与固定b0。目标未统一，不把Reward提高当作时延与费用均通过。work060、32节点、28阶段、3500用户及Finish-PF/KKT不变。

每组先168训练步；训练前共享2h/T两条评价，之后A2h/B2h/BT/C2h/CT五条评价。共1680步，加8步丢弃烟测=1688步。只在五条评价均稳定且C达到相对初始2h性能与费用要求时，增加三组各168步及同五条评价，总3032步；硬上限3100。稳定性定义、1%均值和失败停止条件在protocol.json预先登记。独立评价需求不进Replay，不用于调参，但第二次复用仍是同一评价场景。

## 完整固定评价与训练结果

|记录|完成/惩罚E2E ms|原Reward/步|P99 ms|截尾/drop/终局/severe|KEEP/R/实际变化|holding/switch/初始/总费|
|---|---|---:|---:|---|---|---|

真实完成与惩罚均值均来自请求分子/分母；P99直接来自请求样本。原Reward仍按环境定义；severe为reward_raw≤−20，不是另造SLA。正常窗口边界在途不等于尾部残留。完整ledger本机保留，compact保留逐步分子、动作、Q值、压力及全部负峰。

## D候选与真实更新

|训练记录|新增D/S/T|BOOT/KEEP/R候选数|
|---|---|---|

候选在KEEP时未实际提交，但原算法仍通过候选影响T的路径更新D，本轮不删除此类样本。逐批记录每组样本优势、return/value、loss、裁剪前梯度范数及与总梯度内积。梯度贡献可相互抵消，范数不能解释为物理收益，也不能据未执行候选声称实际部署收益。审计只用autograd.grad读取同一图，最终更新使用原完整loss和原裁剪。

## 结果判定与下一步

尚未完成全部登记评价，不能判断稳定联合更新。

## 执行量、身份和交付

实际台账：{"attempted": 8, "completed": 8, "events": 45763, "tail_attempted": 0, "tail_completed": 0, "formal_D": 0, "formal_baseline": 0, "formal_S": 0, "formal_T": 0, "engineering_D": 1, "engineering_S": 64, "engineering_T": 12}。烟测D/S/T更新单列，非正式成果。历史计数：{"episodes": 0, "steps": 5040, "D": 630, "baseline": 630, "S": 40320, "T": 2546, "T_decisions": 1336, "S_replay": 25000, "T_replay": 1336}。

输入SHA、完整源码指纹、注册随机键及恢复核验在protocol.json与restore_audit.json。评价无更新/入池；同case请求流trace逐条一致性已核验。历史实验只读；本轮所有模型和账本在EXP102目录。

运行/完整回合恢复：`C:\tool\python\python.exe scripts/exp102_run.py --phase all`；只生成报告：`--phase report`；边界暂停：`--phase pause`。不支持未经保存的回合中途无损恢复，失败前缀仍计账。

