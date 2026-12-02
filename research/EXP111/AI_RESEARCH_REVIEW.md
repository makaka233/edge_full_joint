# EXP111：动作排序辅助学习的跨种子复现与最终晋级

执行状态：registered；尚无完整晋级结论。

## 目标与实验身份

目标是在维持任务时延和可靠性的条件下，减少不必要的部署变化及资源费用。D产生合法28×32矩阵，S逐请求逐阶段调度，T自主KEEP/REDEPLOY。work060、32节点、3500用户、Finish-PF/KKT、原Reward、54维输入及唯一候选规则不变。24秒代表窗口对应2宏观小时，168步终点仅8秒tail，不能称为逐秒真实14天流量仿真。

基准提交：`a740ee8bcdfff810dd0fbad97b86b2c1b0b6124d`。Seed17源为`runs\results\EXP107\seed20261117/models/last.pt`，完整恢复网络、target、Adam、Replay、RNG，实际D/S版本`3b89eb5059062df0e187d5b3736ebffb27b338bf2be67072eb913dde0d899f31`。模型SHA和完整恢复/Q复现见zero_audit.json。Seed13直接读取EXP110两臂last，按EXP110原协议校验；没有将EXP111协议冒充旧模型身份。全部历史证据只读。

EXP107是两个种子从随机初始化分阶段训练的成果；EXP110/111是成熟模型上额外的T离线训练；从随机初始化全过程采用Ranking尚未验证。不能把本轮结果移植为从零Ranking收敛。

## 固定方法与预算

Seed17三个新自然训练回合由原冻结T贪心采集。选点只根据动作前观测：每回合最大旧减候选压力差、一个相隔至少16步的最接近零差点，p2..159，规则预登记、点位在分支前封存，不因收益大小重抽场景。六点首动作K/R不同，其后同源T，8步加1普通结算步，不tail。标签含8步费用、8批请求P及首动作影响的上批信用，是短期后续策略比较而非168步最优Q。

两臂同源学习状态、501条事实和96条分支转移、相同TD采样序列，各1002更新。Control alpha=0；Ranking alpha=0.1，损失为原DDQN Huber+alpha×mean relu(|delta|−sign(delta)×(qR−qK))。保持当前D/S版本均匀Replay、原目标同步、lambda=1、gamma=1、b0及训练来源C0/P0。没有修改推理动作。所有标签保留。

实际尝试/完成0/0GS，上限3600；tail 0/0秒；D/S/T新增更新0/0/0，工程更新0。监督会话0.00分钟，完整执行日志含失败尝试；实现编辑耗时不在进程计时中。

两臂日志数量：{'control': 0, 'ranking': 0}；完整1002次索引/内容一致核验=False。历史更新及历史经验不冒充新增数据，采样曝光记录见sampling_exposure.json。

## 六个真实物理标签

|状态|K/R八批惩罚ms|K/R费用|U_R−U_K|K/R严重/截尾|
|---|---|---|---:|---|

## Seed20261117独立结果

|轨迹|完成/惩罚E2E ms|原Reward和|完成/惩罚P99 ms|到达/完成|截尾/drop/终局/严重|BOOT/R/KEEP/变化/no-op|初始/holding/switch/总费|
|---|---|---:|---|---|---|---|---|

## Seed20261113独立结果

|轨迹|完成/惩罚E2E ms|原Reward和|完成/惩罚P99 ms|到达/完成|截尾/drop/终局/严重|BOOT/R/KEEP/变化/no-op|初始/holding/switch/总费|
|---|---|---:|---|---|---|---|---|

## Seed13历史三者权衡（仅旧同流结果）

EXP110两个旧独立场景：before完成392.784321ms、总费71.946489、变化101；Control完成390.562891ms、总费73.149793、变化265；Ranking完成390.534503ms、总费72.279859、变化162。三者均无严重/截尾。Ranking比before更快但更贵，比Control保持近似时延而更省；本轮新增场景只执行既定三臂，不把旧before与新场景比较冒充同流效应。旧失败回归仅引用EXP110（400.595671ms、严重0、截尾0），不进入新测试或选模。

## 跨种子请求加权结果

|策略|完成E2E ms|惩罚E2E ms|完成/到达|变化|switch|total|
|---|---:|---:|---|---:|---:|---:|

合并使用真实完成时延和/完成数、P/到达数，不平均种子或回合均值；逐种子失败不能由合并掩盖。P99来自请求样本。可靠性逐场景比较，censor/drop/terminal可能重叠不相加，severe沿用原Reward≤−20。total为资源代理，不含D候选推理费，不是货币或实测能耗。

## 完整保持行为

|轨迹|完整保持小时列表|末尾右删失小时|完成率|
|---|---|---:|---:|

完整保持段与末段右删失分开，命令与实际变化分别统计；KEEP仍调用D候选。

## 原始曲线


所有点保留、不平滑、不裁剪负峰。独立回合断线；冻结采集曲线不是参数收敛曲线，离线更新损失不能替代独立物理评价。

## 最终决定与复现

执行状态：registered；尚无完整晋级结论。

晋级成功仅支持将Ranking作为有实验依据的可选后期T改进进入论文方案对比，不自动启动长训。未晋级则保持原算法及EXP110正面记录，不继续调损失或新增相似实验。两个种子、有限场景仍不是理论收敛保证。

```powershell
C:\tool\python\python.exe scripts/exp111_run.py --phase all
C:\tool\python\python.exe scripts/exp111_run.py --phase pause
C:\tool\python\python.exe scripts/exp111_run.py --phase resume
C:\tool\python\python.exe scripts/exp111_run.py --phase report
```

暂停在完整任务结束后生效。完整物理状态和学习检查点按协议验证；未提交梯度不自动重做，预算不清零。完整账本/模型留本地，local_manifest.json列位置与哈希；轻量原始曲线、标签及更新日志随Git归档。代码提交见code_receipt.json，最终提交与远端核验见backup_receipt.json。
