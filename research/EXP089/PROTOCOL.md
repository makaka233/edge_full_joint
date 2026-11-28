# EXP089 固定价值基线初始化：单项离线对照

预登记日期：2026-11-29（北京时间）。基准 b1a22aa7cc157a1d768e8705c33a3e5da4098407，分支 exp089-value-baseline。保护EXP088及以前资产。本轮只复用旧经验进行离线更新，然后在已使用的四条开发验证世界中比较统一last；不打开旧最终流、不新增在线训练/成对物理数据、不修改环境或Reward、不进入联合训练。

## 身份与数据

protocol.json在任何更新前保存原manifest所定位的D/S、EXP088 initial.json、best/last/resume、24世界原始记录、全部验证缓存及源码/环境配置的路径、大小、SHA256。EXP088未另存initial.pt；使用其network seed重建随机初始网络，并与initial.json及resume.initial_hash精确核对。禁止用其他权重或compact替代缺失的resume状态。数据缺失则停止相关执行并明确缺项。

读取两个seed各4008 factual（排除BOOTSTRAP、GS169、paired、validation）因果r_train，唯一 b 为共8016条的算术均值，C=b/(1−.99)。实际b/C和条数登记到protocol.json；预期−6.628711397522649/−662.8711397522649只作口径核对，不覆盖实测。b不再调整，不按验证选择。网络、DS、物理及软件版本由实际运行链导出；CPU单线程；无GPU或线程数比较。

## 唯一干预

A使用EXP088原TimingAgent.update及近零Q初始化。
B保留相同初始网络张量，但将网络输出q解释为Q=q+C：初始动作差完全相同，共同实际价值改为约C。两臂53→32→16 ReLU dueling、gamma=.99、Adam3e-4、Huber beta1、clip5、uniform replay20000、batch64、target每64更新硬同步完全相同。

目标y_q=r+.99(1−done)(q_target(s',argmax q_online(s'))+C)−C。非终止用等价且数值稳定的r−b+.99q_target；真正终止用r−C。原Reward及因果r_train均不改。所有旧采样截断保留terminated=False。真实有限评价沿原168GS+8s尾段。

严格坐标映射q_init=Q_init−C时，残差/梯度理论等价，只做工程验证；正式B不使用该映射，而是改变共同初值。固定平移不改变持续折扣目标的动作排序，但优化路径会变。本方案不是动态reward-centering或average-reward算法，也不声称b是目标策略平均回报。

## 数据审计与工程检查

逐世界重建obs/action/r_train/next_obs/done/collection_step及同GS的K/R追加顺序，与resume全部4258条精确比较；每世界末条next_obs来自extra中动作前观测并核对end_next_state_hash，绝不使用额外动作后状态。原row.gs只作为错误口径实例保留，不用于排序。

用保存的实际last online/target重算125对Q、DeltaQ、Delta r、DDQN选择/评估值、Delta y及bootstrap分项、共同/相对残差。保留采集时Q和last重算Q，按年龄、实际变化/no-op分组；sign agreement仅指Bellman目标一致性，不是已证明物理正确率。重点记录seed17 train.20261117.10.59/main1739的no-op与仅指令年龄不同的next_obs。

同策略校准只使用EXP088 last自身的开发验证轨迹：8步已观察因果回报、target bootstrap分别报告；另报有限真实停流回报。它们是有限样本、受尾部规则影响且bootstrap有误差，不是最优Q真值。B新增评价后同样记录其自身续行校准。不得把Delta r负号当KEEP标签。

工程检查使用实际replay观测和人工true/false终止mask，float64严格映射验证target/TD/梯度/argmax（误差≤1e−9）；float32仅检查合理舍入误差。检验B与A初始动作差一致；临时B样本上的保存恢复下一更新完全相同，固定b/RNG/optimizer共同恢复。工程更新另记，不混入3976次正式更新。

## 正式离线重放

两seed×A/B；从旧network seed、空optimizer和空replay开始。每个主GS先加入factual，再按原顺序同时加入两臂pair；BOOTSTRAP不入池但计主时序。至少64条成熟经验后，每8主GS两次更新。每臂994更新、15硬同步，池最终4258条。仅一遍旧轨迹，无第二遍训练或增加预算。B不执行其自身训练动作产生新经验；仅按旧行为序列推进数据时钟。

每次记录64个索引和hash，A/B逐更新必须相同。A还核对全部旧更新日志、采集Q/动作、末端online/target/optimizer、采样/行为RNG与完整replay；原EXP088没有逐批索引文件，不能声称比较了不存在的原索引hash，使用重建序列、原日志及末端状态核验。差异未解释则不启动新物理评价。

保存initial、half（497更新）、last、resume_latest；每128更新及half/final提交原子恢复点，保存精确操作游标、当次入池/更新位置、所有状态和日志。恢复丢弃未提交的内存更新，不重复计预算。前128次A更新实测计时，估算剩余离线预算。总正式新增离线更新3976；新增训练和paired物理GS均0。

## 一次开发验证及判定

只评价统一last，每seed两个旧EXP088 validation世界，epsilon0。若A全状态精确复现且缓存环境、DS/T、decoder、trace、物理源码和终止身份均相同，复用旧gs4032缓存并明确标注。B必须跑原事件引擎四条168GS连续轨迹，末尾一次tail8s；通常新评价672GS+4tail，上限1344GS+8tail。无基于评价的选步、调b或重训。固定2h、24h、KEEP按原缓存同流比较。

完整门槛：任务加权完成E2E、全请求惩罚E2E、P99分别≤1.01×2h；censor_rate/severe/terminal均不高于2h。基本目标另要求实际矩阵变化和后续switch严格减少，总holding+switch（含初始化）不增。1%是开发约定，不是统计非劣证明。24h在13.00的P99约+1.2878%仍不通过，不能改门槛。逐场景报告原Reward和有限折扣原Reward、费用分解、no-op、保持段及右删失、q/恢复Q。

只有共同误差降低而实际行为/性能不改善，结论为单项干预不足；有状态相关动作但门槛不通过，报告部分进展；全部通过也仅是固定旧数据/旧开发世界的机制证据，尚需后续在线及新独立验证。本轮无论正负都停止，不追加下一变体。

## 运行与证据

`python scripts/exp089_run.py --phase all` 自动登记、审计、工程检查、精确离线重放、一次开发评价、图和单文件报告。也支持register/audit/replay/evaluate/report。新文件只在runs/results/EXP089和research/EXP089；大权重本地manifest，原始负峰不删不平滑。更新曲线和物理曲线分开。代码、协议、完成报告和轻量逐批/逐槽证据推送独立分支，不ZIP、不合并。

方法参考：[Reward Centering, Naik等, RLJ 4:1995–2016, 2024](https://rlj.org/papers/naik2024reward)。这里只采用固定训练数据基线和明确初始化的最小对照，不复现论文动态离策略平均奖励机制，不借其通用结论声称本项目有效。
