# EXP096：任务时延约束反馈与普通续训对照

基准6a1089810684af0549ae241ac6e7d4267610efa4；仅在独立分支exp096-timing-constraint-training工作。保护EXP093–095原始资产。源D/S为EXP093 work060 Seed20261113 last，源T为EXP094 last，按原协议导入完整online/target/Adam/668条Replay/RNG/1336历史更新状态。两臂均内部arm=B。

fixed_lambda保持λ=1；adaptive_lambda每训练世界按同流2h参照计算g=P/P2h−1.01，g_step=clip(g,−.10,.10)，λ_next=clip(λ+10*g_step,1,10)。反馈使用带探索训练轨迹，不称确定性约束验证。两臂每世界先采集再共同边界同步target，然后各334更新。固定b0=−mean_cost_C0−mean_P_P0=−0.011976047904191618；TD目标u(λ)−b0+(1−done)q_target；Q=q+h*b0。γ=1，54维观测与原有限168槽终止不变。每批按原始cost/released_P重算效用。C0/P0冻结，评价U_eval固定λ_eval=1但不改变模型λ。

探索按本轮新增决策d_new：.20−.15*min(1,d_new/1002)。每世界T参数固定。8世界每臂1336新事实、2672新梯度；继承经验与更新分别计账。两臂首世界应同动作/布局/请求/评分，利用真实轨迹核验；无额外smoke、无物理分叉。

世界使用stable_seed('EXP096-v1',part,index,key)，part=train(8)/validation(1)/test(3)，key=population/scene/decoder；分别split=train/fixed/holdout。运行前protocol.json封存全部键并检查与EXP093–095全部案例不重叠。先validation before/2h；训练逐世界2h→fixed_lambda→adaptive_lambda。第4/8世界后两臂各验证一次；验证不反馈λ。测试三个世界依次before/fixed_lambda/adaptive_lambda/2h/24h，统一last，不以验证质量阻止测试。

best仅在4/8验证选择：先可靠性不劣，再两项1%可行；可行选总费低，不可行选两项相对1.01基准最大正超限低；同值选较晚检查点。不可行best明确标记。best不单独测试。

主验收：三fresh世界请求级分子分母汇总，两项均值≤2h的1.01倍；逐世界censor/drop/terminal/severe不增加且完成率不降低；合计实际矩阵变化、后续switch严格减少，总费不增加。逐世界1%只报告，不新增全世界必须低于1%硬门槛。P95/P99保留。费用为资源代理；D仍每槽生成唯一候选。24秒代表2宏观小时，168槽末仅8秒tail，队列不中途清空。

风险标签仅分析：动作前max(pressure_old)>1且max(pressure_new)<1。记录首次满足条件的最多3个片段（前后各2槽）、全部标签经验与样本曝光；不改动作/采样。无标签如实报告，不追加场景。禁止使用旧测试反例训练。

8世界矩阵7560GS、5344新增梯度；4世界预登记预算分支5208GS、2672新增梯度。物理硬上限7896GS；梯度硬上限5344。仅在两臂完成4世界及验证后决定分支：以截至当时所有完整轨迹平均秒/GS的1.25倍估计剩余8世界物理工作，另加实测更新与checkpoint开销的1.25倍及300秒报告预留；剩余活动时间不足即采用4世界分支。决定不读质量指标。测试始终保留2520GS。若连4世界分支不能完成则报告未完成，不缩短轨迹。累计活动≤10800秒并受原43200秒总预算余量约束，工程时间计入。失败、重放与未提交更新尝试计账，不清预算。

每个完整世界保存原始账本与compact；每16梯度保存原子恢复状态，完整块不重复。中途未提交计算如需重算仍占尝试预算，无法完成则停止。父进程限时监督，仅终止自建子进程。运行锁防重复。同一all命令恢复，报告入口不运行物理。缓存绑定全部依赖、case、策略状态和阶段；旧目录只读。

命令：`C:\tool\python\python.exe scripts/exp096_run.py --phase all`；只重建报告：`--phase report`。本轮不开始联合训练或第三臂。完成后分别判断最终目标通过和联合训练研究依据，不把loss/λ/效用改善当最终成功。
