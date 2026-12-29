# CLOCKSCORE · 按物理时钟配对联合策略得分

[纯函数](../../training/clockscore192.py) 只做已完成的两臂算术，依赖 NumPy。没有环境调用、采样、拟合、更新或文件读写。[测试](../../tests/test_clockscore192.py) 覆盖有限动作树及可选的已有探针回归。本次未启动任何训练、仿真或联合策略实验。

## 输入约定

$K$ 个绝对机会，每机会 8 个 900 秒帧。两臂必须共享同一外源、机会窗口与采样前冻结的同一联合策略版本。各自完整自然结清，排空时长、T 的选择、D 调用及路径长度、S 事件时刻均可不同。严禁按第几次触发或第几次分派配对，也不能把长臂截到短臂的末事件。

~~~python
from training.clockscore192 import ClockArm, score_pair

a = ClockArm(arrays_a, visits_a, row_a, stats_a, external_id, policy_id, s_key, 0)
b = ClockArm(arrays_b, visits_b, row_b, stats_b, external_id, policy_id, s_key, 1)
out = score_pair(a, b, widths=(3, 5, 64))
~~~

默认宽度用于 [s_clock](s_clock.py) 的小型核验，顺序为 T、D、S。正式接入时提供真实宽度。三块对应独立参数向量，若将来共享参数，须在相同参数坐标上合并各项对共享参数的真实得分。

| 输入 | 必需字段与含义 |
|---|---|
| arrays | 沿用 s_clock.execute 的 trigger、x、frame、history、state、counts。trigger[0] 为 −1，只有初装 D。后续 0 表示保持，1 表示触发。x 有 K 张实际矩阵，保持沿用前张。frame 为 8K×24 的原物理账本。history 为每帧各接入点、业务的实际到达数。 |
| visits | 按绝对机会顺序，只放真实发生的 T、D 路径。每条有 kind、step、seed、ids、lp、scores、masks。每个动作一行，scores 为已选动作对数概率对参数的导数，masks 是每行按 NumPy 默认位序 packbits 后的 uint8。T 选择与 trigger 对齐。D 的末码为矩阵单元数，表示 STOP。保持时没有 D 记录。 |
| state、counts | state 的 K 行依次保存实际时刻、累计驻留面积、累计完工时延、S 累计 logp、S 累计得分、S 累计面积积分。每行从系统起点累计，见 [s_clock.hpp](../../simulation/edge192/experimental/s_clock.hpp)。counts 前六列为帧数、到达数、完工数、活跃数、S 次数、S 自由选择数。末行在自然结清后读。 |
| row、s_report | row 取 World.summary 的 hash、requests、decisions、free、total、elapsed_physical。s_report 取 [SScore](../../simulation/edge192/experimental/s_score.hpp) 关闭后的 events、free、drain_events、drain_free、sum_logp、final_area、score、gradient。gradient 指正驻留面积的未折扣积分。 |
| 身份 | external_id 绑定系统、时钟、到达流及供给等外源。policy_id 绑定权重、预测器、随机分布与实现。s_key 与 s_arm 组合须确实参与分派生成。两条臂可用同 key、不同 arm 的 [独立计数器地址](../../simulation/edge192/experimental/s_race.hpp)。旧共享分派流仅补上标签不能满足条件。 |

函数检查路径和矩阵对账、掩码中的已选位置、强制选择得分为零、随机地址重用、请求与分派数、时间和末步结清、累计面积及 S 终报一致性。缺必要记录或检查失败会报错。来源身份、真实条件概率、合法可延续性、掩码生成、状态因果性、S 事件是否完整进入积分仍须由调用方及独立物理核验保证。每事件的输入、选择与另一臂同一真实时刻的面积无法从边界累计量反演。

## 计算原理

以完整系统驻留面积为正成本。$A^a_k$ 为臂 $a$ 在机会 $k$ 开始前的面积，$A^a_0=0$，$A^a_K$ 包含最终自然排空。$c^a_k=A^a_{k+1}-A^a_k$，末段只计一次结清。$\ell^a_e=\nabla\log p(a_e\mid h_e)$ 使用行为策略和该事件前可见信息。$P^a_k$ 为至第 $k$ 段结束发生的全部得分累计。每个实际 T、D 动作只在所属机会开头发生，D 先将整条有序路径得分求和。初装时 T 为空，保持时 D 为空。此前的 D 得分在保持时仍影响后续面积。

S 在实际资源事件上分派，含排空阶段。令 $I^a(t)=\int_0^t P^a_S(u)\,dA^a(u)$，在加入新得分前先用旧得分积分至当前时刻。最后补到该臂自然结清。令每段贡献 $R^a_k$ 依 T、D、S 三块拼接为

$$
R^a_k=\left(c^a_k P^a_{T,k},\ c^a_k P^a_{D,k},\ I^a_{k+1}-I^a_k\right).
$$

自身 S 部分严格使用实际积分。若简单改成 $c^a_kP^a_{S,k}$，会把本段分派前已经发生的成本也乘上本次得分。多出的项在标准得分条件下可能具有零期望，但改变样本及方差。漏掉结清事件则可能直接遗漏未来成本导数。

返回 raw_intervals 为两臂 $R$ 的平均，paired_intervals 为

$$
\frac12\left(R^a_k+R^b_k-c^b_k P^a_k-c^a_k P^b_k\right).
$$

每行按**产生成本的时间段**记账。跨段求和得 raw 与 paired。交换求和顺序，每个事件的原始权重都是本臂结清总面积减事件发生前面积。对臂基线是对臂从该事件所在机会开始到其自身结清的全部面积。对臂时间起点统一按机会索引，绝不假称两臂 S 事件同时发生。两臂排空只归入各自最后一段。T、D 两块等价于在每个绝对机会，将后缀成本差乘当次两臂得分差的一半。

给定外源和冻结参数，两臂动作随机流须条件独立。给定自身动作前历史和独立对臂后，当前动作得分仍为零均值，故上述基线不改变理想分类策略下原始有限时域梯度的条件期望。对臂的未来成本仅在结清后作停止梯度的对照，不能泄漏给策略。共享动作噪声、用当前动作之后的本臂信息拟合本批基线、错误重放或漏记自由分派可引入偏差。地址不同无法证明统计独立性，有限随机源及浮点数也有误差。未证明这一对照能降低方差。

## 全请求口径

返回 area 为两臂总面积的平均，requests 为其中一臂的请求量。配对用同一外源，因此报告全请求时延时取所有系统 area 之和除以 requests 之和。raw 与 paired 都是未缩放的正面积梯度。若请求量外生，优化总体 $\mathbb{E}[A]/\mathbb{E}[N]$ 的方向可用平均面积梯度，除以固定总体平均请求数只改变尺度。在指定外源样本上，对所有系统梯度求和后除该样本总请求数，针对该样本的全请求均值。将每个系统先除自身请求数再等权平均会改为系统等权目标。随机小批分母一般也不能宣称对总体比值无偏。按动作数、触发数、部署长度或每对梯度范数归一化均未在此执行。输出取正成本符号，不能当成应当上升的奖励方向。

## 核验与边界

内存枚举使用一行两节点、两次机会、两条请求的有限概率树。两种初始顺序、选择继续或 STOP、单位置强制与双位置随机 S、依前一分派结果选择保持或重部署、结清期分派均显式计入。单臂 46 条路径、双臂 2,116 对全部按概率求和。参数为 $(0.41,-0.26,0.36)$。完整期望面积 6.951177748732321，raw 和 paired 的期望梯度分别约为同一个向量 $(0.07570008,0.19524425,0.36738260)$。用步长 $2\times10^{-5}$ 对完整期望成本作中心差分，最大绝对误差 $1.19\times10^{-10}$。另有绝对机会错位、等调用数不同时刻、强制动作、共享键、掩码、缺失字段、结清及错误积分的反例。

可选回归读取 [s_clock_a 原档](../../runs/results/REBUILD192/s_clock_a/evidence_25gmn73x/summary.json)。先核对清单 SHA-256，重用两对已完成的数值探针历史。原档没有单独保存 SScore 关闭对象，因此从最后一次原生边界快照与事件计数重建该字段，再用独立原始事件逐条重算两种梯度。三块向量误差以 $\lVert\Delta\rVert/\max(1,\lVert g_\mathrm{ref}\rVert)$ 计，最大 $5.39\times10^{-15}$ 以内。该回归无法替代正式接入时独立核对真实终报。两组探针均为人工小样本，训练质量、长期稳定性、泛化和更新效率仍未验证。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:CLOCKSCORE_PROBE='runs/results/REBUILD192/s_clock_a/evidence_25gmn73x'
python -B -m pytest -q -s -p no:cacheprovider tests/test_clockscore192.py
~~~

本次 27 项通过。未指定 CLOCKSCORE_PROBE 时仅跳过可选归档回归，其余 26 项不读取模型或实验数据。
