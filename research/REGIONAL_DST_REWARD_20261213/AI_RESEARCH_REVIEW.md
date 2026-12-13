# D 提供优质部署，T 决定是否切换

**REGIONAL_DST_REWARD_20261213 · Reward 与长期优化目标设计**

[建模起点 `49396aa4a7b935632cd9191d7aa3da3b4c8dbd06`](https://github.com/makaka233/edge_full_joint/tree/49396aa4a7b935632cd9191d7aa3da3b4c8dbd06) · [封版环境](../ENV_FINAL_20261213/AI_RESEARCH_REVIEW.md) · [原始逐窗数据](../../runs/results/ENV_REGIONAL_20261213/review/periods.csv) · [本轮复算](../../runs/results/REGIONAL_DST_REWARD_20261213/repricing.json)

**本轮划分职责，提出待审费用。** D 要提交一张既能承载当前与近期需求，又不过度占用存储的完整合法矩阵。即使 T 始终拒绝，给定同一份物理证据，这张矩阵的质量分也必须相同。T 负责比较当前生效的部署矩阵、候选部署矩阵、切换费用和等待机会。S 在实际部署上逐阶段调度。系统只结算一次真实回报。全文的部署方案仅指原有 28×32 阶段 × 节点二值矩阵。

本轮更新[上轮第 4 节](../REGIONAL_DST_MODEL_20261213/AI_RESEARCH_REVIEW.md)的用途。将其中的 $Q_0+p(Q_1-Q_0)$ 更名为**给定提案的系统期望价值**，仅用于联合行为分析。原先单列的固定持有质量升为 D 的主要目标。原文和历史数据保留。本轮没有修改任何策略、配置、实际计价或仿真行为，新增 0 GS。

## 1　为什么 D 不能优化 T 的采纳结果

假设当前部署的等价负担为 400 ms。相同需求下，甲为 380 ms，乙为 390 ms。仅为说明，设两者切换费均为零，T 采纳概率分别为 10% 和 90%。

| 候选 | 实际使用时的改善 | 考虑采纳后的期望改善 |
|---|---:|---:|
| 甲 | 20 ms | 2 ms |
| 乙 | 10 ms | 9 ms |

优化最后一列会鼓励 D 提交乙。**D 应当优先提出甲。** 如果 T 低估甲，应该检查 T 的观测、预测或信用。反过来，甲也可能质量优秀，但眼下的提升尚不够回本，此时 T 正确 KEEP，D 的质量评价仍然成立。

即使不显式奖励采纳率，按采纳样本筛选、用采纳概率乘回报、让实际持有期决定标签长度，都会将 T 的偏好带回 D。把概率从反向传播中断开仍会改变样本权重。当前 [StrictP8](../../agents/timing/policy.py#L224-L251) 只保留 REDEPLOY 且矩阵确实变化的提案，[更新时](../../agents/timing/policy.py#L285-L316)使用块末之前的实际联合回报。**当前程序尚不满足本设计。**

## 2　三个学习问题与一套系统指标

### D　给定当前信息，这张矩阵接下来能承载多好

给定时刻 $k$ 的物理快照 $h$，待评价候选 $y$，固定调度策略版本 $s$。从该快照安装 $y$ 并连续使用预定的 $L$ 个窗，期间 S 仍根据实际队列派发，不再向 T 询问是否继续。以秒计的全请求惩罚均值为 $P_j$，归一化占用为 $F$。定义越大越好的质量

$$
W_L(h,y;s)=-\mathbb E\left[
\frac{1}{L}\sum_{j=k}^{k+L-1}
\left(10P_j^{\,y,s}+\alpha F(y)\right)
\ \middle|\ h,\ \mathrm{hold}(y,L)
\right].
$$

期望覆盖给定当前信息的可能未来。策略只能用当前与历史观测，离线回放可以利用事后实现的请求。若检验多日需求，建议预先固定 **48 小时（24 GS）** 为 D 的主要评价时长，另列首窗、8、24 小时结果。8 小时仍可用于短期对照，避免用准备期更新节奏替代部署价值时长。若研究三天以上的持续收益需另有更长记录。不要按候选、时段、T 是否采纳或实际持有多久来挑选长度。上述时长仅供研究审定。

- $W_L$ 只统计这 $L$ 个到达窗，使用同一结束规则，末端保持该矩阵直至评分请求到期。旧请求留在系统竞争，已派阶段保留目的地。另记旧请求受影响的时延差，由 T 和系统计入原窗。D 的质量不承担从原部署切换的费用。
- 质量取决于起点、需求和 S。对比时固定这些条件及可对齐的随机键，让队列自由演化。T 改变以后面对的真实状态是允许的交互。改变 T 导致样本构成变化时，用同一批独立保存的起点和冻结 S 做前后对照。
- 用固定参考起点分布 $\mu$，评价 $J_D=\mathbb E_{h\sim\mu,\,y\sim\pi_D}[W_L(h,y;s)]$。训练采样与确定性输出分别报告。D 的模型选择依据为独立起点上的确定性承载质量，另查超时、尾延迟与各业务损益。禁止用采用率、T 的 Q 值、换位幅度、系统日历胜率或切换费给 D 排名。
- D 一次形成完整的 $28\times32$ 合法二值动作，初次生成可用覆盖、RAM、SSD 约束。T 接受时逐位执行。固定持有分支只评估当次提案，不在线选优，不要求正式策略强制换位。

**从哪里获得拒绝方案的证据。** 沿用此前讨论的稀疏诊断思路。未来在 D 出案与 T 决策之前，仅按日型、时刻和已观测负载分层抽取起点，记录入样概率 $q(h)>0$。保存起点、原候选、S 版本与随机键。入样后不论 KEEP、同矩阵或实际切换，都给原候选同样的固定持有评价。即使实际接受，若 T 提前切换或 S 版本发生变化，也不能拿不等长的事实片段代替。无可靠分支时标为缺失，现有部署的回报不能补给 D。

设 $I$ 为入样指示，$\widehat W$ 是按以上规则得到的样本。若抽样条件独立且选中样本均有效，则

$$
\mathbb E[I\widehat W/q(h)\mid h,y]=W_L(h,y;s).
$$

该式只校正起点抽样。不能恢复未覆盖状态、因过载而失败的分支或不同策略版本的偏差。未来若用策略梯度，在固定起点和 S 的条件下可核对 $\mathbb E[(I/q)\nabla\log\pi_D(y\mid o^D)(\widehat W-b(h))]$，基线不得依赖当次候选。若采样潜变量，必须使用其真实行为分布。禁止让 T 的损失、采纳预测或共享表示的反向梯度绕过上述限制。该式给出验证依据，未指定新优化器。

### T　现在切换，比继续持有并保留以后再换的机会好多少

$$
\Delta_T(o^T,y)=
\mathbb E[G^{\mathrm{REDEPLOY}}-G^{\mathrm{KEEP}}\mid o^T,y].
$$

两侧从同一快照、同一候选和同一请求流出发，只强制第一次命令。后续用相同的策略规则分别继续，允许未来的候选和动作不同。$G$ 是到共同终点的系统净回报，包含持有费、当次切换、以后再切换与旧在途请求的可变影响。部分观测时只能按 T 实际可见的候选特征估计。期望净值大于零才值得立即换，平局建议 KEEP。没有规定换位频率。

现有历史日历只提供固定动作序列的证据。未来 48 小时分支可在 2、8、16、32、48 小时记账，末端未回收记为该时域内未回收。短分支不能证明更长期的收益。全系统评价建议用统一 168 GS 连续区间，不在第 8 个窗重置物理系统，跨区间继续时也不把检查点当成物理终止。

### S　利用当前可用资源

沿用原阶段反馈和合法动作，不给每次派发重复发放整窗 Reward。对有实际派发的请求，无线时长减去所有未折扣阶段奖励之和，等于该请求实际完成时延或 11.5 秒超时惩罚。这个恒等式只核对本请求。一次派发还可能改变别人的等待，作为独立诊断，不新增 S 奖励。S 的学习贡献需在相同部署矩阵序列上与相同先验下的未训练策略比较。

## 3　数天级变化与费用，应分开设计

**保留 2 小时决策周期，先检查什么在变。** 分钟到小时的请求波动会改变排队，S 可以及时分流。若连续数日某区某类服务相对其他区域持续增加，优质部署可能随之变化。T 每 2 小时仍可重新比较，在短暂逆转时也可继续 KEEP。数天的需求持续性、D 的评价时长、经济回本时间与一次实际部署的持续时间是四个不同的量。

### 现有输入有多强的跨日变化

按原 `regional` 输入，以 16041、16042 各读取 28 天，每 15 分钟一个强度快照。每个时刻把 AP 合并为 4 区，保留 10 种服务，归一化为 40 项占比向量 $v(t)$。变化量取 $\tfrac12\sum_i|v_i(t)-v_i(t')|$，即重新分配多少需求份额才能从一种构成得到另一种。下表为所有匹配时刻的均值。

| 比较 | 每种子时间对 | 16041 | 16042 |
|---|---:|---:|---:|
| 相隔 12 小时 | 2640 | 50.53% | 50.20% |
| 相邻两天同一时刻，同为工作日或同为休息日 | 1920 | 0.77% | 0.59% |
| 相邻两天同一时刻，工作日与休息日交替 | 672 | 23.15% | 23.23% |
| 相隔一周同一时刻 | 2016 | 0.72% | 0.70% |

这是输入构成的总变差距离，不能解读成请求量增长率、用户迁移率、时延改善或独立重复次数。调用了[原生成器的当前强度](../../simulation/demand.py#L448-L524)，未生成请求或推进物理引擎。原有 28 天正弦项以 ±4.5% 作用于总强度，在同一时刻归一化后公共倍数相消。总量仍能改变竞争。工作日与休息日已提供多日差异，但同类日期的业务构成重复性很强。

**待验证的方向。** 保留通勤、日内峰谷和周末。先在原环境检查同一部署矩阵跨工作周和周末是否持续占优。若证据不足，另立候选环境检验例如连续 2–5 天的园区作业、区域活动或设备批次，令移动目的地或固定设备业务份额平滑变化。发生区域、服务、持续期和强度须在运行前确定分布，且与任何预先选定的矩阵无关。对照保持相同总需求预算、硬件与服务参数。再看独立种子上优势能否跨夜并覆盖费用。不能把一天复制多遍、拉长物理秒数、强制持有数日或专门提高切换费来证明这一点。

**只延长 D 的评价时长有风险。** 如果某个固定部署在稳定运行后的各窗期望得分满足 $w_{j+12}(y)=w_j(y)$，那么任意起点的 24 窗总分都等于 $2\sum_{j=0}^{11} w_j(y)$。对所有候选都成立时，48 小时评价给出的排序与出发时刻无关，可能始终选中同一张全天综合表现较好的矩阵。真实队列有记忆，且周末和事件会打破周期性，所以这是条件推论。应先查不同起点上的优势能否连续跨夜，再决定多日目标是否合适。

### 系统 Reward 和定价推导

沿用[系统账本](../../simulation/reward.py#L13-L31)。$P_k$ 为按到达窗统计的全请求惩罚时延均值，完成按真实秒数，物理截止 1.5 秒，超时整笔 11.5 秒。令 $r_n(Z),d_n(Z)$ 为矩阵 $Z$ 在节点 $n$ 上的 RAM、SSD 容量占比。

$$
F(Z)=\frac{1}{16}\sum_{n=0}^{31}[r_n(Z)+d_n(Z)],\qquad
G_k=F(X_k\setminus X_{k-1})+0.25F(X_{k-1}\setminus X_k),
$$

$$
R_k=-10P_k-\alpha F(X_k)-\beta G_k,\qquad
J_K=\mathbb E\left[\sum_{k=0}^{K-1}R_k\right].
$$

$X_k$ 是实际生效矩阵。首次装入收持有费，首次切换费为零。相同矩阵无变更费。按相同长度、不折扣的累计回报评价。跨窗请求仍按到达期结清一次，末尾保留 1.50001 秒真实竞争。系统 $R_k$ 不再另加 D 的 $W_L$、T 的差值或 S 的逐阶段反馈。

**等价毫秒。** 每窗增加 0.1 单位费用需要 10 ms 的惩罚时延改善来抵消。实际 E2E、等价费用和系统回报分别报告。原系数为 $\alpha=0.08,\ \beta=0.04$。以下为对业务偏好的解释，未写入配置，不能由一个 10 ms 偏好唯一确定。

1. **持有。** $F/4$ 为节点等权、RAM 与 SSD 等权的平均占用。暂把平均占用相差 25 个百分点作为明显的资源差异，量级相当于四个等规模区域中的一个。若每期多占用这些资源需快 10 ms 才值得，则 $\alpha=0.1/(4\times0.25)=0.10$。这项价格评价持续使用的效率，适用于 D 和系统。没有附加副本密度或数量目标。
2. **切换。** 取四区各一个标称快速站，每站将一个 2.75 GiB RAM、6 GiB SSD 的重阶段换为等大小的另一阶段，之后换回。阶段 7、19、25 具有该规格。按[标称容量](../../configs/city_regional.yaml)，单份 $f=(2.75/4.25+6/8.5)/16=0.084559$。每方向新增与撤销各 $4f$，两次变更合计 $G=10f$，持有差为零。若持续快 10 ms、经过 $m$ 个窗恰好覆盖这次往返，$\beta=0.1m/(10f)$。这是定价算例，真实矩阵按逐位增删计费。
3. **长期收支。** 设切换后每期比保持原部署快 $\delta_k$ ms，额外占用 $\Delta F_k$。整个比较区间的增益为 $\sum_k(0.01\delta_k-\alpha\Delta F_k)-\beta\sum_k\Delta G_k$。日间改善与夜间损失均要计入。10 ms 预算只能使用一次。若每天固定快 5 窗、每窗快 20 ms，其余 7 窗各慢 15 ms，全天净时延已经亏 5 ms 的窗差之和，维持更多天也无法回本。此例假设持有费相同。

### 用现有一天的轨迹复算多种价格

固定原有 P3 调度和实测矩阵序列，按每种价格重新计算定时分阶段相对三张常驻方案中累计回报最高者的日净收益。四组、各价格下该对照均为混合常驻。正数表示定时方案的系统净回报更高。

| 标称往返回本假设 | 持有系数 | 切换系数 | 工作日 16043 | 工作日 16044 | 休息日 16043 | 休息日 16044 |
|---|---:|---:|---:|---:|---:|---:|
| 原价 | 0.08 | 0.0400 | +6.861 | +7.718 | +1.945 | +1.889 |
| 8 小时参考 | 0.10 | 0.4730 | +6.387 | +7.242 | +1.707 | +1.651 |
| 1 天 | 0.10 | 1.4191 | +5.344 | +6.196 | +1.183 | +1.127 |
| 2 天 | 0.10 | 2.8383 | +3.781 | +4.627 | +0.398 | +0.341 |
| 3 天 | 0.10 | 4.2574 | +2.217 | +3.058 | **−0.387** | **−0.445** |

**“2 天”与“3 天”只改变标称价格，表中全部是同一批 24 小时记录。** 已知动作未因价格变化重新优化。不能从表中选出最佳费率，也不能将日历方案亏损归咎于学习型 T。旧对照等待空闲切换，正式训练即时切换，统一前不得合并两类结果。

8 小时参考价下，定时分阶段平均全天成本分解为时延 46.5581、持有 3.7867、切换 0.3919，约占 91.76%、7.46%、0.77%。低总占比不能说明单次切换便宜。只把持有系数从 0.025 提到 0.25，四组平均日净优势仅从 4.239 变为 4.262。三张部署矩阵都含 111 个阶段副本，无法充分识别新增副本的价值。需要在同一起点、同一 S 下另查不同合法占用量的矩阵。

独立报告按请求加权的完成和惩罚 E2E、完成 P99、超时、终态积压、每项服务和分区损益、持有费及切换费。若完成均值维持 400 ms，超时率上升 0.1 个百分点仅惩罚均值就增加 11.1 ms。保留这一事实，禁止新增重复的超时惩罚。相同长度的逐窗 Reward 和不能用全天请求均值乘窗数代替。

## 4　独立质量检验与研究边界

**时域会改变最佳方案。** 以午夜共同空队列为起点，分别真实使用居家、日间、混合三张固定部署矩阵，按 $\alpha=0.10$ 计算 $-100W_L$ 的单次样本。数值为等价 ms/窗，含持有费，不含任何切换费，越低越好。工作日 16041、硬件 16043 的结果如下。

| 自午夜连续使用 | 居家 | 日间 | 混合 |
|---|---:|---:|---:|
| 8 小时 | **416.79** | 546.41 | 432.70 |
| 16 小时 | 510.08 | **485.36** | 493.96 |
| 24 小时 | 492.42 | 661.67 | **482.88** |

四组都是前 8 小时居家最优、全天混合最优。后续窗口已经有不同队列，不能截取任意一段充当同状态分叉。这些仅是已有矩阵与固定 P3 的样本，没有任何 48 小时质量标签。

**用 T 偏好做反例检验。** 4 组 × 4 个观测时长 × 三个候选各 5 种假设采纳概率，共 2000 组代数检查。同一质量 $w$ 的独立证据在两种命令下都可得到时，$pw+(1-p)w=w$。以三个 logit 为零的 softmax 为数学例子，直接对三个 logit 求导得到 $(w_i-\bar w)/3$。扰动概率后所有独立分数和梯度差均小于 $10^{-12}$，排名不变，包含 16 组全 KEEP。负对照以三者最低质量作共同 KEEP 基准，混入假设采纳概率后，670 组让真实承载最优者严格落后。该比例只描述构造的网格。它验证了公式，未验证训练器，也不表示任何真实 T 的错误率。

**下一步的通过条件**

1. 固定快照、候选、随机键及 S，翻转 T 的输出和假设概率。检查 D 的抽样资格、标签、权重、梯度和模型排序全部不变。未获得独立执行证据时保留缺失，不能通过空样本验收。
2. 将每两小时继续决策、固定日历、强静态与可见信息下自主切换放在一致的物理执行规则下。另测从开局就使用候选的路径。跨日检查连续净收益、回本后是否再次转负、全日和分时段的超时与积压。
3. 首先保留原环境作为对照。多日需求假设及价格须在独立测试前锁定，用独立需求与硬件交叉验证。若仅调高切换价格就让 T 长期 KEEP，不能由此证明环境支持多日动态收益。没有启动多日物理运行、算法改造或训练。

<details>
<summary>零 GS 复算与检验代码</summary>

从项目根目录使用已有 Python 3.11 环境。`local` 必须是新目录。主入口的配对结果、逐窗表和争用诊断 SHA256 与原回执一致，[原 72 项回归](../ENV_FINAL_20261213/REPRODUCE.md)本轮全部通过。原 240 条方案窗口含复用前缀，历史为 224 个物理 GS。

```powershell
$ErrorActionPreference='Stop'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$dir='runs/results/REGIONAL_DST_REWARD_20261213/local'
if (Test-Path -LiteralPath $dir) { throw 'Choose a fresh directory' }
New-Item -ItemType Directory -Path $dir | Out-Null
git rev-parse HEAD | Set-Content -Encoding ascii "$dir/source.txt"
python -B main.py city-review --input runs/results/ENV_REGIONAL_20261213 --output "$dir/review" > "$dir/ledger.log"
if ($LASTEXITCODE) { throw 'city-review' }
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py tests/test_city_coupling.py --basetemp "$dir/regression"
```

下方独立计算在仓库根目录用 `python -B -` 读取，只需要项目依赖与已提交数据。`training_steps=336` 供生成器设定 28 天的输入时域，不创建训练器，不提交到达，不运行物理仿真。比较 [repricing.json](../../runs/results/REGIONAL_DST_REWARD_20261213/repricing.json) 时原账绝对容差为 $10^{-8}$，价格表每行依次为持有、切换系数。`proposal` 代表 8 小时定价参照。其余时长均在 `payback_*` 键下。

```python
import csv, hashlib, json, math
from itertools import product
from pathlib import Path
from statistics import mean
root = Path("runs/results")
src = root/"ENV_REGIONAL_20261213"
final = root/"ENV_FINAL_20261213"
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
ref = read(final/"verification.json")
for p,h in ref["recomputed_identical_sha256"].items():
    if "/review/" in p:
        assert sha(root/p) == h
sources = read(src/"review/paired.json")["source_sha256"]
assert len(sources)==44 and all(sha(src/p)==h for p,h in sources.items())
ledger = src/"review/periods.csv"
rows = list(csv.DictReader(ledger.read_text(encoding="utf8").splitlines()))
assert len(rows)==240
ram,ssd = read(Path("configs/city_regional.yaml"))["tiers"]["C"][1:]
f = (2.75/ram+6/ssd)/16
alpha,beta = .1, .4/(10*f)
prices = {"old":(.08,.04), "hold_only":(alpha,.04), "switch_only":(.08,beta),
          "proposal":(alpha,beta), "hold_low":(.025,beta), "hold_high":(.25,beta),
          "payback_4h":(alpha,beta/2), "payback_16h":(alpha,2*beta),
          "payback_24h":(alpha,3*beta), "payback_48h":(alpha,6*beta), "payback_72h":(alpha,9*beta)}
assert math.isclose(10*f*beta,.4) and math.isclose(alpha*4*.25,.1)
out = dict(source="49396aa4a7b935632cd9191d7aa3da3b4c8dbd06", new_gs=0, training=False,
           historical_files=44, ledger_sha256=sha(ledger), rows=len(rows), prices_alpha_beta=prices,
           nominal_stage_F=f, groups={})
fixed = ["split_home","split_office","split_mixed"]
arms = fixed+["calendar","whole_calendar"]
def held(P,F,L):
    return mean(1000*p+100*alpha*u for p,u in zip(P[:L],F[:L],strict=True))
errors=[]
for group in sorted({w["group"] for w in rows}):
    seed,key=group[1:].split("_r")
    snap=final/("regional_"+key+".json")
    assert sha(snap)==ref["delivery_files_sha256"][snap.name]
    cfg=read(snap)["config"]
    case=next(c for c in cfg["cases"] if c["seed"]==int(seed))
    assert all((cfg["services"]["ram_stage"][i],cfg["services"]["ssd_stage"][i])==(2.75,6) for i in [7,19,25])
    def load(x):
        return sum(cfg["services"][r+"_stage"][i]/cfg["profile"][r+"_node"][n]
                   for i,n in sorted(x) for r in ["ram","ssd"])/16
    arms_data={}
    for arm in arms:
        ws=[w for w in rows if (w["group"],w["arm"])==(group,arm)]
        assert [int(w["gs"]) for w in ws]==list(range(1,13))
        P,F,G=[],[],[]
        for j,w in enumerate(ws):
            x={(i,n) for i,ns in enumerate(case["hosts_by_stage"][w["layout"]]) for n in ns}
            if j==0: prev=x
            if arm in fixed: assert x==prev and w["layout"]==arm
            n=int(w["n"])
            assert n==int(w["completed"])+int(w["timeout"]) and n>0
            assert len(x^prev)==int(w["toggled"]) and len(x)==int(w["replicas"])
            p=(float(w["done_s"])+11.5*int(w["timeout"]))/n
            u,g=load(x),load(x-prev)+.25*load(prev-x)
            errors.extend(abs(v-float(w[k])) for k,v in [
                ("reward",-10*p-.08*u-.04*g),("holding",.08*u),
                ("switch",.04*g),("penalized_ms",1000*p)])
            P.append(p);F.append(u);G.append(g)
            prev=x
        arms_data[arm]=(P,F,G)
    def score(arm,price):
        h,c=prices[price]
        return [-10*p-h*u-c*g for p,u,g in zip(*arms_data[arm],strict=True)]
    daily={q:{a:sum(score(a,q)) for a in arms} for q in prices}
    gain={q:s["calendar"]-max(s[a] for a in fixed) for q,s in daily.items()}
    best={q:max(fixed,key=v.get) for q,v in daily.items()}
    a,b=score("calendar","proposal"),score("split_home","proposal")
    assert a[:4]==b[:4]
    _,fc,gc=arms_data["calendar"]
    _,fh,_=arms_data["split_home"]
    byL={L:{s:held(*arms_data[s][:2],L) for s in fixed} for L in [1,4,8,12]}
    out["groups"][group]=dict(held_cost_ms=byL,best_static_by_price=best,
        daily_R={q:daily[q] for q in ["old","proposal"]}, gain_over_best_static_R=gain,
        daily_calendar_cost_R=dict(latency=10*sum(arms_data["calendar"][0]),holding=alpha*sum(fc),switch=beta*sum(gc)),
        round_trip_ms_per_daytime_window=100*(alpha*(sum(fc)-sum(fh))+beta*sum(gc))/5,
        calendar_minus_home_cumulative_R={h:sum(a[:4+h//2])-sum(b[:4+h//2]) for h in [2,4,8,10,16]},
        switch_break_even_beta_vs_mixed=(daily["proposal"]["calendar"]-daily["proposal"]["split_mixed"])/sum(gc)+beta)
assert len(out["groups"])==4 and all(e<1e-8 for e in errors)
out["max_abs_ledger_error"]=max(errors)
out["average_gain_over_best_static_R"]={q:mean(g["gain_over_best_static_R"][q] for g in out["groups"].values()) for q in prices}
out["average_daily_R"]={q:{a:mean(g["daily_R"][q][a] for g in out["groups"].values()) for a in arms} for q in ["old","proposal"]}
# Algebraic stress test on constant-layout measurements. No policy rollout.
def centered(v):
    return tuple((x-mean(v))/len(v) for x in v)
tests,flips,missing=0,0,0
for g in out["groups"].values():
    for costs in g["held_cost_ms"].values():
        q=tuple(-costs[a]/100 for a in fixed)
        ranking=sorted(range(3),key=q.__getitem__,reverse=True)
        # Uniform three-way softmax at zero logits, used only for a derivative check.
        grad=centered(q)
        for probs in product([0,.25,.5,.75,1.],repeat=3):
            tests+=1
            missing+=int(sum(probs)==0)
            # A preselected sample exists equally often on either T arm.
            recovered=tuple(math.fsum((p*y,(1-p)*y)) for p,y in zip(probs,q))
            assert max(abs(x-y) for x,y in zip(recovered,q))<1e-12
            assert max(abs(x-y) for x,y in zip(grad,centered(recovered)))<1e-12
            assert sorted(range(3),key=recovered.__getitem__,reverse=True)==ranking
            # Negative control: hypothetical common KEEP quality, no switching fee.
            base=min(q)
            gated=tuple(base+p*(y-base) for p,y in zip(probs,q))
            flips+=int(max(gated)>gated[ranking[0]]+1e-12)
assert tests==2000 and missing==16 and flips>0
out["synthetic_acceptance_grid"]=dict(cases=tests,all_keep=missing,
    independent_rank_changes=0,independent_gradient_tolerance=1e-12,
    negative_control_strict_top_losses=flips)
# Offline input statistics only. No arrivals, agents or physical advances.
import os, numpy as np
os.environ.update(EDGE_CITY_RESOURCE="16043", EDGE_CITY_PROFILE="regional")
from simulation.demand import CityDemand
def mix_audit(seed):
    d=CityDemand(seed,training_steps=336)
    assert d.dt==900 and d.plan.config==read(final/"regional_16043.json")["config"]["demand_config"]
    a=np.stack([d.rates(t).reshape(4,8,10).sum(1).ravel() for t in range(0,28*86400,900)])
    x=a/a.sum(1,keepdims=True)
    def tv(k):
        return .5*np.abs(x[k:]-x[:-k]).sum(1)
    i=np.arange(27*96)//96
    change=(i%7>=5)!=((i+1)%7>=5)
    pools={"lag12h":tv(48),"lag24h_same_type":tv(96)[~change],
           "lag24h_type_change":tv(96)[change],"lag7d":tv(672)}
    return {k:dict(pairs=len(v),mean_tv=float(v.mean()),p90_tv=float(np.quantile(v,.90))) for k,v in pools.items()}
out["input_mix_28d"]={s:mix_audit(s) for s in (16041,16042)}
print(json.dumps(out,indent=2,sort_keys=True))
```

</details>
