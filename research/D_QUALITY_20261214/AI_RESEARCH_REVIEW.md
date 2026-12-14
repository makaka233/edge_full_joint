# D_QUALITY_20261214 · 当前 Agent-D 提案的独立承载能力

## 运行前登记

从 `f7756bc46ce7189acfe2d4990744f48116cd2d90` 建立 `research/d-quality-20261214`。冻结物理、费用、需求、网络、初始分布、合法动作生成和训练入口。本轮只检查 D 的第一次提案。采用独立空队列起点，直接执行指定矩阵，排除 T 的选择偏差。全程没有策略更新。D 需要给出能服务当前及随后需求的矩阵，T 单独判断何时值得支付切换费。

以真实完整到达批次定义单期独立部署价值，固定调度规则 S。

$$
J_D(X\mid h,S)=\mathbb E\left[-10\frac{1}{N}\sum_i(C_i-A_i)-H(X)\mid h,\operatorname{do}(X), S\right].
$$

时延单位秒，H 表示原持有费。各组首次装入矩阵，不计切换，不用 T 接受率作奖励。长持有期应在同一矩阵下连续推进并按期求和。本次只验证一期间的承载能力，不能推断长期价值。

* 固定 PF_VALUE 的三个已知诊断需求 7401、7402、7403。首个 7200 秒只产生历史，物理计分第二个 7200 秒。复核三日期源指纹，沿用真实后续流量结清。源数据来自 PF_VALUE 执行提交 `e3a99004be3e4632b20ba50e97e36347d0af6b61`。保存原矩阵和对照摘要，避免重新搜索。该批需求不能作为后续未见测试集。
* 每个需求下，用原调度、考虑在途工作量的确定性调度各测上期规划和跨日静态两张矩阵。跨日静态含后见信息，限于参考。复核已知三格，补测静态加在途感知调度。已知格逐项检查请求数、均值、P99、各时延分量、尾部计数和积压。时间统计误差容限为绝对 1e-7 ms、相对 1e-10。
* D 只用同一在途感知调度，初始化 13、14 与三个需求交叉。比较空历史初始部署、真实历史均值提案、循环错配历史均值提案（7401 用 7402，7402 用 7403，7403 用 7401）、真实历史第一次高斯采样。错配只改变已结束的历史，旧矩阵和模型相同。所有提案都经原合法生成一次，无二次修改。记录阶段评分均值与节点相对分量变化、动作差异和可达 CPU 必要条件。实际当期到达只用于事后检验。
* 上限 36 项，每种需求 12 项。相同请求、调度与逐字节相同矩阵仅执行一次，明确标记复用。只在原批全部完成时给均值和价值。沿用每 30 秒检查原批在途超过 2500 或下一 GS 末未结清的计算止损，失败保留时点、在途、已到达和原因，绝不填入超时惩罚或用幸存者均值排名。结论按初始化和需求分别给出。

## 结论与研究决策

**先解决 D 在有限存储下如何给关键阶段分配可达算力。** 原 D 在第二个 GS 的 6 组均值提案全部符合覆盖、RAM 和 SSD 约束，只有 1 组在预算内结清。其余 5 组各有一个阶段，即使独占部署它的所有主机，也处理不完本期到达的工作量。按上一期真实请求率，这五处缺口已经可见。相同请求和调度下，上期规划与跨日静态全部结清。无需先调整环境、削弱 S 或增加 T 的重部署频率。

这是未训练 D 的起点诊断。缺口只对本次固定矩阵和相应需求成立。没有测试训练后的 D、长期保持、策略收敛或独立泛化。

## 1　逐组合结果

数值是完成 E2E 均值，单位 ms。停字后为停止时刻秒数和当时在途请求数。停止是计算预算保护，不取消请求、不构造罚时、不把剩余样本当作完成。相同矩阵复用同一物理结果。

|需求|初始化|空历史初始部署|真实历史均值|错配历史均值|真实历史采样|均值副本|历史改变位数|采样改变位数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|7401|13|375.35|421.86|372.89|282.29|116|5|85|
|7401|14|停 600 / 2507|停 600 / 2507|停 600 / 2507|328.70|114|0|92|
|7402|13|停 60 / 3004|停 60 / 3002|停 60 / 3002|停 120 / 2971|117|0|88|
|7402|14|停 90 / 3684|停 90 / 3684|停 90 / 3684|停 90 / 2680|114|0|92|
|7403|13|停 930 / 2606|停 330 / 2671|停 930 / 2603|停 120 / 2665|117|5|88|
|7403|14|停 150 / 2616|停 150 / 2616|停 150 / 2616|停 90 / 2631|114|0|92|

固定初始化和旧矩阵，仅循环交换历史输入，4/6 对均值矩阵完全一致。探索平均改变 89.50 个位置，错配历史平均改变 1.67 个位置。初始化 14 的三个均值提案与初始部署逐位相同。每种初始化只用了首次噪声，同初始化三次复用同一随机向量，不能推断采样的期望优于均值。

7401、初始化 13 的真实历史相对错配历史慢 48.97 ms。变化仅在节点 7 和 27 上，共 5 位。无线差为零，首段有线、阶段间和 CPU 分别增加 19.86、23.13、5.97 ms。两者的最高阶段集合负荷比均为 0.739。**CPU 下界足以识别某些不能承载的方案，通过该检查仍不能保证低时延。** 本例也不能解释为使用错误历史普遍更好。

## 2　为什么有一百多个副本仍然运行失败

[网络](../../agents/deployment/policy.py#L17-L32)一次给出 896 个高斯均值，逐格共享小网络加独立可学习偏置。[输入](../../simulation/topology.py#L29-L54)含单节点资源、阶段需求、区域统计和旧矩阵，缺乏显式相邻阶段与路径间的交互。[原动作生成](../../agents/deployment/policy.py#L101-L135)先保证覆盖，再按全局分数顺序把仍可容纳的正分单元加入矩阵。一个阶段的高分会占用其他阶段需要的空间。

以下是**事后定位**。阶段与节点均从 0 开始，负荷单位 CU/s。“可放”是在原覆盖步骤结束时，扣除已覆盖副本，仍具备 RAM、SSD 且该阶段分数为正的节点数。各候选单独判断。“实加”是整个附加步骤最终为该阶段增加的副本数。

|需求 / 初始化|阶段|上期负荷|本期负荷|最终可达 CPU|可放|实加|固定矩阵的整批均值下界，秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|7401 / 14|18|6.40|7.08|5.5|11|0|43.565|
|7402 / 13|15|28.31|29.79|14|12|1|612.770|
|7402 / 14|15|28.31|29.79|6|9|0|3245.942|
|7403 / 13|20|24.34|25.19|23|6|1|8.378|
|7403 / 14|20|24.34|25.19|19|4|1|80.925|

例如 7402，初始化 14 给出 114 个副本，阶段 15 只有节点 8 的 6 CU/s。上期规划只有 96 个副本，阶段 15 位于节点 3、13、23，能使用 39 CU/s。单看总数会排错序。更具体地说，初始化 14 在保证覆盖后仍有 9 个该阶段的正分可放位置，随后被其他高分单元占用，最后没有一个变为额外副本。这说明要研究跨阶段资源竞争。未分离随机偏置、特征与生成顺序各自的因果份额，也不能假设把所有正分副本都放进去就好。

**下界证明。** 对单个阶段，设每次工作量为 $w$，本期到达该服务的请求需要平均 $d$ CU/s，固定矩阵可达节点的算力之和为 $F$，本期长 $L=7200$ 秒，全网到达 $N$。纵使该阶段独占这些 CPU，期末至少剩余 $R=[(d-F)L]_+$ CU。期末再过 $u$ 秒，原批至少还有 $[R-Fu]_+/w$ 个请求未完成。对期末后的未完成数积分，得到全批完成时延均值下界 $R^2/(2FwN)$ 秒，尚未计入期内等待。仅对固定部署持续至整批结清成立。表中下界使用整批真实外生到达数，不是停止时的实测 E2E，也没有进入网络或 Reward。

## 3　相同调度下的部署参照

[在途感知调度](../../comparison/physical.cpp#L6-L24)是固定确定性规则，未加载训练后的 S。上期规划只用上一期样本。跨日静态使用第 1、4、8 天的历史样本，有后见优势。这里仅比较首日第二个完整 GS。

|需求|请求数|跨日静态原调度|上期规划原调度|跨日静态在途感知|上期规划在途感知|
|---|---:|---:|---:|---:|---:|
|7401|719,479|235.25|196.95|212.52|185.14|
|7402|1,201,745|553.76|893.56|336.13|405.75|
|7403|1,053,872|266.62|248.89|227.82|217.66|
|请求加权 ms|2,975,096|375.02|496.73|267.87|285.78|
|三窗等权平均原始 Reward|—|−3.7218|−4.6655|−2.7913|−2.8961|

9 个历史完整对照均通过重放核对，新增 3 个静态在途感知结果。统一调度后上期规划胜两窗，受 7402 影响加权慢 6.68%。7402 上期规划和静态的 P99 分别为 1940.05、1078.06 ms。这个对照补齐了 [PF_VALUE](../PF_VALUE_20261214/AI_RESEARCH_REVIEW.md) 的缺项，不能据此排除其他部署在长期需求变动下的动态价值。

## 4　D 如何获得独立反馈

[主循环](../../training/trainer.py#L228-L251)先提案再由 T 决策。[样本筛选](../../agents/timing/policy.py#L223-L242)只保留 REDEPLOY 且矩阵真的改变的提案。[更新](../../agents/timing/policy.py#L285-L337)使用提案到当前 8 次决策组成的块末尾的折扣回报，折扣 0.99。被 KEEP 的候选没有自身执行标签，块内再次换矩阵后的回报仍可能影响较早的样本。这个训练量与独立执行该矩阵的价值不同。

[结算](../../training/trainer.py#L284-L298)只接纳此前各期已结清的请求批次。第 0 期为初始部署，默认 8 GS 只产生 7 次提案。第一个块要求第 1 至 8 期都结清，最早在第 9 期末（第 10 个 GS）更新。[末次排空](../../training/trainer.py#L340-L356)不会补做 D 更新。新增[时序测试](../../tests/native7200/test_formal_training_semantics.py#L112-L146)用单元测试数据验证全 KEEP、一次、两次换矩阵，首次分别使用 0、1、2 条样本。该测试没有提供学习效果证据。

**下一步只建议先检验 D 的评分能否分配稀缺资源。** 保留一次前向和 28×32 完整动作，研究可学习的阶段分量与阶段内节点相对分量，分别表达该阶段争取资源的价值和节点适配度。写成 $s_{kj}=b_k(h)+v_{kj}(h)-\bar v_k(h)$。单纯把已有分数按行分解不会改变任何动作。需要检验的是引入跨阶段竞争信息后，在相同约束、参数预算、初始化分布、调度和训练预算下，能否减少上述承载缺口并同时降低真实 E2E。不要手工固定副本数、用 CPU 硬掩码或在二值输出后修补。把已知三组用于排错，另登记未见需求评价。先看均值矩阵和采样矩阵的实际表现，再接回 T。

独立质量的梯度可先在数学上明确。给定同一历史和固定调度，从同一策略独立抽两份连续评分 $z_1,z_2$，共享外生请求，分别真实执行得到 $J_1,J_2$。令 $g_i=\nabla_\theta\log p_\theta(z_i\mid h)$。在完整结算、动作规则固定、外生流量与评分抽样独立时，$\frac12(J_1-J_2)(g_1-g_2)$ 的期望等于独立价值梯度。交叉项为零，因为给定历史与外生请求后两次抽样独立且得分函数期望为零。概率针对连续评分，不能把它当作二值矩阵概率。该方法只是一项可验证的离线对照，不能在线选优。当前大量样本无法在预算内结清，直接舍弃失败样本会带来选择偏差，因此本轮没有将其用于训练。

## 5　证据、验证和复现

运行提交 `a9c7593eae44dc8d1ad39a3d35af000aee2ec8fb`。36 项中 7 项复用，实际运行 29 次。17 次完整结清，共 15,497,779 个计分到达。12 次止损，累计实际推进 3570 秒，已到达 484,640 个请求。总计 15,982,419 次原批到达，含重复回放，不含后续背景流。完整结果的最大工作量误差 1.86×10⁻¹⁰ 以内，容量误差 7.40×10⁻¹³ 以内。停止项不宣称通过完整结算核验。

[输入与历史对照](../../runs/results/D_QUALITY_20261214/controls.json) · [版本和哈希](../../runs/results/D_QUALITY_20261214/run01/manifest.json) · [实际控制台](../../runs/results/D_QUALITY_20261214/run01/console.txt) · [94 项专项测试](../../runs/results/D_QUALITY_20261214/tests.xml)。编译有 Zig 自带 libunwind 声明警告，进程返回 0。全仓历史回归未在此轮重跑。

|需求|物理与失败记录|实际矩阵、高斯均值与采样值|
|---|---|---|
|7401|[JSON](../../runs/results/D_QUALITY_20261214/run01/quality-7401.json)|[NPZ](../../runs/results/D_QUALITY_20261214/run01/actions-7401.npz)|
|7402|[JSON](../../runs/results/D_QUALITY_20261214/run01/quality-7402.json)|[NPZ](../../runs/results/D_QUALITY_20261214/run01/actions-7402.npz)|
|7403|[JSON](../../runs/results/D_QUALITY_20261214/run01/quality-7403.json)|[NPZ](../../runs/results/D_QUALITY_20261214/run01/actions-7403.npz)|

复现从项目根目录运行。Windows 本机复用已验证引擎，比较入口另编译同源诊断 DLL。其他机器须先准备项目依赖和 C++17 编译器，缺少已有引擎时改用新路径并执行注释中的 prepare。首次输出为 run01，复跑另取未占用的名字。

```powershell
$r = "runs/results/D_QUALITY_20261214"
$env:FAST_NATIVE_BUILD_DIR=(Resolve-Path 'runs/results/FINISH_PF_20261214/build02').Path
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$r/cache/global"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$r/cache/local"
$env:PYTHONDONTWRITEBYTECODE='1'
# $env:FAST_NATIVE_BUILD_DIR = "$PWD/$r/native"
# python -B main.py prepare
python -B main.py physical --d-quality "$r/controls.json" --output "$r/run02"
python -B -m pytest -q -p no:cacheprovider tests/test_comparison.py tests/native7200/test_formal_training_semantics.py tests/test_evolving.py tests/test_native_entry.py --basetemp "$r/test03" --junitxml="$r/test03.xml"
```

<details>
<summary>仅依靠已提交的原始记录复核矩阵、结算、历史对照和下界，无需重新运行物理引擎</summary>

以下 Python 在根目录执行。覆盖步骤复核将所有分数统一平移至非正，严格保持排序，原生成器只执行覆盖。此处只分析已保存的动作，不向物理引擎输入任何修改过的矩阵。

```python
from pathlib import Path
import json, numpy as np
from hashlib import sha256
from comparison.physical import E,S,H,CHAINS,NODE,STAGE,_d_match,validate,pf_total
from agents.deployment.policy import decode_scores_original
from simulation.reward import holding_cost,system_reward
p=Path('runs/results/D_QUALITY_20261214/run01')
controls=(p.parent/'controls.json').read_bytes()
assert sha256(controls).hexdigest()==json.loads((p/'manifest.json').read_text())['controls_sha256']
results=[]
for c in json.loads(controls)['cases']:
    seed=c['seed']
    d=json.loads((p/f'quality-{seed}.json').read_text())
    z=np.load(p/f'actions-{seed}.npz')
    assert d['trace']==c['trace'] and d['history']==c['history']
    a=d['arms']
    assert len(a)==12
    results.append(a)
    for k,old in [('planned_default','planned'),('fixed_default','fixed'),('planned','aware')]:
        _d_match(a[k]['physical'],c['expected'][old])
    for k,m in a.items():
        g=m['physical']
        validate(z[k],False)
        assert sha256(z[k].tobytes()).hexdigest()==m['matrix']
        assert g['arrivals']==d['history']['n']
        if m['reused']:
            assert dict(m,reused=None)==a[m['reused']]
        if g['complete']:
            assert g['errors'][0]<=1e-6 and g['errors'][1]<=1e-8
            assert m['value']==system_reward(g['mean']/1000,holding_cost(z[k]))
        else:
            assert g['reason']=='budget' and g['pending']>2500 and m['value'] is None
    for i in (13,14):
        name=f'i{i}_mean'
        x=z[name]
        v=z[f'i{i}_scores']
        np.testing.assert_array_equal(x,decode_scores_original(v))
        np.testing.assert_array_equal(z[f'i{i}_draw'],decode_scores_original(z[f'i{i}_latent']))
        if a[name]['physical']['complete']:
            continue
        k,=a[name]['observed']['stages']
        s=next(s for s,chain in enumerate(CHAINS) if k in chain)
        before,after=[c['history'][t][s]*S['work'][k] for t in ('prior_rps','observed_rps')]
        F=x[k]@np.array(E['cpu'])
        assert before>F and after>F
        lower=((after-F)*H)**2/(2*F*S['work'][k]*c['history']['n'])
        # Only replay the mandatory coverage pass. Preserve score ranks.
        cover=decode_scores_original(v.astype(float)-float(v.max()))
        assert cover.sum()==28 and (cover<=x).all()
        room=NODE-cover.T@STAGE
        choices=(v.reshape(28,32)[k]>0)&~cover[k]&(room>=STAGE[k]-1e-9).all(1)
        print(seed,i,k,round(before,3),round(after,3),F,choices.sum(),x[k].sum()-1,round(lower,3))
for name in ('fixed_default','planned_default','fixed','planned'):
    print(name,pf_total([a[name]['physical'] for a in results])['mean'])
gs=[m['physical'] for a in results for m in a.values() if not m['reused']]
print(len(gs),sum(g['complete'] for g in gs),sum(g.get('admitted',g['arrivals']) for g in gs))
```

</details>
