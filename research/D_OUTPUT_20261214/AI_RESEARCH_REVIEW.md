# D_OUTPUT_20261214 · 部署动作和网络输出

## 运行前登记

从 [D_QUALITY](../D_QUALITY_20261214/AI_RESEARCH_REVIEW.md) 提交 `85e28196439a33cbb30431511b8b9e61e15ce551` 建立 `research/d-output-20261214`。仅做离线研究。物理推进 0 GS，训练 0 GS。冻结全部网络、环境、费用、调度和 T。

**研究问题**　固定当前 D 的整张评分表，如果消除按分数逐个争抢存储的次序影响，直接求同时满足全部约束的最高总分矩阵，上一轮关键阶段的算力缺口会不会消失？这个检验把“分数是否有用”和“能否忠实执行分数”分开。

### 动作定义

设 $k$ 为 28 个阶段之一，$j$ 为 32 个节点之一。$m_k,d_k$ 为阶段 RAM、SSD，$M_j,D_j$ 为节点容量。动作集合只含原有条件。

$$
\mathcal F=\{X\in\{0,1\}^{28\times32}\mid
\sum_j X_{kj}\ge1,\quad
\sum_k m_kX_{kj}\le M_j,\quad
\sum_k d_kX_{kj}\le D_j\}.
$$

一次网络前向输出整张实数表 $Z$。独立阈值化无法保证合法性。若一个阶段每个位置均独立且概率都小于 1，则该阶段无副本的概率为 $\prod_j(1-p_{kj})>0$。如果同一节点上一组可能同时出现的阶段会超容量，该非法组合也有正概率。退化为固定必选或禁选位置会缩小给定状态下的支持集。

考察联合二值输出 $X^*(Z)\in\arg\max_{X\in\mathcal F}\langle Z,X\rangle$。这是检验评分的离线数学参照。它只接收评分和原始存储条件，求解器内部可能迭代，不能称作纯神经网络一步二值输出。没有先生成一张部署再交给它修改，也不在多个候选之间做物理选优。任一合法矩阵 $Y$ 均可由 $Z=2Y-1$ 唯一选中，因为其相对其他矩阵的分差恰为不同位数。原覆盖优先生成对这张正负分表也能返回 $Y$。因此两者在评分可自由选择时都能表达任意合法矩阵，这不保证给定网络能学到相应评分。

### 检验与判据

使用 7401、7402、7403 × 初始化 13、14 × 均值、首次采样共 12 张归档评分。逐位核对原输出。独立正分阈值仅计非法情况。用相同评分单独求联合输出，限每张 8 秒，目标相对间隙 0，只接纳求解器成功且独立验过整数性、约束和目标的解，失败显式记录、不回退。先接收输出，再用上期及本期到达检查 CPU 必要条件。两组分开报告。用小问题穷举、已知合法矩阵和重复运行检验。

主判据为 6 个均值案例的算力缺口。令 $\rho=\max_{K\ne\varnothing}\sum_{k\in K}\lambda_{s(k)}w_k/\sum_{j\in N_X(K)}c_j$，其中 $N_X(K)$ 是承载集合内任一阶段的节点并集。若仍存在 $\rho>1$ 的案例，则仅用全局最高分生成不能解决承载问题。通过此必要条件也不等于通过时延验证。

另将原输出与同批已测的上期规划比较总分。将分差分解到初始化格间偏置、其余网络项和探索噪声，求使规划矩阵追平原输出所需的最小评分改变量。上期规划用于检验评分与已测表现的关系，不作训练标签。没有新的 E2E、Reward 或收敛结论。

## 结论

**同样的分数，即使在全网范围内精确求最高分，也无法解决当前 D 的承载缺口。** 应把下一项单变量研究放在评分如何表达跨阶段资源竞争，保留原动作生成器作为对照。没有依据把本轮整数求解器接入正式策略。此结论限于两组初始化的首次提案，不外推到训练后的策略。

## 1　动作与承载结果

12 张评分逐位重建了原矩阵。直接取正分时 0/12 合法，每张的 32 个节点都超出 RAM。联合求解 12/12 返回合法解，证书相对间隙均为 0。第二次有效运行的矩阵及除耗时外的记录完全一致。一次求解用时中位数约 110 ms，首轮范围 95–146 ms，不含神经网络前向。该求解器仅用于分析分数，不符合只靠神经网络完成一次二值输出的要求。

表中为本期实际到达计算的 $\rho$。大于 1 表示即使把瓶颈阶段可达的所有算力都给它们，仍处理不完这一期的新增工作量。小于 1 不能保证队列、链路或完成时延合格。

|需求 / 初始化|均值原生成|均值联合最高分|原副本→联合副本|联合瓶颈阶段|采样原生成|采样联合最高分|
|---|---:|---:|---:|---:|---:|---:|
|7401 / 13|0.739|1.023|116→129|23|0.374|0.677|
|7401 / 14|1.287|0.943|114→122|18|0.615|1.287|
|7402 / 13|2.128|3.723|117→129|15|2.128|3.723|
|7402 / 14|4.965|2.291|114→121|15|1.295|2.979|
|7403 / 13|1.095|2.519|117→128|20|1.424|2.519|
|7403 / 14|1.326|1.326|114→122|20|1.938|1.938|

- 均值评分下平均副本 115.33→125.17，平均改变 38.17 位，六组总分均提高，算力超限仍为 5/6。7401 的两组互换了是否超限。采样超限由 4/6 变为 5/6。改用上期已知请求率，四个超限计数相同。
- 7402、初始化 13 的阶段 15 实际需求 29.79 CU/s。全网副本数净增 12 个，阶段 15 可达 CPU 却从 14 降到 8 CU/s。全局最高分目标本身允许这一结果。
- 在同初始化内对三组历史两两比较，联合均值矩阵平均仅差 3 位，而同状态均值与首次采样平均差 85.33 位。最大化评分之和仍然保留了明显的采样与均值差异。仅有两份独立探索向量。

## 2　原评分如何看待已实测的部署

对固定的一对矩阵，令 $B=X_{原}-X_{上期规划}$，分差 $m=\langle Z,B\rangle$。六组均值分差均偏向原 D，范围 119.55–131.91。由原评分的加法结构分解，平均分差 125.31 中格间初始化偏置贡献 125.43，其余网络项贡献 −0.13，独立四舍五入。这个比例是固定矩阵上的分数分解，不能当成物理收益的归因。原 D 的矩阵本就由这张评分表选出，比较存在选择效应。

若要让同一规划矩阵的总分至少追平原矩阵，柯西不等式给出最小评分改变量
$$
\min_{\langle Z+\delta,B\rangle\le0}\|\delta\|_F
=\frac{\max(m,0)}{\|B\|_F}.
$$
当 $m>0$ 沿 $-B$ 方向达到。六组需要 8.77–9.52，而实际同一初始化交换历史后的最大变化仅 1.11。此界只涉及这两个固定方案的总分排序，不是让原生成器翻转一个动作位的门槛，也不表示只有复制规划结果才能获得好部署。

**事后交叉核验**　选两张都由外部规划产生的矩阵，排除原 D 自选矩阵的影响。以“上期规划减跨日静态”为差，正值支持上期规划。最后一列是相同在途感知调度下上轮实测的独立单期价值差，含持有费。跨日静态使用后见信息。

|需求|初始化 13 的总分差|初始化 14 的总分差|实测价值差|
|---|---:|---:|---:|
|7401|−15.653|−6.762|+0.2709|
|7402|+5.843|−4.364|−0.6851|
|7403|+2.839|−6.454|+0.0997|

仅 2/6 个符号相同，其中独立需求只有三个。原网络也没有被训练为矩阵价值估计器。这个检查只说明无法将初始逐格评分之和直接解释为物理收益。没有新的仿真、模型学习或泛化证据。

## 3　下一步网络输出的设计边界

先分清数量和位置。对评分表按行分解 $Z_{kj}=b_k+v_{kj}-\bar v_k$，其中 $\bar v_k$ 是该阶段跨节点均值。在每个阶段副本数相同的两张矩阵之间，所有 $b_k$ 项都抵消，单独提高阶段分数无法学习这种位置差异。六组原矩阵与上期规划的分差中，行内相对位置项占 94.45%–98.36%，这个代数分量不等同于位置产生的物理时延份额。简单地重写已有分数不会改变动作。

**建议先只改变评分网络的信息交互。** 由原 39 维观测生成阶段与节点的配对表示 $e_{kj}$。同一节点上的各阶段通过共享注意力汇总竞争信息，另在同一阶段跨节点汇总替代资源。所有位置并行计算。
$$
a_{kj}=\mathrm{Attn}(e_{kj},\{e_{ij}:i\ne k\}),\qquad
u_{kj}=\mathrm{Attn}(e_{kj},\{e_{kn}:n\ne j\}).
$$
由 $[e_{kj},a_{kj},u_{kj}]$ 产生位置分量，沿节点维汇总后产生阶段分量。两个分量都从状态学习。总分仍是单张 28×32 表，阶段副本数由最终合法动作行和决定。对照应保留原格间偏置初值、探索随机键、动作生成、训练预算、S 和外生请求。对照组也采用相同参数预算，以逐格共享层替代交互层。暂不同时引入 GNN、换生成器或调整奖励。

这是一项尚未实施的网络假设。没有证明普通前馈网络能仅靠逐位阈值满足联立约束，也没有将离线求解器包装成网络。一次前向产生全部评分与一次前向直接产生合法二值动作仍须区分。下一阶段先在保留原生成方式的诊断对照中检验评分，正式替换仍须单独满足首次合法生成、无后处理和可审计的动作概率。采样时高斯密度属于连续潜变量，同一二值动作对应的概率要对其全部原像积分。

## 4　证据与复现

执行提交 `ef7c7fa7c708b77859379566e88e45052c2b3b40`。只改 [comparison 的离线检验](../../comparison/physical.py#L2235-L2341)、入口参数和测试。仿真代码、配置、训练、智能体实现和历史数据保持原样。实测环境 NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.11.0+cpu，与 requirements 固定版本有差异，未调整本机安装。

[12 项记录与输入哈希](../../runs/results/D_OUTPUT_20261214/run01/audit.json) · [二值矩阵](../../runs/results/D_OUTPUT_20261214/run01/joint.npz) · [独立重复](../../runs/results/D_OUTPUT_20261214/run03/audit.json) · [79 项专项测试](../../runs/results/D_OUTPUT_20261214/test02-report.xml)

首次测试因输出父目录尚未建立，14 项在准备时退出，64 项通过。保留[首轮记录](../../runs/results/D_OUTPUT_20261214/test01-report.xml)。创建目录并增加入口预览测试后 79 项通过。重复运行首次误将输入目录也改为不存在的 D_QUALITY/run02，在读取清单时退出，[错误日志](../../runs/results/D_OUTPUT_20261214/run02/console.txt)保留。改回原输入后 run03 成功。

```powershell
$r='runs/results/D_OUTPUT_20261214'
$base='runs/results/D_QUALITY_20261214/run01'
$env:PYTHONDONTWRITEBYTECODE='1'
New-Item -ItemType Directory -Force -Path $r | Out-Null
python -B main.py physical --d-output "$base" --output "$r/replay01"
python -B main.py physical --d-output "$base" --output "$r/replay02"
python -B -m pytest -q -p no:cacheprovider tests/test_comparison.py tests/test_native_entry.py --basetemp "$r/pytest-rerun" --junitxml="$r/retest.xml"
```

<details>
<summary>核对归档运行的矩阵、算力与事后分差</summary>

在项目根目录运行以下 Python。复跑时把 run01、run03 对应换成 replay01、replay02。

```python
from pathlib import Path
from hashlib import sha256
import json, numpy as np
from comparison.physical import validate, _supply
root = Path('runs/results/D_OUTPUT_20261214')
base = Path('runs/results/D_QUALITY_20261214/run01')
def load(run):
    doc = json.loads((root/run/'audit.json').read_text())
    for r in doc['rows']:
        r['solver'].pop('seconds')
    return doc, np.load(root/run/'joint.npz',allow_pickle=False)
doc, matrices = load('run01')
again, repeat = load('run03')
assert doc==again and len(doc['rows'])==12
for name,h in doc['inputs'].items():
    assert sha256((base/name).read_bytes()).hexdigest()==h
for r in doc['rows']:
    s,i,mode = r['seed'],r['init'],r['mode']
    old = np.load(base/f'actions-{s}.npz',allow_pickle=False)
    case = json.loads((base/f'quality-{s}.json').read_text())
    key = f's{s}_i{i}_{mode}'
    x = matrices[key]
    validate(x,False)
    assert np.array_equal(x,repeat[key])
    assert sha256(x.tobytes()).hexdigest()==r['joint']['matrix']
    assert r['solver']['gap']==0 and r['solver']['status']==0
    for label in ['prior','observed']:
        assert _supply(x,case['history'][label+'_rps'])==r['joint'][label]
    if mode!='mean':
        continue
    z = old[f'i{i}_scores'].astype(float)
    gap = (old[f'i{i}_mean'].astype(float)-old['planned']).ravel()
    distance = max(0.,z@gap)/np.linalg.norm(gap)
    moves = [np.linalg.norm(z-np.load(base/f'actions-{t}.npz')[f'i{i}_scores'])
             for t in (7401,7402,7403) if t!=s]
    np.testing.assert_allclose(distance,r['margin']['min_l2_for_reference'])
    delta = old['planned'].astype(float)-old['fixed']
    for arm in ('planned','fixed'):
        assert sha256(old[arm].tobytes()).hexdigest()==case['arms'][arm]['matrix']
        assert case['arms'][arm]['physical']['complete'] and case['arms'][arm]['aware']
    value = case['arms']['planned']['value']-case['arms']['fixed']['value']
    print(s,i,round(distance,3),round(max(moves),3),round(z@delta.ravel(),3),round(value,4))
```

</details>
