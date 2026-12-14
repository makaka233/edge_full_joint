# ENV_REVIEW_20261214　环境审查口径与复核

2026-12-14 · [单文件交接](AI_RESEARCH_REVIEW.md) · [基准源码 18986f19408dc7d5a108d467b51f2e0552be4a5a](https://github.com/makaka233/edge_full_joint/tree/18986f19408dc7d5a108d467b51f2e0552be4a5a) · [清单及依赖版本](../../runs/results/ENV_REVIEW_20261214/run01/manifest.json)

这是对已公开数据的事后审查。没有新仿真、部署搜索、训练、调参或独立验收。沿用原工程及单一检出。以下所有路径相对于项目根目录，审查结果在 `runs/results/ENV_REVIEW_20261214/run01/`。核对原版源码和输入哈希，排除工作区中已暂停、未提交的 D05 改动。没有使用 D05 提案、构建或指标。

## 一　输入与记录

- `capacity.json` 列出 11 个已核对的配置及源码 SHA256，含需求、物理、奖励、训练时钟与 D03 原入口。源文件对基准提交没有差异。[D04 计数](../../runs/results/D04/run01/closed_counts.npz)的每个键是需求种子，形状为 168 × 32 × 10，依次为两小时到达期、接入点、服务。7401、8402、93151、93152 为 D03 已知需求，四条各 14 天。还核对了 [D04 清单](../../runs/results/D04/run01/manifest.json)及 [D03 清单](../../runs/results/D03/run01/manifest.json)内本轮所用文件的哈希。
- [D03 矩阵](../../runs/results/D03/run01/evaluation.npz)中 `static-94151-0` 与其余三条验证流的固定首装相同。PF_VALUE 的三个原矩阵来自本地 `runs/results/PF_VALUE_20261214/value/layouts-{7401,7402,7403}.npz` 的 `fixed` 字段。原文件指纹放在 `controls.json`，复核用的四张矩阵已随 `controls.npz` 一起保存，无需重跑规划。逐张检查二值形状、阶段覆盖、每节点 RAM 和 SSD。
- 按默认 `EvolvingDemand(seed)` 对 94151–94154 依次 `read(0,7200)`、`advance()`、`read(7200,14400)`。每期按 C 对齐布局 `t:f8, id:i4, user:i8, src:i4, svc:i4` 建立零初始化 32 字节记录，id 从[原始偏移](../../runs/results/D03/run01/validation_tapes.json)顺序递增，8 个到达数组 SHA256 逐项一致。每 30 秒按服务计数，保存为 `validation_bins.npz`，键为 `种子-期号`，期号 0、1，每个矩阵 240 × 10。没有物理推进，未用第三期尾流作计分期。
- `validation_cuts.json` 的 `stops` 含 144 条已执行前缀及第二期各臂记录，含通过者。矩阵字节摘要匹配、截至原检查时刻准入数匹配。`stopped` 对应目标期 `passed < 240`，仅指期内检查。`unavoidable` 只检查已走到的前缀、使用粗下界。`cut_witnesses.json` 另对 88 条停算记录计算下述更紧下界。`summary.json` 的分组排除第二期 `hold`，不重复计算共同前缀。44 个切换费用来自 10 个均值、10 个采样、24 个固定前缀后的替换分支。重复使用四条源流。

## 二　负荷、历史与成本的度量

记 $H=7200$，$A_{tjs}$ 为到达数，$n_{ts}=\sum_j A_{tjs}$，$W_s=\sum_{i\in s}w_i$，$u_s$ 为首段上行数据量，$c_j$ 是 CPU 容量。`periods.json` 中 `rps`、`cpu` 和 `ap` 分别按以下三项计算。

$$
\frac{\sum_s n_{ts}}H,\qquad
\frac{\sum_s n_{ts}W_s}{H\sum_j c_j},\qquad
\max_j\frac{\sum_s A_{tjs}u_s}{300H}.
$$

这些是输入侧需求，不是忙碌时间。`capacity.json` 另给出乐观完成时间下界，按请求量加权计算独享无线所需时间与各阶段独享最快可放主机的计算时间之和，忽略有线、等待和共同存储限制。

`temporal.json` 的每个目标用各轨迹第 85–168 期。只从 $t$ 之前连续 $L=1,3,12,84$ 期求均值预测 $t$，分别对全网 CPU 工作、10 服务、4 区域 × 10 服务、32 接入点 × 10 服务操作。每个区域的接入点编号为连续 8 个。WAPE 为所有轨迹、时期和分量绝对误差之和除以真实量之和。服务份额总变差按 $p_{ts}=n_{ts}/\sum_s n_{ts}$，对相隔 $l$ 期的所有有效对取 $\tfrac12\sum_s |p_{t+l,s}-p_{ts}|$ 的均值。336 个预测时点相互关联，不做独立同分布推断。

按 `simulation/reward.py`，费用 $C$ 折合的单期平均时延为 $1000C/10$ ms。初装期旧布局与生效布局相同。新旧布局的持有费差、一次切换费分别计算，不把费用换算量加到物理时延。以实际触发切换的两臂后续原始回报之差定义净收益。只在相同外生流、相同初态、完整结清和明确后续策略时做物理比较。本轮不生成新的净收益测量。

## 三　为什么容量界成立

本期内矩阵 $X$ 固定。只计本期到达的请求，忽略旧任务。对阶段集合 $K$，定义可达主机并集 $J_X(K)$ 与每类服务落到该集合的单请求工作 $b_s(K)$。到右端时，这些阶段至多处理 $H\sum_{j\in J_X(K)}c_j$。如果实际尚有 $m_s$ 个本期服务 $s$ 请求未完成，全部已完成请求必然都做完了这些阶段。因此

$$
\sum_s m_s b_s(K)\ \ge\ \underbrace{\sum_s n_s b_s(K)-H\sum_{j\in J_X(K)}c_j}_{D(K)},\qquad
b_s(K)=\sum_{i\in K\cap s} w_i.
$$

这个必要条件允许不现实的最有利调度。已完成服务的工作不能挪到期初以前，旧任务或通信也不能提升处理上限。它不假设一个阶段独享整台主机之外还有额外算力。期末未完成不等于长期不稳定或永久丢失。

1. **单份。** 每阶段只有一份时，主机最多 13 CU/s。对每个阶段使用 $\max(0,n_s-\lfloor(13H+10^{-5})/w_i\rfloor)$。主报告取最大值。另按同一服务取最大后跨服务求和，避免把单请求重复计数。两种口径超过 2,500 的周期数恰好相等。`single_copy.json` 中 `different_bottlenecks` 统计相邻期超界阶段集合变化次数。
2. **共享主机。** 构造源到阶段 $i$ 的容量 $n_{s(i)}w_i$，阶段到可用主机连无限容量边，主机到汇容量 $Hc_j$。任一有限割把源侧阶段 $K$ 的所有邻接主机置于源侧，选择恰好这些主机时割容量为总需求减 $D(K)$。总需求减最大流即 $\max_K D(K)$，至少为 0。允许每阶段单独可放的全体主机得到 `stage_relaxed`，要求整条链单独可放得到 `whole_relaxed`，均未强加共同存储约束。四张实际矩阵直接使用各自的 $X$。
3. **数字精度。** 本配置 $75w_i$ 与整数误差低于 $10^{-9}$。用每 CU 75 个整数单位的容量运行 SciPy 最大流。缺口还原 CU 后扣除 $10^{-5}$ 的容差。全期粗界取 $\max(0,\lfloor(D-10^{-5})/1.2\rfloor)$，1.2 为最大单请求总工作量。向下取整保守。粗界为零不保证可完成。没有把最小割直接当作平均时延。
4. **逐例证明。** 对 D03 的实际停算，从残余图取源可达阶段，按原始小数工作量复算 $D(K)$。将 $b_s(K)$ 从大到小排序，每个服务最多使用 $n_s$ 次。取累计工作首次达到 $D(K)-10^{-5}$ 所需的最少请求数，缺口非正取零。任何更少的未完成请求即使全来自最大工作服务也不够。`stop_bound` 对所有以停算时点结尾、30 秒对齐的非空后缀各求一次再取最大，均未超过实际在途。`same_layout_full_gs` 用原矩阵和预先确定的完整当期外生请求。这个事后反事实只给下界，未实际跑到期末。

## 四　独立核对核心结论

在同一项目根目录用 Python 3.11、NumPy 和 NetworkX 执行下面的只读片段。它不导入策略或启动主程序。通过独立实现复算 4,032 个全期最大流结果、单份界和 88 份整期证明，末行应为 `38 35`。本轮实际执行通过，版本见清单。

```python
from pathlib import Path
import hashlib, json, math
import numpy as np
import networkx as nx
r = Path('runs/results')
p = r / 'ENV_REVIEW_20261214/run01'
read = lambda f: json.loads(Path(f).read_bytes())
hash_file = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
c = read(p/'capacity.json')
for path, sha in c['source'].items():
    assert hash_file(path) == sha
for filename, sha in [('D04/run01/closed_counts.npz', c['d04_counts']),
                      ('D03/run01/evaluation.npz', c['d03_actions'])]:
    assert hash_file(r/filename) == sha
E, S = map(read, ['configs/environment.yaml','configs/services.yaml'])
cpu = np.array(E['cpu'])
H = 7200
nodes = np.c_[E['ram_node'], E['ssd_node']]
stages = np.c_[S['ram_stage'], S['ssd_stage']]
work = np.array(S['work'])
chains = S['services']
service = np.repeat(np.arange(10), list(map(len, chains)))
fits = lambda req: (req[:,None,:] <= nodes).all(2)
layouts = dict(np.load(p/'controls.npz'))
for m in layouts.values():
    assert m.any(axis=1).all() and (m.T @ stages <= nodes + 1.e-6).all()
layouts['stage_relaxed'] = fits(stages)
layouts['whole_relaxed'] = fits(np.array([stages[z].sum(0) for z in chains]))[service]
fast = (layouts['stage_relaxed'] * cpu).max(1)
assert np.all(fast == 13)
def deficits(m):
    g = nx.DiGraph()
    g.add_edges_from((int(i), 28+int(j)) for i,j in zip(*m.nonzero()))
    for j in range(32):
        g.add_edge(28+j, 61, capacity=round(cpu[j]*H*75))
    for counts in q:
        a = counts[service]*np.rint(75*work).astype(int)
        for i,x in enumerate(a):
            g.add_edge(60, i, capacity=int(x))
        gap = int(a.sum()) - nx.maximum_flow_value(g, 60, 61)
        yield max(0, math.floor((gap/75-1.e-5)/1.2))
series = read(p/'periods.json')
panels = read(p/'controls.json')['static_panels']
one = read(p/'single_copy.json')['periods']
for seed,x in dict(np.load(r/'D04/run01/closed_counts.npz')).items():
    q = x.sum(1)
    b = np.maximum(0, q[:,service] - np.floor((fast*H+1.e-5)/work))
    assert np.array_equal(one[seed]['max_stage_bound'], b.max(1))
    print(seed, '28', int((b.max(1)>2500).sum()))
    for key,m in layouts.items():
        v = list(deficits(m))
        target = panels[seed]['limits'][key] if key in panels[seed]['limits'] else series[seed][key]
        assert v == target
        print(key, sum(y>2500 for y in v))
    assert panels[seed]['limits']['d03'] == series[seed]['fixed']
failed = read(p/'cut_witnesses.json')['failed']
mat = dict(np.load(r/'D03/run01/evaluation.npz'))
bins = dict(np.load(p/'validation_bins.npz'))
for row in failed:
    k, label = row['period'], row['label']
    key = label + ('-0' if k == 0 else '-'+row['arm']+'-1')
    proof = row['same_layout_full_gs']
    K = proof['stages']
    J = np.flatnonzero(mat[key][K].any(0))
    assert J.tolist() == proof['hosts']
    arrivals = bins[label.split('-')[-1]+'-'+str(k)].sum(0)
    wt = np.zeros(10)
    for i in K:
        wt[service[i]] += work[i]
    d = arrivals @ wt - H*cpu[J].sum()
    assert abs(d - proof['cpu_gap']) < 1.e-5
    def upper(n):
        z = 0.
        for s in np.argsort(-wt):
            take = min(n, int(arrivals[s]))
            z += take*wt[s]
            n -= take
        return z
    n = proof['minimum']
    assert upper(n) >= d-1.e-5 and (n == 0 or upper(n-1) < d-1.e-5)
first = [e for e in failed if e['label'].startswith('mean-') and e['period']==0]
print(len(first), sum(e['same_layout_full_gs']['minimum'] > 2500 for e in first))
```
