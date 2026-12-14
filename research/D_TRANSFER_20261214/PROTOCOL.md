# D_TRANSFER_20261214　重构前的部署学习有哪些可迁移部分

在 `research/d-transfer-20261214` 上从 `f6cfdbebde684db4852b23bffaf6fa0a739760a0` 开始。预先限定为历史记录复算和当前首次提案的离线诊断。已读旧报告和部分账本示例，六条现有需求的失败情况也已公开。全程不更新策略、不启动物理引擎。任何结果均不作独立验收。

## 历史记录

从同一检出用 Git 读取 [46676aa1 的五种子账本](https://github.com/makaka233/edge_full_joint/tree/46676aa13c1702d09ba8d23ab5a6f89f88ebd87c/runs/results/DST_cold_v2_4400/training/workers/paired)。源算法见 [2d86f127 的 credit.py](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/D_LEARNED/credit.py)。取与直接矩阵版 176 窗报告对应的前四次辅助更新（32、64、112、144），不按表现挑时点。两次实验的 S 版本有差异，不能将五种子记录视为该报告两种子的原始重复。

逐项核对两个起点各七个方向的成对轨迹、前缀、请求数、两窗费用、原始回报与更新输入。记录正方向相对负方向的实测差、改动位数与副本数差，按方向报告中位数和正负数。相同需求跨初始化复用，列出唯一请求指纹数。不读取旧模型，不复原旧物理执行。缺记录、配对错位或回报不一致则失败。

## 当前动作

通过 `main.py physical --d-transfer` 读取 D_DECISION 的六份评价记录。重建 7401–7403 和 8401–8403 的首个 7,200 秒外生到达历史，不生成下一期流量。分别用 13 和 14 的 StrictP8 从空历史启动，核对历史摘要、抽样指纹和第二期均值矩阵 SHA256。只让原有解码器生成一张合法二值矩阵，全部干预只作用于连续分数。每个起点记录以下固定对照。

1. 原 D、统一加减 0.60、保持排序且全部为正分的极限。若极限矩阵仍有算力缺口，任何保持原排序的全局阈值变化都无法消除该缺口。核对包含关系。
2. 将各旧种子前四次已记录的共享线性权重增量和停止阈值增量求和，作用在当前 39 维输入，其他参数不动。分成原增量、只保留各阶段行均值、只保留行内残差三个版本。全部五种子逐一报告，不加载训练结果当作新模型。两个分量可能经容量约束交互，不能将输出变化当作可加收益。
3. 固定初始化与空历史启动矩阵，将每条需求的提案与另外五条需求历史产生的提案逐一交叉。比较相同目标负载下匹配历史与错配历史的差异。交叉只使用既有提案，不选最优。

以 [D_DECISION](../D_DECISION_20261214/AI_RESEARCH_REVIEW.md) 的共享 CPU 必要条件度量。对每个非空阶段集合，分子为该组工作量，分母为部署这些阶段的主机并集算力，取最大比值 ρ。报告 ρ 大于 1 + 10⁻⁸ 的次数、超额 max(ρ−1,0)、矩阵差异、持有费。在全部提案固定后才关联已存下一期实际工作量。历史与实际分别汇总，保留每个反例。错配比较按每个目标对五种错配取平均超额。比值只做诊断，不能证明真实排队、时延或回报改善。五份旧更新共享当前 12 个起点，不能作为 60 个独立样本。

## 输出

首轮结果写入 `runs/results/D_TRANSFER_20261214/run01/`，记录执行提交、输入版本、逐对账本、矩阵、诊断值和汇总。重复运行须换目录。最终研究交接另给 D 的设计、动作与反馈对应关系、配对物理验证的预算及停止条件。新训练及物理实验不在本轮范围内。

## 复现说明（运行后补充）

预登记版与执行源码为 [40c52e09d548351d13c241064653bccd07ed486d](https://github.com/makaka233/edge_full_joint/commit/40c52e09d548351d13c241064653bccd07ed486d)。用同一检出，须有上述历史提交对象，浅克隆缺对象时不能仅凭工作区的交接文件复算。执行机为 Windows、Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6、SciPy 1.17.1。本轮首试 `run01` 没有指定构建，导入拓扑时旧默认构建的 `native_exact.cpp` 身份不符，停止在首条历史读取之后，未产生部署结果。保留空目录。复用交接中已验证的 `FINISH_PF_20261214/build02` 后以相同源码在 `run02` 完成。`placement_features` 的模块导入会校验动态库并读取静态路由表，不构造仿真队列或推进物理时间。若没有匹配构建，按项目 README 在新目录准备构建。

以下命令均从项目根目录执行。本次使用 `run02`、`test01`、`tests.xml`，示例使用新的编号。正式研究入口仍是 `main.py`。原始测试临时文件仅保留在本机，汇总见 [verification.json](../../runs/results/D_TRANSFER_20261214/run02/verification.json)。

```powershell
$r = 'runs/results/D_TRANSFER_20261214'
$build = 'runs/results/FINISH_PF_20261214/build02'
$env:FAST_NATIVE_BUILD_DIR = (Resolve-Path $build).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B -m pytest -q -p no:cacheprovider tests/test_comparison.py tests/test_native_entry.py tests/native7200/test_formal_training_semantics.py --basetemp "$r/test03" --junitxml="$r/tests03.xml"
python -B main.py --build-dir $build physical --d-transfer runs/results/D_DECISION_20261214/run01 --output "$r/run03"
```

### 独立复算

以下代码只读结果与配置。在每条允许的阶段至主机边分配非负连续工作量。要求按阶段恰好分完全部工作，各节点分到的总工作不超过 CPU 乘同一个变量，最小化该变量。这个线性规划独立核对主程序的最大共享算力比，不用于生成部署。重复矩阵只按目标需求、期间和矩阵字节去重。可直接核对归档的 `run02`，需将最后一行参数改为相应目录与本地测试报告。审计时勿用 Python 优化模式。

```powershell
@'
from pathlib import Path
from hashlib import sha256
import json, sys, xml.etree.ElementTree as ET
import numpy as np
import scipy
from scipy.optimize import linprog
from simulation.reward import legal, holding_cost
from simulation.native.inputs import ENVIRONMENT as env, SERVICES as svc
p = Path(sys.argv[1])
meta = json.loads((p/'manifest.json').read_bytes())
for name, digest in meta['files'].items():
    assert sha256((p/name).read_bytes()).hexdigest() == digest
tests = ET.parse(sys.argv[2]).find('testsuite').attrib
assert all(int(tests[k]) == 0 for k in ('errors','failures','skipped'))
actions = dict(np.load(p/'actions.npz', allow_pickle=False))
audit = json.loads((p/'audit.json').read_bytes())
details = audit['details']
rows = {(r['init'],r['seed'],r['arm']): r for r in details}
assert len(rows) == len(details) == len(actions) == 228
plans = {}
for name, digest in meta['inputs'].items():
    data = (Path('runs/results/D_DECISION_20261214/run01')/name).read_bytes()
    assert sha256(data).hexdigest() == digest
    case = json.loads(data)
    plans[case['seed']] = case['plan']
owner = np.empty(28, int)
for service, stages in enumerate(svc['services']):
    owner[stages] = service
cpu = np.array(env['cpu'])
def lp(x, rates):
    demand = np.array(rates)[owner] * svc['work']
    k, j = np.nonzero(x)
    A = np.column_stack((np.eye(32)[j].T, -cpu))
    B = np.column_stack((np.eye(28)[k].T, np.zeros(28)))
    fit = linprog(np.r_[np.zeros(len(k)), 1.], A, np.zeros(32), B, demand, method='highs')
    assert fit.success
    return fit.fun
cache, errors = {}, []
for (i,s,a), r in rows.items():
    x = actions[f'{i}-{s}-{a}']
    assert sha256(x.tobytes()).hexdigest() == r['matrix'] and legal(x)
    assert x.sum() == r['copies'] and abs(holding_cost(x)-r['holding']) < 1e-10
    assert np.count_nonzero(x != actions[f'{i}-{s}-base']) == r['bits']
    for field in ('prior','observed'):
        for other in plans:
            y = actions[f'{i}-{other}-{a}']
            key = (s, field, y.tobytes())
            if key not in cache:
                cache[key] = lp(y, plans[s][field+'_rps'])
            reported = r[field]['ratio'] if s == other else r[field]['wrong'][str(other)]
            errors.append(abs(cache[key]-reported))
assert max(errors) < 1e-7
info = dict(sha=meta['sha'], scipy=scipy.__version__, tested=int(tests['tests']),
            records=len(rows), comparisons=len(errors), LP_solves=len(cache),
            max_abs_error=max(errors), physical_seconds=0, groups={})
for group in ('base','minus','plus','ceiling','full','row','site'):
    g = [r for r in details if r['arm'].split('-')[0] == group]
    v = dict(n=len(g), **{k:float(np.mean([r[k] for r in g])) for k in ('holding','copies','bits')})
    for field in ('prior','observed'):
        before = np.array([rows[r['init'],r['seed'],'base'][field]['ratio'] for r in g])
        after = np.array([r[field]['ratio'] for r in g])
        wrong = np.array([list(r[field]['wrong'].values()) for r in g])
        b, c = before > 1+1e-8, after > 1+1e-8
        v[field] = dict(over=int(c.sum()), cleared=int((b & ~c).sum()), introduced=int((~b & c).sum()),
                        excess=np.maximum(after-1,0).mean(), wrong_excess=np.maximum(wrong-1,0).mean())
        if group == 'ceiling':
            np.testing.assert_array_equal(before, after)
    info['groups'][group] = v
print(json.dumps(info, indent=2, allow_nan=False))
'@ | python -B - "$r/run03" "$r/tests03.xml"
```

### 事后补查单个新增系数能否改变动作

此项在主表完成后提出，未包含在预登记中。用原 D 未变动时的同一份连续评分，对交接第 4.2 节的两个标准化方向分别加减 0.003 和 0.50。每个幅度都是对评分的离线干预，0.003 取自正式 Adam 学习率，0.50 取自正式探索标准差。未执行优化器，未用下一期实际需求评价，不从四个端点挑选部署。只比较端点，不能据此断言整个区间内的输出或全网更新结果。执行提交仍为 `40c52e09d548351d13c241064653bccd07ed486d`。该项再次生成六条相同的历史输入，未增加独立需求和物理仿真时间。下列复算输出对应 [sensitivity.json](../../runs/results/D_TRANSFER_20261214/run02/sensitivity.json)，运行时沿用上方构建目录设置。

```powershell
@'
from hashlib import sha256
from pathlib import Path
import json, sys
import numpy as np
from agents.timing.policy import StrictP8
from agents.deployment.policy import decode_scores_original as decode
from comparison.physical import _d_history, _d_first_mean, _supply
from simulation.topology import WORK, CPU, STAGE_SERVICE
p = Path(sys.argv[1])
meta = json.loads((p/'manifest.json').read_bytes())
mats = dict(np.load(p/'actions.npz', allow_pickle=False))
probes = []
for name, digest in meta['inputs'].items():
    data = (Path('runs/results/D_DECISION_20261214/run01')/name).read_bytes()
    assert sha256(data).hexdigest() == digest
    case = json.loads(data)
    seed, plan = case['seed'], case['plan']
    history = _d_history(seed, plan)
    rates = np.asarray(plan['prior_rps'])[STAGE_SERVICE]
    for i in (13,14):
        boot, f, z, base = _d_first_mean(StrictP8(i), seed, history)
        np.testing.assert_array_equal(base, mats[f'{i}-{seed}-base'])
        load = np.log1p(rates*WORK/(boot@CPU))
        for arm, raw in [('A',rates),('B',load)]:
            direction = (raw-raw.mean())/raw.std() if raw.std() else np.zeros(28)
            for b in (-.003,.003,-.50,.50):
                x = decode(z.reshape(28,32)+b*direction[:,None])
                probes.append(dict(seed=seed, init=i, arm=arm, b=b,
                                   bits=int(np.count_nonzero(base!=x)),
                                   stage12=np.flatnonzero(x[12]).tolist(),
                                   prior=_supply(x, plan['prior_rps'])['ratio'],
                                   matrix=sha256(x.tobytes()).hexdigest()))
print(json.dumps(dict(sha=meta['sha'], posthoc=True, physical_seconds=0,
                      updates=0, records=probes),indent=2,allow_nan=False))
'@ | python -B - "$r/run03"
```
