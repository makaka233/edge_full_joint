# ENV_MATH01　事后数学复核

这里记录主计算完成后追加的推导和核对。基准、主计算、输入和数值容差见[协议](PROTOCOL.md)。本页只使用原始存档和随本轮提交的 `run01`，没有补采轨迹，也没有运行环境。采用原主计算的源码提交 `12ced28f88f2523d3add00448650fe6a6b3bd690`。下方片段的本次输出在 [proof01](../../runs/results/ENV_MATH01/proof01) 和 [bounds01](../../runs/results/ENV_MATH01/bounds01)，运行时分两次执行。复现时在项目根目录的 Python 中执行，默认另写两个新目录。工作树提交号、求解器的等价最优解可能不同。可以直接用 `verify` 检查存档的每一行，不依赖求解器是否返回同一顺序的主机。

- 第一部分对 44 次实际替换寻找同时满足存储和阶段覆盖的一条路径。先测试要求所有新旧代表同时存在的限制，有 3 例未得到证书。探索过几种次序后，按阶段编号降序逐个交接可统一给出证书。这个选择是事后的存在性论证，不给线上系统指定替换顺序。每行依次为阶段、旧主机、新主机，编号从 0 开始。每次增加、撤下都用项目的 `legal` 复核。
- 第二部分只对两例 CPU 通过且联合不通过的记录，单独去掉 CPU 和无线约束重算有线负荷，并从原联合解取价格。随后用反向递推独立重算所有可选路径的最低加权工作量。资源编号 0 至 31 为 CPU，32 至 135 为有线，136 至 167 为上行。周期从 1 开始。另算旧首装有线单项和全样本工作量。
- 第三部分用同一批到达的两组互斥阶段证明任意固定部署的下界，并用指数协方差的积分核对历史均值的记忆。组是看到数据后选出的，所用六个严格不等式可直接逐一检查。结论只针对这些需求与硬件。

```python
"""Post-hoc storage certificates for the same 44 observed changes. No policy inference."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from comparison.environment_math import STAGE, NODE, RESULTS, legal

def cases():
    ref = RESULTS/'ENV_REVIEW_20261214/run01'
    actions = dict(np.load(RESULTS/'D03/run01/evaluation.npz'))
    for r in json.loads((ref/'validation_cuts.json').read_bytes())['switches']:
        name = r['label']
        key = name+'-'+r['arm']+'-1'
        yield key, actions[name+'-0'], actions[key]

def certify(a,b):
    kept = a & b
    order = np.flatnonzero(~kept.any(1))[::-1]
    groups = [(k, np.flatnonzero(v[k])) for k in order for v in (a,b)]
    cols = [(i,k,j) for i,(k,hosts) in enumerate(groups) for j in hosts]
    h, n = len(groups), len(cols)
    M = np.zeros((h+64*len(order),n))
    for col,(i,k,j) in enumerate(cols):
        M[i,col] = 1
        for t in range(len(order)):
            if (i%2 == 0 and i//2 >= t) or (i%2 == 1 and i//2 <= t):
                r = h + 64*t + 2*j
                M[r:r+2,col] = STAGE[k]/NODE[j]
    lo = np.r_[np.ones(h),np.zeros(64*len(order))]
    hi = np.r_[np.ones(h),np.tile((1-kept.T@STAGE/NODE).clip(min=0).ravel(),len(order))]
    sol = milp(np.zeros(n), integrality=np.ones(n), bounds=Bounds(0,1),
               constraints=LinearConstraint(M,lo,hi))
    if not sol.success:
        raise ArithmeticError(sol.message)
    pairs = np.full(h,-1,dtype=int)
    for f,(i,_,j) in zip(sol.x,cols):
        if f>.5:
            assert pairs[i]==-1
            pairs[i]=j
    assert (pairs>=0).all()
    return np.column_stack((order,pairs.reshape(-1,2))).tolist()

def verify(a,b,rows):
    kept = a & b
    assert sorted(k for k,_,_ in rows) == np.flatnonzero(~kept.any(1)).tolist()
    middle = kept.copy()
    for k,u,v in rows:
        assert a[k,u] and b[k,v]
        middle[k,u] = True
    assert legal(a) and legal(middle) and np.all(middle <= a)
    for k,u,v in rows:
        middle[k,v] = True
        assert legal(middle)
        middle[k,u] = False
        assert legal(middle)
    assert np.all(middle <= b) and legal(b)

from comparison.environment_math import (Envelope, H, EPS, tables, solve, digest, save, CPU, WORK,
                                         UP, FULL, OWNER, SIZE, CHAINS)
import subprocess

def only_wired(x, rates, t):
    model = Envelope(x,t)
    rhs = np.zeros(model.eq.shape[0])
    rhs[:320] = rates.ravel()
    return solve(model.cost,model.peak[32:136],np.zeros(104),model.beq,rhs)[0]


def cut(x, rates, t):
    from scipy.optimize import linprog
    from comparison.environment_math import E
    model = Envelope(x,t)
    rhs = np.zeros(model.eq.shape[0])
    rhs[:320] = rates.ravel()
    p = linprog(model.cost, A_ub=model.peak, b_ub=np.zeros(168),
                A_eq=model.beq, b_eq=rhs, method='highs')
    assert p.success
    weights = np.maximum(-p.ineqlin.marginals,0.)
    weights /= weights.sum()
    wire = np.zeros((32,32))
    for u,v in np.ndindex(32,32):
        wire[u,v] = sum(weights[32+e]/t['BANDWIDTH'][e]
                        for e in t['ROUTE'][u][v][:t['ROUTE_L'][u][v]])
    bill = np.zeros_like(rates)
    for s,chain in enumerate(CHAINS):
        after = np.zeros(32)
        for k in reversed(chain):
            hosts = np.flatnonzero(x[k])
            own = after + WORK[k]*weights[:32]/CPU
            after = (own[hosts]+SIZE[k]*wire[:,hosts]).min(1)
        bill[:,s] = after + weights[136:]*UP[s]/E['ap_mbps']
    bound = (rates*bill).sum()
    assert abs(bound-p.fun)<EPS
    return dict(prices={int(j):float(v) for j,v in enumerate(weights) if v>0},
                price_lower=float(bound), max_bill=float(bill.max()),
                unfinished_at_least=int(np.ceil((bound-1-EPS)*H/bill.max())))

def supplement(run):
    meta = json.loads((run/'manifest.json').read_bytes())
    for name, sha in meta['outputs'].items():
        assert digest(run/name) == sha
    t = tables()
    av = np.load(RESULTS/'D04/run01/closed_counts.npz')
    mats = dict(np.load(RESULTS/'ENV_REVIEW_20261214/run01/controls.npz'))
    over = []
    allrows = []
    total = np.zeros(10)
    for seed in av.files:
        panel = json.loads((run/(seed+'.json')).read_bytes())
        total += av[seed].sum((0,1))
        for key, rows in panel.items():
            allrows.extend(rows)
            for p,r in enumerate(rows):
                if r['cpu'] <= 1+EPS and r['joint'] > 1+EPS:
                    rates = av[seed][p]/H
                    over.append(dict(key=key, seed=seed, period=p+1,
                                     witness=cut(mats[key],rates,t), wired_alone=only_wired(mats[key],rates,t), **r))
    cold = RESULTS/'LEGACY_DST01/run01'
    rates = np.load(cold/'arrivals-1.npy')
    counts = np.bincount(10*rates['src']+rates['svc'], minlength=320).reshape(32,10)
    x = np.load(cold/'proposal-1.npz')['layout']
    return dict(cold_wire_only=only_wired(x,counts/30,t), service_totals=total.tolist(),
                mean_rps=float(total.sum()/(672*H)),
                mean_cpu_load=float(total@FULL/(672*H*CPU.sum())),
                mean_radio_mbps=float(total@UP/(672*H)),
                raw_internal_mbps_before_routing=float(total@(np.bincount(OWNER,weights=SIZE)-UP)/(672*H)),
                tightened_by_wires=sum(r['joint']>max(r['cpu'],r['radio'])+EPS for r in allrows),
                failed_joint_only=over)

def record(out):
    run = out.parent/'run01'
    out.mkdir(exist_ok=False)
    proofs={}
    for name,a,b in cases():
        rows=certify(a,b)
        verify(a,b,rows)
        proofs[name]=rows
    save(out,'storage.json',proofs)
    save(out,'arithmetic.json',supplement(run))
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    save(out,'manifest.json',dict(sha=sha, main=digest(run/'manifest.json'),cases=len(proofs),
         steps=sum(map(len,proofs.values())), physical_seconds=0,
         outputs={p.name:digest(p) for p in sorted(out.glob('*.json'))}))

from comparison.environment_math import E, CPU, H, STAGE, OWNER, WORK, RESULTS, save, digest
import numpy as np
from itertools import combinations
import subprocess

def static_and_time(out):
    av = np.load(RESULTS/'D04/run01/closed_counts.npz')
    arr = np.concatenate([av[str(s)] for s in (7401,8402,93151,93152)])
    demand = (arr.sum(1)[:,OWNER]/H)*WORK
    peak = demand.max(0)
    top, next_top = np.unique(CPU)[-1:-3:-1]
    n = np.ceil(peak/top).astype(int)
    needed = np.maximum(0,np.ceil((peak-next_top*n)/(top-next_top))).astype(int)
    groups = [(1,3,22),(6,7,11)]
    assert set(groups[0]).isdisjoint(groups[1])
    proof = []
    for group in groups:
        assert needed[list(group)].sum() > (CPU == top).sum()
        for i,j in combinations(group,2):
            total = demand[:,i]+demand[:,j]
            idx = int(total.argmax())
            cap = (int(n[i]+n[j])-1)*top
            assert total[idx] > cap+1.e-7
            proof.append(dict(i=i,j=j,observed=float(total[idx]),shared_ceiling=float(cap),
                              seed=(7401,8402,93151,93152)[idx//168],period=idx%168+1))
    vals, counts = np.unique(np.ceil(demand/top).sum(1).astype(int),return_counts=True)
    static = dict(periodwise=dict(zip(vals.tolist(),counts.tolist())),
                  at_average=int(np.ceil(demand.mean(0)/top).sum()),peak=peak.tolist(),
                  single_stage=n.tolist(),mandatory_fast_at_min=needed.tolist(),groups=groups,
                  pairs=proof, lower=int(n.sum()+len(groups)), base_resources=(n@STAGE).tolist())
    params = E['evolving']
    names = ('regional','service','local')
    terms = [(sum(1/params[i+'_hours'] for i in a),
              np.prod([np.expm1(params[i+'_log_sd']**2) for i in a]))
             for l in (1,2,3) for a in combinations(names,l)]
    def var(w):
        return sum(2*v*(k*w+np.expm1(-k*w))/(k*w)**2 for k,v in terms)
    def phi(z):
        return -np.expm1(-z)/z
    h = H/3600
    memory = []
    for m in [1,3,12,84]:
        w = m*h
        cov = sum(v*phi(k*w)*phi(k*h) for k,v in terms)
        memory.append(dict(hours=w,variance=float(var(w)),covariance=float(cov),
                           correlation=float(cov/np.sqrt(var(w)*var(h))),
                           mse_as_next=float(var(h)+var(w)-2*cov)))
    out.mkdir(exist_ok=False)
    save(out,'bounds.json',dict(static=static, product_history=memory))
    save(out,'manifest.json',dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         main=digest(out.parent/'run01/manifest.json'), physical_seconds=0,
         outputs={'bounds.json':digest(out/'bounds.json')}))

record(RESULTS/'ENV_MATH01/proof-new')
static_and_time(RESULTS/'ENV_MATH01/bounds-new')
```
