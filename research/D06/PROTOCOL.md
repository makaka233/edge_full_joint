# D06　数学核验与后续实现口径

本轮只完成数学设计和离线核对。项目基线为 `a8845904aa4c2126cd695a537db1cc82d9b263e1`，使用该提交的资源表和 ENV_DEMAND01 公开记录。没有调用物理引擎、更新权重或修改正式入口。D05 未提交文件不作为复现依赖。[交接与公式](AI_RESEARCH_REVIEW.md) · [离线结果](../../runs/results/D06/math01.json)

## 如何复核

在项目根目录将下方 Python 代码传给 `python -B -`，只需 NumPy 和标准库。输出为 JSON。记录中的 `protocol_sha` 是核对时的 HEAD，复现若使用更新提交，该字段自然不同。输入指纹按文件原始字节核对，浮点结果按误差核对。归档使用 `runs/results/D06/math01.json`，再次核对另取文件名。

1. 按 RAM、SSD 计算单份可放集合，检查嵌套与覆盖条件。对两张已经公开的历史矩阵构造严格分数证书，并计算三部分正交分解及逐阶段变动。没有使用它们训练。
2. 取 3 个阶段与 3 个节点的两资源小题。枚举 512 张矩阵并给每个合法目标构造证书。另枚举所有单份投票、阶段顺序和节点顺序。逐前缀检查锁定可行性，再检查并行匹配的每个节点至多命中一次。小题中的循环是数学核对，不规定在线执行顺序。
3. 以一个高斯坐标、四个输出区间验证配对梯度。两个区间代表不同超限时间，两个代表不同完整运行值。由高斯区间质量导数计算两份独立抽样的对称估计期望，和固定右侧参考分布的中心差分比较。这里只检查公式与系数。
4. 上一轮每种子四期，按已到达的分类工作量核对上一期占优业务组与下一期较快布局的一致次数。只用于检验机械延用上一期的局限，不能当成动态部署仿真。

```python
from pathlib import Path
import hashlib, itertools as it, json, math, subprocess
import numpy as np

root=Path('runs/results')
env=Path('configs/environment.yaml')
svc=Path('configs/services.yaml')
archive=root/'ENV_DEMAND01/check01'
data=archive/'layouts.npz'
record=archive/'results.json'
E,S=(json.loads(x.read_text(encoding='utf8')) for x in (env,svc))
D=np.array([S['ram_stage'],S['ssd_stage']]).T
B=np.array([E['ram_node'],E['ssd_node']]).T
M=(D[:,None]<=B).all(2)
n=M.sum(1)
d=int(n.sum())
def classes(F):
    sets=sorted(set(tuple(r) for r in F),key=sum)
    G=np.array(sets)
    assert not (G[:-1]&~G[1:]).any()
    ids=(F[:,None]==G).all(2).argmax(1)
    cumulative=np.bincount(ids).cumsum()
    lower=(len(F)+cumulative)//2
    assert (G.sum(1)>=lower).all()
    return G,ids,cumulative,lower
G,ids,cumulative,lower=classes(M)
def pieces(Y):
    assert np.all(Y[~M]==0)
    group=M*(Y.sum(1)/n)[:,None]
    constant=M*(Y.sum()/d)
    return constant,group-constant,Y-group
def legal(X,A,C):
    return X.any(1).all() and (X.T@A<=C+1.e-9).all()
def certificate(X,F,A,C):
    # Each selected first copy votes with a strict margin. All accepted
    # singletons can be retained, and all positive extras jointly fit.
    assert legal(X,A,C)
    w=np.zeros_like(F)
    w[np.arange(len(X)),X.argmax(1)]=True
    z=np.where(w,2.,np.where(X,1.,-1.))*F
    p=z-F*(z.sum(1)/F.sum(1))[:,None]
    assert np.array_equal(np.where(F,p,-np.inf).argmax(1),w.argmax(1))
    assert legal(w,A,C)
    rem=C-w.T@A
    extra=(z>0)&~w
    assert (extra.T@A<=rem+1.e-9).all()
    assert np.array_equal(w|extra,X)
    return z
with np.load(data) as f:
    a,b=(f[j].astype(bool) for j in ('A','B'))
for x in (a,b):
    z=certificate(x,M,D,B)
    np.testing.assert_allclose(sum(pieces(z)),z,atol=1.e-12)
delta=b.astype(float)-a
parts=pieces(delta)
gram=np.array([[float((t*u).sum()) for u in parts] for t in parts])
np.testing.assert_allclose(gram,np.diag(np.diag(gram)),atol=1.e-12)
assert abs(gram.trace()-np.count_nonzero(delta))<1.e-10
changed_rows=(delta.sum(1)!=0).sum()
different_count=int(abs(delta.sum(1)).sum())
moves=int((abs(delta).sum()-different_count)/2)
# Exhaust all votes, priority orders, fallback host orders and all output
# matrices on a small nested two-resource example. Not the training decoder.
A=np.array([[2,1],[1,2],[1,1]])
C=np.array([[2,2],[3,3],[1,2]])
F=(A[:,None]<=C).all(2)
groups,gid,_,_=classes(F)
legal_count=0
for bits in it.product((0,1),repeat=9):
    X=np.array(bits,dtype=bool).reshape(3,3)
    if legal(X,A,C):
        certificate(X,F,A,C)
        legal_count+=1
trials=0
for vote in it.product(*(np.flatnonzero(row) for row in F)):
    for order in it.permutations(range(3)):
        take=np.zeros_like(F)
        load=np.zeros_like(C)
        for i in order:
            j=vote[i]
            load[j]+=A[i]
            take[i,j]=(load[j]<=C[j]).all()
        locks=take & (take.sum(0)>=2)
        def feasible(L):
            q=np.bincount(gid[~L.any(1)],minlength=len(groups))
            c=(groups & ~L.any(0)).sum(1)
            return (q.cumsum()<=c).all()
        assert feasible(locks)
        for i in order:
            if not take[i].any() or locks[i].any():
                continue
            test=locks.copy()
            test[i]=take[i]
            if not feasible(test): break
            locks=test
        for hosts in it.permutations(range(3)):
            free=groups & ~locks.any(0)
            Q=np.bincount(gid[~locks.any(1)],minlength=len(groups)).cumsum()[:,None]
            c=free[:,list(hosts)].cumsum(1)
            f=Q+np.minimum(0,np.minimum.accumulate(c-Q,axis=0))
            hit=np.diff(np.diff(f,axis=0,prepend=0),axis=1,prepend=0)
            assert np.isin(hit,[0,1]).all() and (hit.sum(0)<=1).all()
            Y=locks.copy()
            for g in range(len(groups)):
                rows=[i for i in order if not Y[i].any() and gid[i]==g]
                cols=[hosts[j] for j in np.flatnonzero(hit[g])]
                assert len(rows)==len(cols)
                for i,j in zip(rows,cols): Y[i,j]=True
            assert (Y.sum(1)==1).all() and legal(Y,A,C)
            trials+=1
# Two failure times in units of H, then two settled operating scores.
def preference(i,j):
    if (i<2)!=(j<2): return float(i>=2)-float(j>=2)
    if i<2:
        u,v=[.1,.7]
        r=[u/(1+u),v/(1+v)]
        return r[i]-r[j]
    r=[-3.0,-2.2]
    diff=r[i-2]-r[j-2]
    return diff/(1+abs(diff))
W=np.array([[preference(i,j) for j in range(4)] for i in range(4)])
assert np.array_equal(W,-W.T)
cuts=np.array([-np.inf,-.65,.1,.6,np.inf])
sigma=.5
def prob(mu):
    return np.diff([.5*math.erfc(-(x-mu)/sigma/math.sqrt(2)) for x in cuts])
def gradient(mu):
    # Integral of (z-mu)/sigma^2 under the normal density on each bin.
    t=(cuts-mu)/sigma
    return -np.diff(np.exp(-.5*t*t)/math.sqrt(2*np.pi))/sigma
errors=[]
for mu in (-1.1,-.3,.35,1.2):
    p=prob(mu)
    dp=gradient(mu)
    symmetric=.5*np.sum((np.outer(dp,p)-np.outer(p,dp))*W)
    h=1.e-5
    # The right-hand distribution must stay frozen.
    numeric=(prob(mu+h)-prob(mu-h))@W@p/(2*h)
    errors.append(abs(symmetric-numeric))
assert max(errors)<1.e-8
cases=json.loads(record.read_text(encoding='utf8'))['cases']
checks=[]
for c in cases:
    y=np.array(c['counts'])
    w=np.array([sum(S['work'][k] for k in chain) for chain in S['services']])
    r=y*w/7200
    contrast=r[:,[2,8,9]].sum(1)-r[:,[3,4,6]].sum(1)
    gap=np.array(c['layouts']['B']['period_ms'])-np.array(c['layouts']['A']['period_ms'])
    assert np.all(np.sign(gap)==np.sign(contrast))
    checks.append((np.sign(gap[1:])==np.sign(contrast[:-1])).astype(int))
report=dict(round='D06',source='a8845904aa4c2126cd695a537db1cc82d9b263e1',
    protocol_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    inputs={str(f.as_posix()):hashlib.sha256(f.read_bytes()).hexdigest() for f in (env,svc,data,record)},
    mode='offline algebra only',physical_seconds=0,training_steps=0,
    eligible=d,dimensions=[1,27,d-28],sizes=G.sum(1).tolist(),
    cumulative=cumulative.tolist(),required=lower.tolist(),
    row_sizes=n.tolist(),counts=[int(a.sum()),int(b.sum())],intersection=int((a&b).sum()),
    flips=int(abs(delta).sum()),stages_with_different_count=int(changed_rows),
    net_count_edits_by_row_L1=different_count,within_stage_relocations=moves,
    squared_components=np.diag(gram).tolist(),
    toy_legal=legal_count,toy_orders=trials,gradient_abs_errors=errors,
    previous_mix_correct_for_periods_2_3_4=np.sum(checks,axis=0).tolist())
print(json.dumps(report,ensure_ascii=False,indent=2))
```

## 后续实现的最小验证口径

以下是设计的一部分，当前没有执行。所有物理实验仍由项目主程序进入。沿用同一检出目录，使用 ENV_DEMAND01 的 `MixDemand` 和固定负载感知 S。每次提交需要登记代码 SHA、配置与初始参数指纹、动作、随机键、队列快照身份、实际模拟秒数、额外尾流、独立状态与更新次数。相同起点、外生流和相同动作可以复用物理结果，抽样次数及似然项仍按原样保留。

- **先检查接口。** 被遮蔽位置恒零。对既有 A/B 及随机合法目标复原，校验 RAM、SSD、阶段覆盖、提交前后矩阵相同。固定其他块分别平移全局与单阶段，检查单调性。固定历史后篡改未来控制信息，动作不得变化。复核未收齐的对照不能更新。
- **再验证学习。** 用两个随机初始化，训练与验证需求不重叠。每组奇偶各半，至少覆盖次期、反转期、延续期。保持训练前、中间、末次冻结点，不按验证结果挑选。第一轮小规模实现建议训练种子 126601–126608，留出 126701–126704，初始化 13、14。正式启动前查重，已公开的 126510–126514 只作回归。训练按四轮小批次组织，每轮每初始化一正一反两条独立八小时轨迹，奇偶各一。四期连续，状态不可重置。每期一个完整动作及三个单块重采样，最多 2×8×4×4＝256 个期长分支，含主路径，不含结算尾流及评估。权重在小批次完成前冻结。主路径失败不生成后续虚拟状态。这个预算只验证机制能否工作，不足以证明收敛。
- **同一留出需求上的对照。** 主对照为同初始化的首装保持、同一训练分布上事先固定的强静态、D02 及 D06。强静态由已有容量规划器只用训练数据确定，历史 A/B 另列。观测消融只换历史，不动输入状态中的旧矩阵和物理队列。若需检验分块信用，用相同的四次物理预算改作两对独立全量重抽，其他条件相同。未训练对照明确标识。
- **报告。** 八小时实跑为四个连续决策期。按期记录实际完成、失败和三类动作变化。跨期旧请求只在原到达批计一次。完整轨迹用请求加权平均时延、P95、P99、最差期和原程序统计。相同起点的布局互换、错配历史只用于解释学习，不能代替主轨迹。新旧失败均保留。不要在看到结果后改变停止条件、状态来源、假定的优势方向或输入历史。
