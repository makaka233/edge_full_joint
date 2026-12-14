# D07　部署训练信号核查

基线版本 `3f1655b59edb9de1d6bbb26f0baac1d32cac75b0`。从同一项目根目录读取 D06 的原始训练文件，离线核算单阶段与多阶段共用节点上的算力。只用 126601–126608 和原始训练动作。没有增加物理分支、改变仿真、更新策略或使用留出集。用训练记录中的实际执行编号去重。

- period_load 按完整外生需求统计，含停算以后尚未发给物理引擎的部分，只用于事后解释。
- observed_load 以分支实际达到的时间截断，至多一整期。续算尾流只影响结清情况，不计入本期到达。按停算时刻之前的请求重建，主路径停算记录逐一核对到达数。旧请求、通信与节点调度竞争未计入算力下界。
- 每个流量规划问题均检查负载最紧的阶段集合及其可用节点集合，直接以工作率和独占容量之比复核最优值。同一快照的分支属于相关配对，不能当成独立种子。核验目录为 `runs/results/D07/audit01`，复核时可更换末级目录保留原始记录。

~~~powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
@'
from pathlib import Path
import hashlib, json, subprocess
import numpy as np
import scipy
from scipy.optimize import linprog
from simulation.topology import CPU, WORK, STAGE_SERVICE
from simulation.demand_mix import MixDemand, H

r = Path('runs/results')
f = r/'D06_IMPL01'/'run01'
out = r/'D07'/'audit01'
out.mkdir(parents=True,exist_ok=True)
read = lambda p: json.loads(p.read_text(encoding='utf8'))
digest = lambda b: hashlib.sha256(b).hexdigest()
meta = read(f/'manifest.json')
train = meta['train']
rates = np.load(f/'static.npz')['rates']
hosts = np.asarray(CPU)
assert rates.shape == (4*len(train),10)
def bottleneck(x,rate):
    work = rate[np.asarray(STAGE_SERVICE)] * WORK
    i,j = np.nonzero(x)
    eq = np.c_[np.eye(len(work))[i].T, np.zeros(len(work))]
    ub = np.c_[np.eye(len(hosts))[j].T, -hosts]
    result = linprog(np.r_[np.zeros(len(i)), 1.], A_eq=eq,b_eq=work,
                     A_ub=ub,b_ub=np.zeros(len(hosts)),method='highs')
    assert result.success
    cut = np.flatnonzero(result.eqlin.marginals > 1e-8)
    nodes = np.flatnonzero(x[cut].any(0))
    ratio = work[cut].sum()/hosts[nodes].sum()
    assert abs(ratio-result.fun)<1e-7
    return dict(single=float((work/(x@hosts)).max()),joint=float(ratio),
                stages=cut.tolist(),hosts=nodes.tolist(),
                load=float(work[cut].sum()),cpu=float(hosts[nodes].sum()))
events = []
for idx,seed in enumerate(train):
    trials = [read(f/f'train-{init}-{seed}.json') for init in meta['initializations']]
    demand = MixDemand(seed)
    for j in range(max(len(t['period_data']) for t in trials)):
        rows = demand.read(j*H,(j+1)*H)
        rate = rates[4*idx+j]
        np.testing.assert_allclose(rate,np.bincount(rows['svc'],minlength=10)/H)
        tape_sha = digest(rows.tobytes())
        for t in trials:
            assert t['tapes'][j]==tape_sha
            if j>=len(t['period_data']): continue
            period = t['period_data'][j]
            name = t['tag']
            with np.load(f/(name+'.npz')) as z:
                actions = z[f'{name}-p{j+1}-x']
            for b,a in enumerate(period['branches']):
                if period['reuse'][b]!=b: continue
                x = actions[b]
                assert digest(x.tobytes())==a['matrix_sha']
                dt = min(H,a['elapsed'])
                n = int(rows['t'].searchsorted(j*H+dt,side='left'))
                prefix = np.bincount(rows['svc'][:n],minlength=10)/dt
                if b==0 and a['severe']:
                    assert n+sum(round(rates[4*idx+i].sum()*H) for i in range(j))==t['arrivals']
                events.append(dict(trial=name,period=j+1,arm=b,snapshot=period['snapshot'],
                    matrix=a['matrix_sha'],severe=a['severe'],mean_ms=a['mean_ms'],
                    local_score=a['score'],elapsed=a['elapsed'],prefix_count=n,
                    period_load=bottleneck(x,rate),observed_load=bottleneck(x,prefix)))
        demand.advance()
assert len(events)==63
stats={}
for label,fail in [('stopped',True),('settled',False)]:
    a=[e for e in events if e['severe']==fail]
    s={'n':len(a)}
    for t in ['period_load','observed_load']:
        for metric in ['single','joint']:
            values=[e[t][metric] for e in a]
            s[t+'_'+metric]={'above_one':sum(v>1 for v in values),
                 'range':np.quantile(values,[0,.5,1]).tolist()}
    stats[label]=s
report=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   run_sha=meta['sha'],scipy=scipy.__version__,numpy=np.__version__,train=train,
   manifest=digest((f/'manifest.json').read_bytes()),stats=stats,events=events)
(out/'capacity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(stats)
'@ | python -B -
~~~
