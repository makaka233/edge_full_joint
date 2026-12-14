# D08　D06 训练记录复算

这是文档中的只读复算方法，使用项目已有的 D06 解码器。未改模型、执行训练、推进物理时钟或生成新需求。输入取自 `runs/results/D06_IMPL01/run01`。D08 基线为 `62d13872b097320a666b0f020eec86c154563ae0`，其部署算法仍为 D06。D07 是已否决的讨论稿，本轮没有使用其中的训练设计。

1. 每批有两条训练轨迹。由每条首装保存的三个原抽、三个重抽张量及其随机键，减去对应投影噪声独立还原每块均值。前四批的采样版本就是第 0 至 3 次更新完成后的策略。末批用已公开的四条单次随机评价的**首装评分**还原。此时未收到任何请求，只取评分和随机键，未以这些留出需求的结果选择模型或计算负载。
2. 核对每一批不同轨迹、各自原抽和重抽还原的评分相等，复核第 0、2、4 批保存的确定性首装动作和四次更新的首装 KL。只比较相同的首装观测。没有存储每一步的重部署观测，不能外推到重部署。
3. 固定 4096 个独立噪声表，所有批次使用同一组噪声做配对。原 D06 从三个独立标准正态向量分别投影到相互正交的三个子空间。该和为正态，协方差为三个投影之和，在可部署位置上即单位阵。故这里等价地在 836 个有效位置独立抽取标准差 0.5 的高斯变量，再用同一个 D06 函数解码。比较相同噪声时输出是否相同，也比较每个位置的边际选择频率。这些是已有冻结模型的离线抽样，不是 4096 条仿真。
4. static.npz 中 rates 按训练键再按期排列。仅取每条训练需求首期的 10 类实际请求率，以请求率乘阶段工作量，检查是否存在单个阶段工作率大于其所有可用主机算力之和。每个抽样动作分别对 8 个训练需求做离线核算。各需求对应相同动作，不能把 32768 项当作相互独立的仿真。该必要条件只用于解释分布变化，不参与更新、不作标签、不作硬约束。真实结清率、时延与原始回报只能来自物理运行。
5. 在项目根目录、已有 D06 的原生库和相同 CPU 版 PyTorch 下复核。导入 simulation.topology 需能找到既有原生库。保留首次审查记录，复核时把 check01 换成新目录。输出中 source 为原始轨迹文件的主名，identical、mean_flips、different_frequency 均相对于同初始化第 0 批，最后一项为最大单位置频率绝对差。

~~~powershell
$env:PYTHONUTF8='1'
$env:FAST_NATIVE_BUILD_DIR="$PWD/runs/results/D06_IMPL01/build01"
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
@'
from pathlib import Path
import hashlib, json, subprocess
from collections import Counter
import numpy as np
import torch
from agents.deployment.d06 import Matrix, SIGMA
from simulation.topology import CPU, STAGE_SERVICE, WORK

torch.set_num_threads(1)
path=Path('runs/results/D06_IMPL01/run01')
out=Path('runs/results/D08/check01')
out.mkdir(parents=True,exist_ok=True)
def read(name):
    return json.loads((path/(name+'.json')).read_text(encoding='utf8'))
meta=read('manifest')
dec=Matrix()
mask=dec.fit
assert dec.width==836 and SIGMA==0.5
def recover(tag):
    row=read(tag)['period_data'][0]
    assert row['period']==1 and row['prior_pending']==0
    with np.load(path/(tag+'.npz')) as z:
        x=z[tag+'-p1-x'][0]
        y=torch.tensor(z[tag+'-p1-z'])
    noise=[]
    for k,key in enumerate(row['keys']):
        e=torch.randn(mask.shape,dtype=y.dtype,generator=torch.Generator().manual_seed(key))
        noise.append(dec.split(e)[k%3])
    estimate=y-SIGMA*torch.stack(noise).reshape(y.shape)
    assert torch.max(abs(estimate[0]-estimate[1]))<1e-10
    np.testing.assert_array_equal(dec(y[0].sum(0)).numpy(),x)
    return estimate[0]

weights=read('updates')['updates']
trials=[read(p.stem) for p in sorted(path.glob('train-*.json'))]
assert len(trials)==16
groups=Counter()
for t in trials:
    for j,s in enumerate(t['period_data']):
        main=s['branches'][0]
        for b,arm in enumerate(s['branches'][1:],1):
            label=('same' if s['reuse'][b]==0 else
                   ['both_settled','one_settled','both_failed'][int(main['severe'])+int(arm['severe'])])
            groups[('later' if j else 'initial')+'_'+label]+=1
N=4096
g=torch.Generator().manual_seed(82026)
errors=torch.randn((N,28,32),dtype=torch.float64,generator=g)*SIGMA*mask
rates=np.load(path/'static.npz')['rates'][::4]
assert rates.shape==(8,10)
need=np.asarray(WORK)*rates[:,np.asarray(STAGE_SERVICE)]
data=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          run_sha=meta['sha'],n=N,seed=82026,torch=str(torch.__version__),
          numpy=np.__version__,train=meta['train'],pairs=dict(groups),
          settled_full=sum(t['original_return'] is not None for t in trials),
          cases={})
for init in meta['initializations']:
    steps=[row for row in weights if row['init']==init]
    records=[]
    for k in range(5):
        tags=([f'train-{init}-{seed}' for seed in meta['train'][k*2:k*2+2]] if k<4
              else [f'eval-draw-{init}-{seed}' for seed in meta['holdout']])
        components=recover(tags[0])
        for tag in tags[1:]:
            assert torch.max(abs(components-recover(tag)))<1e-10
        mu=components.sum(0)
        mean_action=dec(mu).numpy()
        if k in (0,2,4):
            for seed in meta['holdout']:
                name=f'eval-d06-{init}-{k}-{seed}'
                with np.load(path/(name+'.npz')) as z:
                    np.testing.assert_array_equal(mean_action,z[name+'-p1-x'][0])
        if k:
            for j,key in enumerate(['global','allocation','location']):
                kl=float((components[j]-previous[j]).square().sum()/(2*SIGMA**2))
                recorded=steps[k-1]['roles'][0]['blocks'][key]['kl']
                assert abs(kl-recorded)<1e-4, (init,k,key,kl,recorded)
        previous=components
        actions=torch.cat([dec(mu+e) for e in errors.split(128)]).numpy()
        cap=actions@np.asarray(CPU,dtype=float)
        excess=(need[None,:,:]>cap[:,None,:]).any(axis=2)
        if k==0:
            m0,x0,z0,e0=mu,actions,mean_action,excess
        delta=(mu-m0)[mask]
        flips=(x0!=actions).sum((1,2))
        records.append(dict(batch=k,source=tags,mu_rms=float(delta.square().mean().sqrt()),
            max_abs=float(delta.abs().max()),det_replicas=int(mean_action.sum()),
            det_flips=int((z0!=mean_action).sum()),identical=int((flips==0).sum()),
            mean_flips=float(flips.mean()),different_frequency=float(abs(actions.mean(0)-x0.mean(0)).max()),
            overloaded_total=int(excess.sum()),overloaded_by_seed=excess.sum(0).tolist(),
            alleviated=int((e0 & ~excess).sum()),introduced=int((~e0 & excess).sum())))
    data['cases'][init]=records
(out/'audit.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
print(data['pairs'])
for i,rows in data['cases'].items():
    for r in rows:
        print(i, r['batch'],*[round(r[k],6) for k in ['mu_rms','det_flips','identical','mean_flips','different_frequency','overloaded_total','alleviated','introduced']])
'@ | python -B -
~~~

## 名义到达率能否反映首装风险

补充核算只读配置里的名义到达率和已执行的初始动作。BASE 由 [仿真配置](../../simulation/demand_mix.py) 中各类人口、活跃比例、注册比例、间隔和偏好导出，没有使用起始方向或未来样本。每条训练轨迹只看第一期，按 reuse 只计实际执行分支。用首装矩阵每行可达主机算力之和作分母。这个计算在获得矩阵后才能做，不能在生成之前送入策略。这里也没有将名义率实际送入任何网络。确定性均值矩阵取第一条留出记录，其首装在同一检查点四条需求间已核对完全一致。

在上面命令之后执行。保存结果中的 sha 指向补充核查所采用的版本。

~~~powershell
@'
from pathlib import Path
import json, subprocess
import numpy as np
from simulation.topology import CPU, WORK, STAGE_SERVICE
from simulation.demand_mix import BASE

path=Path('runs/results/D06_IMPL01/run01')
out=Path('runs/results/D08/check01')
read=lambda p:json.loads(p.read_text(encoding='utf8'))
d=read(out/'audit.json')
d2=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        run_sha=d['run_sha'],nominal=BASE.tolist(),arms=[],deterministic=[])
nominal=BASE[np.asarray(STAGE_SERVICE)]*np.asarray(WORK)
def check(x):
    capacity=x@np.asarray(CPU)
    a=nominal/capacity
    i=int(np.argmax(a))
    return dict(stage=i,hosts=np.flatnonzero(x[i]).tolist(),work=float(nominal[i]),
                capacity=float(capacity[i]),ratio=float(a[i]))
for p in sorted(path.glob('train-*.json')):
    s=read(p)['period_data'][0]
    with np.load(p.with_suffix('.npz')) as z:
        x=z[p.stem+'-p1-x']
        for b,v in enumerate(s['branches']):
            if s['reuse'][b]==b:
                d2['arms'].append(dict(key=p.stem,arm=b,stopped=v['severe'],**check(x[b])))
for init in [13,14]:
    for k in [0,2,4]:
        tag=f'eval-d06-{init}-{k}-126701'
        with np.load(path/(tag+'.npz')) as z:
            d2['deterministic'].append(dict(init=init,batch=k,**check(z[tag+'-p1-x'][0])))
for name,flag in [('stopped',True),('settled',False)]:
    a=[x for x in d2['arms'] if x['stopped']==flag]
    d2[name]=dict(n=len(a),above_one=sum(e['ratio']>1 for e in a))
assert len(d2['arms'])==48
(out/'nominal.json').write_text(json.dumps(d2,indent=2)+'\n',encoding='utf8')
print(d2['stopped'],d2['settled'])
'@ | python -B -
~~~
