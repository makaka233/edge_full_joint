# D_DECISION_20261214 · 竞争感知能否改善独立部署

## 运行前登记

分支 `research/d-decision-20261214`，起点 [D_COMPETITION](../D_COMPETITION_20261214/AI_RESEARCH_REVIEW.md) 的 `31f9e75e4e8cc1075a756b269f14d6dc57edabec`。不改任何正式算法、物理、需求、费用、网络结构和合法生成。用已封存的逐格 A、竞争 B 两个感知分支，读取同初始化 13、14 的探针并核对哈希。原 D 与感知参数冻结，只更新同一起点的 17→2 线性评分头。另保留未更新的原 D。观察状态取原 D 在空历史下的初始部署及首 GS 的完整到达历史。各次独立装入 D 输出，固定在途感知调度，不执行 T，不计首次切换。

### 学习预算和反馈

训练用 8301–8308。每个需求从第二 GS 开头连续取 24 份互不重叠的 10 秒请求片段。每步取连续四个需求，各自从同一高斯策略独立采两张评分表，两张矩阵分别进入相同的真实仿真，均参与梯度，不选优。两组同初始化同随机数，训练随机键 90000 加初始化。48 步，每步八次独立回放，每组每初始化 384 次，共 1,536 次。原 Adam 学习率 0.003，梯度范数裁剪 5，标准差 0.5，末次参数评价，无追加调参。

按 [D_QUALITY 的独立目标](../D_QUALITY_20261214/AI_RESEARCH_REVIEW.md)，令 $R=-10\bar L_{秒}-H(X)$，$H$ 为原持有费。短片段用其完成均值估计一期间的时延项，保留每期持有费尺度。各片段从空队列开始，有限请求输入结束后等全批真实完成，不删负峰、不造罚时。此设计让差部署也有完整反馈，但边界缺少新竞争，会低估连续积压，不能当作正式 GS 训练。

给定相同历史和外生输入，记 $g_i=\nabla_\theta\log p_\theta(z_i\mid h)$，两份样本对独立部署目标的梯度估计为

$$
\frac{1}{2}(R_1-R_2)(g_1-g_2).
$$

两份评分独立，故条件期望中交叉项为零。按原评分维度 896 归一再对四对平均。梯度只经过连续高斯评分的对数密度，采样值、二值矩阵、物理反馈都不反传。不把此密度当作二值矩阵概率。此处检验单次独立决策，未替换正式训练的时间信用制度。

### 冻结评价

7401–7403 为已知问题，8401–8403 为预留新需求。每个需求两个初始化，对未训练、A、B 的均值和单次采样各测同一批第二 GS 首 60 秒有限流量，保留全部结果。采样用原首次探索键。均值另测第二个完整 7200 秒 GS，结算时引入同源后续真实流量。共 72 个短窗、36 个完整窗口目标。相同矩阵复用真实结果。旧六组原 D 完整记录仅在部署矩阵、原批及后续源指纹一致时复用。沿用每 30 秒检查原批在途超过 2500 或次 GS 末未结清的计算止损，不给失败项估算均值和 Reward。

首看新需求各初始化的均值部署。B 须对 A 和未更新 D 减少 CPU 必要条件超限（或均为零）、不增加止损、降低配对请求加权完成均值、提高等权平均原始回报。若完整配对有未结清，不报告幸存样本汇总或宣称通过。单列旧六组算力缺口及采样结果。两初始化不能证明稳定收敛。无论结果如何不在本轮更换机制。

## 验收结果

**未通过。** 竞争信息改善了上轮的压力辨识，但这次只训练线性评分头，未获得比逐格对照更好的确定性部署。六个需求 × 两个初始化，A、B 最终给出的 12 对均值矩阵逐位相同。新需求上，原 D、A、B 各有 4/6 例因积压停算，旧需求各有 5/6 例停算。没有依据推荐切换正式训练入口或启动长训。

执行及登记提交 [38c406eb7e180e4cb770090bbe93d9481754964b](https://github.com/makaka233/edge_full_joint/commit/38c406eb7e180e4cb770090bbe93d9481754964b)。[比较程序](../../comparison/physical.py#L2499) 只通过 `main.py physical --d-decision` 启用，外加测试、帮助和本报告。与起点相比，`agents`、`simulation`、`training`、`configs` 和物理比较 C++ 均无修改。实验使用固定在途感知调度，T 未参与，考察 D 自己给出的部署。没有正式训练 GS，也没有新超时或人为罚时。

### 真实长窗结算

$\rho=\max_{K\ne\emptyset}\frac{\sum_{i\in K}d_i}{\sum_{j\in N_X(K)}c_j}$。$N_X(K)$ 为这组阶段可用节点的并集，分母对共享算力只计一次。表中用本期真实到达计算，仅供事后审查。大于 1 表示本批所需 CPU 工作量超过这些节点一整期的能力。小于等于 1 也不能保证无排队。所有阶段、节点从 0 编号。

表中“原→末”是原 D 对 A、B 相同末态。完成项给出请求均值、P99（ms）及含持有费的原始 Reward，三臂完全相同。停算项给出仿真秒数和当时原批在途数。相同结果只写一次。停算不构成物理超时，未结清回报保留空值。

|需求|初始化|改动位数|原→末 ρ|原→末结算结果|
|---|---:|---:|---|---|
|[8401](../../runs/results/D_DECISION_20261214/run01/eval-8401.json)|13|3|1.008→1.008|6960 秒，2504→2503|
|8401|14|0|0.834|375.257 / 1529.5 / −3.95528|
|[8402](../../runs/results/D_DECISION_20261214/run01/eval-8402.json)|13|3|2.480→2.480|60 秒，4276→2907|
|8402|14|3|1.526→1.526|60 秒，2693→2686|
|[8403](../../runs/results/D_DECISION_20261214/run01/eval-8403.json)|13|0|1.398|180 秒，2874|
|8403|14|0|0.759|349.748 / 920.0 / −3.70019|
|[7401](../../runs/results/D_DECISION_20261214/run01/eval-7401.json)|13|0|0.739|421.862 / 1124.4 / −4.41277|
|7401|14|0|1.287|600 秒，2507|
|[7402](../../runs/results/D_DECISION_20261214/run01/eval-7402.json)|13|3|2.128→2.128|60 秒，3002→3004|
|7402|14|0|4.965|90 秒，3684|
|[7403](../../runs/results/D_DECISION_20261214/run01/eval-7403.json)|13|3|1.095→1.061|330 秒、2671 → 930 秒、2606|
|7403|14|0|1.326|150 秒，2616|

按相同需求和矩阵复用，36 个目标记录中有 9 个结清，27 个停算。去重后 17 个独立长窗结果包括 6 个核对原批与后续流量指纹的历史结果、11 次本轮实际执行（2 次结清、9 次停算，原批合计已进入 3,456,346 个请求，不含后续流量）。表中不能将同一矩阵的复用计作独立重复，也不能只用完成的三个条件计算“平均改善”。

### 60 秒有限输入对照

下表只看新需求。每行合并三条相同的配对需求，时延按请求数加权，Reward 按片段等权，最坏 P99 取三个片段 P99 的最大值。单位均为 ms，按仿真时钟计算。有限流量排空后可得到很大的真实完成时延，这些值全部保留。

|初始化|推理|均值 原 / A / B|Reward 原 / A / B|最坏 P99 原 / A / B|
|---|---|---|---|---|
|13|均值|11256.44 / 8050.58 / 8050.58|−91.032 / −67.551 / −67.551|86691 / 86825 / 86825|
|14|均值|4922.35 / 4928.24 / 4928.24|−37.277 / −37.321 / −37.321|39013 / 39010 / 39010|
|13|单次采样|8026.15 / 8026.47 / 8026.47|−60.189 / −60.192 / −60.192|86798 / 86775 / 86775|
|14|单次采样|8085.65 / 8085.65 / 12986.91|−60.271 / −60.271 / −96.189|86037 / 86037 / 133020|

72 个短窗目标去重后实际回放 35 次，315,483 个请求。旧需求与新需求的全表见 [verification.json](../../runs/results/D_DECISION_20261214/verification.json) 的 `summary`。初始化 13 的均值改善主要来自 8402，首 60 秒由 20,706.60 降至 13,660.28 ms，A、B 改善相同。初始化 14 的单次采样在 8402 由 A 的 17,396.48 恶化到 B 的 28,160.89 ms。单个随机键只说明有这种风险。

### 断点定位

1. **训练确实走出了不同的动作。** 同初始化首步八张矩阵严格相同。全程同噪声下，A、B 的训练矩阵在初始化 13 有 139/384 次不同，在 14 有 198/384 次不同。各网络 48 步梯度均非零，裁剪前最大范数 2.520，没触发阈值 5。不能把这次失败归因于没有更新或频繁裁剪。
2. **均值部署对学习和需求都不够敏感。** 事后用相同输入重放 4 份模型每步评分头，共 1,152 次前向，不用这些结果选检查点。B 每一步相对原 D 最多改变 5/896 个位置，末步 7/12 个条件完全不变，其余 5 个各改 3 位。三条新需求下，同初始化最终只给出一种均值矩阵。原 D 在这三条需求上各有两种。B 的首次探索矩阵与自身均值却相差 85–95 位。末步去除全矩阵公共平移后，B 残差均方根仅 0.012–0.035，原分数去均值后为 0.731–0.740。公共平移能改变过零情况，不能改变相对顺序。详见 [逐步回放](../../runs/results/D_DECISION_20261214/mean-history.json) 和 [评分分解](../../runs/results/D_DECISION_20261214/score-effect.json)。
3. **在已可预见的缺口上，没有把新副本给到关键阶段。** 8402、初始化 13，历史可见的阶段 12 工作量已达可用 CPU 的 2.428 倍。实际期内达 2.480 倍，该阶段仍只有节点 28。A、B 都只改变节点 27 上阶段 0、16、20 的部署。初始化 14 的同批瓶颈阶段 12 仍只在节点 3。这解释了为何有限片段可能改善却仍持续积压。7403、初始化 13 确有缓解，但新瓶颈仍超限。
4. **结论边界。** 训练用分布采样和短期完整回报，验收用确定性输出和连续负载。原 D 有固定的随机逐位置偏置，合法生成按评分排序并受容量约束。全矩阵反馈、冻结特征、原偏置及有限预算的作用没有分别隔离。证据只支持本次评分头未能把竞争信息转成有针对性的部署调整，不能据此判定环境没有优化空间、竞争感知无用或某个因素是唯一根因。

**建议下一步先检查动作与反馈能否对上。** 在同一个历史状态上固定其他条件，用原动作空间中的合法成对变化检验，学到的相对评分到底能否优先改善出现缺口的阶段，并核对真实收益方向。先验证这个关系，再决定是否改变训练方法。本轮未实施新机制，没有给 CPU 加掩码，也没有把诊断比率写入奖励。

### 证据与复现

- [执行清单](../../runs/results/D_DECISION_20261214/run01/manifest.json) 与 [控制台](../../runs/results/D_DECISION_20261214/run01/console.txt)。Windows，Python 3.11.7，NumPy 2.4.6，Torch 2.11.0+cpu，单线程。Zig 的 libunwind 重声明警告保留，进程退出码 0。[100 项测试](../../runs/results/D_DECISION_20261214/tests.xml) 全部通过，无跳过。
- [A13](../../runs/results/D_DECISION_20261214/run01/local-13.jsonl)、[A14](../../runs/results/D_DECISION_20261214/run01/local-14.jsonl)、[B13](../../runs/results/D_DECISION_20261214/run01/peers-13.jsonl)、[B14](../../runs/results/D_DECISION_20261214/run01/peers-14.jsonl) 每行保存一次更新的八个回报和更新后参数。同名 NPZ 的 `actions` 按行、场景、采样序排列。192 个独立请求片段共 277,960 个请求，经四模型各两次采样合计 2,223,680 次请求执行。最小 Reward −130.495，[训练核对结果](../../runs/results/D_DECISION_20261214/train-verification.json) 包含各组负峰。
- 重建全部 192 个训练片段和 6 组评价的原批、前缀及后续请求，核对指纹。按记录重算 1,536 张训练矩阵、192 次梯度和参数、四份末态网络、Adam 张量与随机状态，以及 72 张评价矩阵、持有费、奖励和 36 个长窗状态。复算只重建动作与账本，没有第二次执行全部物理仿真。训练与本轮已结清评价的守恒检查绝对误差均不超过 1.85×10⁻¹⁰，提前停算样本没有终态守恒结论。
- 四个完整 `.pt` 仅保存在本机 `runs/results/D_DECISION_20261214/run01/`，文件哈希见 [核验清单](../../runs/results/D_DECISION_20261214/verification.json)。已验证隐藏上轮本地探针文件后，能从 [上轮输入](../../runs/results/D_COMPETITION_20261214/run01/inputs.npz) 和已发布观测重建四个相同起点。Git 中的逐步参数与动作可复算末次推理，不需要下载模型。

在项目根目录运行。原机使用 `runs/results/FINISH_PF_20261214/build02` 和原有便携 Zig。复现实验用未占用的 run02 目录，原命令使用 run01。若本机没有既有构建，将 `FAST_NATIVE_BUILD_DIR` 设为本轮新目录绝对路径，先执行 `python -B main.py prepare`。比较程序另编译诊断库，使用项目中已有的 Zig，或可用的 g++。

```powershell
$r='runs/results/D_DECISION_20261214'
$base='runs/results/D_COMPETITION_20261214/run01'
$env:FAST_NATIVE_BUILD_DIR=(Resolve-Path 'runs/results/FINISH_PF_20261214/build02').Path
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$r/cache/global"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$r/cache/local"
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -m pytest -q -p no:cacheprovider tests/test_comparison.py tests/test_native_entry.py tests/native7200/test_formal_training_semantics.py --basetemp "$r/test02" --junitxml="$r/test02.xml"
python -B main.py physical --d-decision "$base" --output "$r/run02"
```

<details>
<summary>复核已发布的动作、梯度与回报（不运行物理仿真）</summary>

在上述 PowerShell 环境下从根目录以 Python 执行。保持与原程序相同的双精度回报与单精度网络。若本地存在同名检查点，额外核对模型、Adam 张量和随机状态。

```python
from pathlib import Path
from hashlib import sha256
import json, numpy as np, torch
from comparison.physical import _decision_model,_decision_input,_paired_decision_loss,validate
from agents.deployment.policy import decode_scores_original
from simulation.reward import holding_cost,system_reward
p=Path('runs/results/D_DECISION_20261214/run01')
probe=p.parents[1]/'D_COMPETITION_20261214/run01'
torch.set_num_threads(1)
inits=(13,14)
arms=('local','peers')
models={i:{a:_decision_model(probe,i,a) for a in arms} for i in inits}
batches={s:_decision_input(s,models)[1] for s in range(8301,8309)}
traces={}
train={}
all_trials=[]
for i in inits:
 for a in arms:
    key=f'{a}-{i}'
    records=[json.loads(line) for line in (p/f'{key}.jsonl').read_text().splitlines()]
    x=np.load(p/f'{key}.npz',allow_pickle=False)['actions']
    assert len(records)==48 and x.shape==(384,28,32)
    model=models[i][a]
    rng=torch.Generator().manual_seed(90000+i)
    opt=torch.optim.Adam(model.score.parameters(),lr=.003)
    actions=[]
    for step,record in enumerate(records):
        rr=record['records']
        assert step+1==record['step']
        assert [r['seed'] for r in rr]==list(range(8301+4*(step%2),8305+4*(step%2)))
        mu=torch.stack([model(batches[r['seed']][i]) for r in rr])
        z=mu.detach()[:,None]+.5*torch.randn((4,2,896),generator=rng)
        for j,r in enumerate(rr):
            assert r['offset']==10*(step//2)
            assert traces.setdefault((step,j),r['trace'])==r['trace']
            for k,t in enumerate(r['trials']):
                m=x[step*8+j*2+k]
                validate(m,False)
                assert sha256(m.tobytes()).hexdigest()==t['matrix']
                np.testing.assert_array_equal(decode_scores_original(z[j,k].numpy()),m)
                assert t['holding']==holding_cost(m)
                assert t['reward']==system_reward(t['mean']/1000,t['holding'])
                actions.append(t)
        rew=torch.tensor([[np.float64(t['reward']) for t in r['trials']] for r in rr])
        loss,lp=_paired_decision_loss(mu,z,rew,.5)
        np.testing.assert_array_equal(lp.numpy(),record['logp'])
        opt.zero_grad()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.score.parameters(),5.)
        opt.step()
        assert record['grad']==grad.item() and record['loss']==loss.item(),(record['grad'],grad.item(), record['loss'],loss.item())
        state=torch.nn.utils.parameters_to_vector(model.score.parameters()).detach()
        np.testing.assert_array_equal(state.numpy(),record['head'])
    assert all(r['grad']>0 for r in records)
    path=p/f'{key}.pt'
    if path.exists():
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        assert torch.equal(checkpoint['rng'],rng.get_state())
        assert all(torch.equal(v,checkpoint['net'][k]) for k,v in model.state_dict().items())
        for u,v in zip(opt.state_dict()['state'].values(),checkpoint['optimizer']['state'].values(),strict=True):
            assert all(torch.equal(u[k],v[k]) for k in u)
    train[key]=dict(updates=len(records),norm=float(state.norm()),n=sum(t['arrivals'] for t in actions),
        minimum=min(t['reward'] for t in actions),mean=float(np.mean([t['reward'] for t in actions])),
        max_grad=max(t['grad'] for t in records),max_pending=max(t['pending'] for t in actions))
    all_trials+=actions
    print(key,train[key],flush=True)
assert len(set(traces.values()))==192
print('training conservation',np.amax([t['errors'] for t in all_trials],axis=0))
from comparison.physical import _supply
evals={}
for seed in [8401,8402,8403,7401,7402,7403]:
    r=json.loads((p/f'eval-{seed}.json').read_text())
    f=_decision_input(seed,models)[1]
    mats=np.load(p/f'eval-{seed}.npz',allow_pickle=False)
    assert len(r['arms'])==12 and r['seed']==seed
    for i in inits:
        noise=torch.randn(896,generator=torch.Generator().manual_seed(i))
        for a in ('base',*arms):
            net=models[i]['local'].base if a=='base' else models[i][a]
            mu=net(f[i]).detach()
            for mode,raw in [('mean',mu),('draw',mu+.5*noise)]:
                key=f'{a}-{i}-{mode}'
                m=mats[key]
                t=r['arms'][key]
                np.testing.assert_array_equal(decode_scores_original(raw.numpy()),m)
                assert sha256(m.tobytes()).hexdigest()==t['matrix']
                for field in ['prior','observed']:
                    assert _supply(m,r['plan'][field+'_rps'])==t[field]
                g=t['short']
                assert g['reward']==system_reward(g['mean']/1000,holding_cost(m))
                if mode=='mean':
                    g=t['full']
                    assert g['arrivals']==r['plan']['n']
                    if g['complete']:
                        assert t['reward']==system_reward(g['mean']/1000,holding_cost(m))
                    else:
                        assert t['reward'] is None and g['pending']>0
    evals[seed]=r
print('72 action identities and 36 full statuses verified')
```

</details>
