import csv,json,hashlib,statistics,zipfile,shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path('/mnt/data/P32_research');OUT=ROOT/'results'; FIG=ROOT/'figures'
SEEDS=(13,17);CASES=(986,987)
rows=[];raws=[];train=[];evals=[];matrix=[]
for sd in SEEDS:
    p=Path(f'/mnt/data/P32_seed{sd}')
    rec=json.loads((p/'result.json').read_text())
    assert len(rec)==16
    for x in rec:
        rows.append(x)
        source=p/f'{x["arm"]}-H{x["case"]}-raw.json'
        for rec0 in json.loads(source.read_text()):
            raws.append({'seed':x['seed'],'case':x['case'],'arm':x['arm'],**rec0})
    for method in ('train','margin'):
        f=Path(f'/mnt/data/P32_{method}{sd}/metrics.json')
        r=json.loads(f.read_text())
        for x in r['training']:train.append({'method':method,**x})
        for x in r['evaluation']:evals.append({'method':method,'seed':r['seed'],**x})
        src=f.parent
        shutil.copy2(f,OUT/f'{method}{sd}_metrics.json')
        pr=src/'progress.json'
        if pr.exists():shutil.copy2(pr,OUT/f'{method}{sd}_progress.json')
        for name in src.glob('*-raw.json'):
            shutil.copy2(name,OUT/f'{method}{sd}_{name.name}')
        if (src/'last_D_local.pt').exists():
            # models intentionally excluded from the source-only artifact; local checkpoint preserved in working folder
            pass
    shutil.copy2(p/'calibration_layouts.npz',OUT/f'seed{sd}_calibration_layouts.npz')
    for name in p.glob('*-moves.json'):shutil.copy2(name,OUT/f'seed{sd}_{name.name}')

with (OUT/'position_full_8window_summary.csv').open('w',newline='') as f:
    cols=['seed','case','arm','windows','replicas','requests','e2e_ms','reward','holding','switching','censored','drops','max_backlog','physical_seconds','fingerprint_sha256']
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows([{k:r.get(k,'') for k in cols} for r in rows])
with (OUT/'raw_physical_windows.csv').open('w',newline='') as f:
    cols=['seed','case','arm','period','requests','reward_raw','e2e_penalized','holding_cost','switch_cost','censored','drops','backlog_in','backlog_out','trace_sha256','active_matrix','action']
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows([{k:r.get(k,'') for k in cols} for r in raws])
with (OUT/'training_credit.csv').open('w',newline='') as f:
    cols=sorted(set().union(*(x.keys() for x in train)))
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(train)
with (OUT/'training_holdout.csv').open('w',newline='') as f:
    cols=sorted(set().union(*(x.keys() for x in evals)))
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(evals)

out=[]
for nm in ('D0','static224'):
    for ar in ('random','faster','slower'):
        vals=[];ew=[]
        for sd in SEEDS:
            for case in CASES:
                orig=next(x for x in rows if x['seed']==20261100+sd and x['case']==case and x['arm']==nm)
                cand=next(x for x in rows if x['seed']==20261100+sd and x['case']==case and x['arm']==nm+'-'+ar)
                assert cand['replicas']==orig['replicas'] and cand['requests']==orig['requests'] and cand['fingerprint_sha256']==orig['fingerprint_sha256']
                assert cand['censored']==0 and cand['drops']==0
                vals.append(cand['e2e_ms']-orig['e2e_ms']);ew.append(cand['reward']-orig['reward'])
        out.append(dict(base=nm,variant=ar,delta_e2e_ms=vals,mean_delta_e2e_ms=float(np.mean(vals)),delta_reward=ew,mean_delta_reward=float(np.mean(ew))))
(OUT/'paired_position_effects.json').write_text(json.dumps(out,indent=2)+'\n')

fig,ax=plt.subplots(figsize=(9,5))
x=np.arange(4)
for variant in ('random','faster','slower'):
    vals=next(r['delta_e2e_ms'] for r in out if r['base']=='D0' and r['variant']==variant)
    offset={'random':-.25,'faster':0,'slower':.25}[variant]
    ax.bar(x+offset,vals,width=.23,label=variant)
ax.axhline(0,linewidth=.8)
ax.set_xticks(x,['13/H986','13/H987','17/H986','17/H987'])
ax.set_ylabel('E2E change against D0 (ms); lower is better')
ax.set_title('Twelve stage-location relocations, same replica counts; native physical replay')
ax.legend();fig.tight_layout();fig.savefig(FIG/'position_isolation.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5))
for method in ('train','margin'):
    subset=[x for x in evals if x['method']==method]
    diffs=[];names=[]
    for seed in (20261113,20261117):
        cases=sorted({x['case'] for x in subset if x['seed']==seed})
        for case in cases:
            init=next(x for x in subset if x['seed']==seed and x['case']==case and x['tag']=='initial')
            end=next(x for x in subset if x['seed']==seed and x['case']==case and x['tag']=='final')
            diffs.append(end['e2e_ms']-init['e2e_ms']);names.append(f'{seed%100}/H{case}')
    ax.plot(names,diffs,marker='o',label=f'{method} (its own cases)')
ax.axhline(0,linewidth=.8)
ax.set_ylabel('E2E change after 12 updates (ms); lower is better')
ax.set_title('P32 two exploratory actor-control pilots: independent demand checks')
ax.legend();fig.tight_layout();fig.savefig(FIG/'learning_pilots.png',dpi=170);plt.close(fig)

# human readable report
outsummary='\n'.join(f'- {e["base"]}/{e["variant"]}: mean E2E change {e["mean_delta_e2e_ms"]:+.3f} ms; net Reward {e["mean_delta_reward"]:+.5f}; four cases {[round(q,3) for q in e["delta_e2e_ms"]]}' for e in out)
learn=[]
for method in ('train','margin'):
 for seed in (20261113,20261117):
  subs=[x for x in evals if x['method']==method and x['seed']==seed]
  for case in sorted(set(x['case'] for x in subs)):
   b=next(x for x in subs if x['case']==case and x['tag']=='initial')
   a=next(x for x in subs if x['case']==case and x['tag']=='final')
   learn.append(dict(method=method,seed=seed,case=case,before=b['e2e_ms'],after=a['e2e_ms'],delta=a['e2e_ms']-b['e2e_ms'],delta_reward=a['reward']-b['reward'],before_rep=b['replicas'],after_rep=a['replicas']))
with (OUT/'learning_effects.csv').open('w',newline='') as f:
 col=list(learn[0]);w=csv.DictWriter(f,fieldnames=col);w.writeheader();w.writerows(learn)
content=f'''# P32：分阶段服务部署位置价值及物理反馈学习审计

日期：2026-12-09。基线：P30 固定提交 `2cd3d839dbb5a7d94055baac9603cc9f937fc282`，在P31独立分支基础上继续研究。本次研究是**位置价值诊断和小规模学习原型**，尚未完成独立正式强化学习收敛验收。不得写成最优部署算法已实现。

## 研究目标与限制

部署优化必须同时学习每阶段副本数量与副本位置，并处理各阶段占用同一节点CPU、链路带宽及RAM/SSD的相互作用；不仅仅是扩充副本数量。真正的优化目标为原始系统Reward：时延优先，持有及切换计费原样保留。

同数量位置交换**仅作为实验诊断和训练侧反事实**，不在正式D合法解码器中增加硬配额。真实推理依然一次性输出28×32合法二值矩阵；S336固定，T不更新。没有改动原始24 s窗口、8 s tail、计算和链路KKT、请求、RAM/SSD合法条件或原始Reward。无预设ABC部署池，无PPO。

## A. 真实8窗同副本数量位置隔离实验

使用模型种子20261113、20261117，独立物理需求H986/H987；每个对照方案保持其初始**各阶段副本数逐阶段相等**，从中选择12个阶段进行同阶段旧节点->新节点的位置变化。改变方向有三种：无真实Reward信息的随机合法位置、更短直接计算时间位置、更长计算时间位置。直接计算时间是**实验选点启发式，不是价值网络或在线动作优化**。全部逐窗保留原始记录，对照请求指纹一致，样本无截尾、无丢弃。

{outsummary}

实验强证据：D0副本总数不变而选更快位置的4组E2E均改善（最大5.40 ms），净Reward也均改善。反向选择四组全部恶化，说明位置本身有独立作用。强静态224布局已经较优，同一启发式修改不再稳定获益；“单节点更快”绝不代表“全局部署更优”。

**边界：**这些是离线人为提出的对照，不是网络D通过强化学习自主达到的部署。统计只有2种子×2场景×8窗，不能证明长期收益或最优性；部分部署间的位置竞争是非线性的。

## B. D原始完整矩阵学习原型

`position_train.py`：从D0随机初始化开始，固定S336，训练需求H982/H983上每种子12次成对4窗真实反事实：swap、add、remove均有，直接使用净Reward差值作为局部物理偏好。训练侧只更新原始D网络896个cell_bias，其他网络读出仍冻结；原始合法解码器自由决定副本数，测试H994/H995分别评价8窗。**这只是学习控制诊断，不是已验证无偏的DRL算法。**

| Method | Seed | Case | E2E before | E2E after | Change | Reward delta | Replicas before -> after |
|---|---|---|---:|---:|---:|---:|---|
'''
for r in learn:
 content+=f'|{r["method"]}|{r["seed"]}|H{r["case"]}|{r["before"]:.3f}|{r["after"]:.3f}|{r["delta"]:+.3f}|{r["delta_reward"]:+.6f}|{r["before_rep"]} -> {r["after_rep"]}|\n'
content+='''
该原型 `train` 在4组探索性评价中获得很小的净改善，但实际解码审计发现变化多数为副本**增删**而非同一阶段的纯位置搬迁，说明微小的连续评分更新无法可靠将局部位置价值传递到完整矩阵解码。这不足以满足本轮“放到该放的地方”的要求。

## C. 显式位置偏好原型（负面结果也保留）

`margin_train.py`：训练侧只从H982/H983同请求物理对照中采用正净收益的同阶段位置交换，用两个可学习cell score做软位置偏好更新，正式输出仍由原生自由副本数解码器一次性生成。正例更新可在指定阶段实现旧位置替换为新位置，但偶尔会带来其它阶段的位置增删。双种子各12次真实物理反馈；H996/H997四组8窗探索性评价只有三组改善，种子13的H997恶化0.770ms；**未通过跨场景一致进步验收**。这不是可直接替换P30的最终算法，也不是已证明的端到端自主D学习。

必须警惕此方法仅选择当前评估显著正收益动作作为监督标签：若在正式推理中使用候选反复物理择优，会退化为启发式/反事实物理求解器，而非学到的部署器。这里只在训练阶段使用反事实，验证期严格禁止候选择优。

## D. 当前真正找到的底层问题

1. **位置本身真实有价值，不能只学副本数量。** D0在同副本数的位置交换上表现明显不同；强静态位置组合较好也不等于动态重新调整有收益。
2. **原始D训练/解码敏感度匹配不足。** 评分参数可更新，但完整矩阵未必按目标的局部位置变化；位置偏好被容量、覆盖竞争和其它位置的排序耦合影响。
3. **P31发现的T拒绝候选却纳入D信用的问题仍需系统修复。** 注意T可能通过依赖候选的执行概率间接影响结果，不能简单将拒绝候选梯度全置零当成无偏修正。
4. **高保真反事实样本昂贵、样本量不足。** 12次×4窗口的短训练不代表能够完成168/336/5040 GS训练收敛，评价差值仅亚毫秒级，必须与需求波动区分。
5. **现有正面结果不是最优部署证据。** 应有已知静态强基线和动态离线物理参考的净收益差距，并证明D在独立需求上逐渐缩小差距。

## E. 下一阶段正式算法方向（尚未验证）

- 建立**状态、完整布局、真实付费净收益**的监督价值网络Q(s,X)，真实同起点同请求标签只在训练阶段构造；在固定训练预算下验证与真实收益排序的Spearman相关及校准误差。若目标全局非线性，应加上阶段—节点及节点共享竞争的交互特征，而不是只拟合节点独立得分。
- 由学习的Q优化D的原始stage-node评分或提供动作梯度，但必须记录**提案评分 -> 解码后矩阵**的实际改变，防止价值函数只重视总副本数。原有D输出28×32任意合法矩阵，不设置每阶段数量硬上限。
- 先固定成熟S证明D不仅增删副本，也能在同密度情况下改善位置。再独立检验优质动态布局相对224静态的长期净收益，最后纳入T和D/S/T联合训练。
- 正式准入：双种子相同预算、较多独立需求、冻结完整168窗；Reward改善、E2E下降、部署位置真实贡献、截尾/严重尖峰受控。正式五种子5040 GS待前述通过后在本地执行。

## 复现实验

从 `P30_仿真环境与联合短训工程.zip` 解压，运行 `bash run.sh prepare && bash run.sh check && bash run.sh smoke`；将P32的5个Python源码放入解压根目录 `phase32/`，建空`__init__.py`。然后：

```bash
export PY="$(command -v python)"
export ENGINE="$PWD/runtime/engine"
bash phase28/local.sh -m phase32.position_credit --seed 20261113 --cases 986 987 --windows 8 --moves 12 --out ./runs/P32_seed13
bash phase28/local.sh -m phase32.position_credit --seed 20261117 --cases 986 987 --windows 8 --moves 12 --out ./runs/P32_seed17
bash phase28/local.sh -m phase32.position_train --seed 20261113 --steps 12 --train-windows 4 --eval-windows 8 --out ./runs/P32_train13
bash phase28/local.sh -m phase32.position_train --seed 20261117 --steps 12 --train-windows 4 --eval-windows 8 --out ./runs/P32_train17
bash phase28/local.sh -m phase32.margin_train --seed 20261113 --steps 12 --train-windows 4 --eval-windows 8 --out ./runs/P32_margin13
bash phase28/local.sh -m phase32.margin_train --seed 20261117 --steps 12 --train-windows 4 --eval-windows 8 --out ./runs/P32_margin17
```

原始记录包含每个方案每个真实窗口的Reward（未平滑）、E2E、持有费、切换费、截尾/丢弃、backlog及请求指纹。**冻结评价没有更新D/S/T，也没有从留出样本挑选最佳检查点。** 报告后的方向选择是探索性研究，不把这些重复观察的需求当成下一轮确认性独立测试。

## 备份与安全

原始P30和P31保持不变；P32分支单独创建，不直接修改冻结物理引擎。GitHub上传研究源码、配置、逐窗证据和报告，不上传模型权重或敏感缓存；本地独立ZIP可包含P30原始完整历史包，便于本地迁移，并在全新目录验证完整性。每次成功上传后读取远端记录核验。
'''
(ROOT/'P32_RESEARCH.md').write_text(content)
readme='''# P32 deployment location learning study

**Status: diagnostic only, not accepted as trained deployment optimizer.** Position matters even when all stage replica counts are held fixed; learning pilots are too short to prove convergence or optimality.

Base P30 fixed commit `2cd3d839dbb5a7d94055baac9603cc9f937fc282`; P31 branch head `ac6268f83f01b75888975f58da5b0c426ed3f411`. This P32 branch retains old materials. Under `research/P32`, code and raw evidence are research-only and do not replace the original P30 learner.

Read `P32_RESEARCH.md` for the full study, results, limitations and reproduction commands. Local full research ZIP includes `P30_仿真环境与联合短训工程.zip` (historic checkpoints); source-only GitHub branch does **not** contain historical weights. Restore the user's local original P30 archive to reproduce evaluations against mature frozen S336. Keep training H982/H983 separate from evaluation H994-H997; H986/H987 are diagnostic location comparisons. Holdout results already examined are exploratory, not untouched confirmatory tests for future algorithms.

All layout comparisons maintain original coverage and RAM/SSD feasibility. Count-preserving swaps are used *only* to isolate position effects; the deployed D decoder remains a one-shot unrestricted legal 28x32 matrix. Training-only positive-position targets are **not** accepted as the final deep-RL algorithm.
'''
(ROOT/'README.md').write_text(readme)
print('REPORT',len(content),'RAW',len(raws),'ANALYSIS',len(rows),'TRAIN',len(train),'EVAL',len(evals))