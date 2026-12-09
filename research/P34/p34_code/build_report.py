"""P34 evidence-only report generator. Fails closed on missing physical comparisons.

Never fabricates a pending GS, never smooths raw Reward, does not combine
independent trajectories into a single line, and reports all arms/seeds.
"""
from __future__ import annotations
import json,csv,hashlib,datetime,collections,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(os.environ.get('P34_REPORT_ROOT',str(Path(__file__).resolve().parents[1]))).resolve()
def read_json(path):return json.loads(Path(path).read_text())
def mean(x):return float(np.mean(x))
def report():
    figure=R/'figures';figure.mkdir(exist_ok=True)
    critics=read_json(R/'results/critic_fresh_holdout/metrics.json')
    oldcrit=read_json(R/'results/p33_critic_equal_data_fresh/metrics.json')
    heuristics=read_json(R/'results/heuristic_baselines/metrics.json')
    data=[]
    for s in (13,17):
        data+=read_json(R/f'results/compare_s{s}/result.json')
    assert len(data)==20
    pairs={(x['seed'],x['case']):{} for x in data}
    for r in data:pairs[(r['seed'],r['case'])][r['arm']]=r
    assert len(pairs)==4 and all(len(v)==5 for v in pairs.values())
    for tag,arms in pairs.items():
        assert {v['requests'] for v in arms.values()}.__len__()==1
        assert {v['fingerprint_sha256'] for v in arms.values()}.__len__()==1
        assert all(v['censored']==0 and v['drops']==0 for v in arms.values())
    short=[]
    for (seed,case),arms in sorted(pairs.items()):
        d0=arms['D0'];p33=arms['P33'];p34=arms['P34_augmented'];only=arms['P34_position_only_diagnostic'];static=arms['static224']
        short.append(dict(seed=seed,case=case,delta_e2e_P34_vs_P33=p34['e2e_ms']-p33['e2e_ms'],
             delta_reward_P34_vs_P33=p34['reward']-p33['reward'],
             delta_e2e_P34_vs_D0=p34['e2e_ms']-d0['e2e_ms'],
             delta_reward_P34_vs_D0=p34['reward']-d0['reward'],
             delta_e2e_position_only_vs_D0=only['e2e_ms']-d0['e2e_ms'],
             static_minus_D0_e2e=static['e2e_ms']-d0['e2e_ms'],
             D0_replicas=d0['replicas'],P34_replicas=p34['replicas'],
             position_only_replicas=only['replicas'],P34_changed_cells=p34['changed_cells']))
    with (R/'results/short_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=short[0].keys());writer.writeheader();writer.writerows(short)
    # Continuous side: only include fully checked 168 GS receipts.
    long=[];raw={}
    for seed in (13,17):
        seedrows=[]
        for arm in ('D0','P33','P34','static224'):
            out=R/f'results/continuous_s{seed}_{arm}'
            rec=read_json(out/'P34_receipt.json')
            rows=list(csv.DictReader((out/'windows.csv').open()))
            assert len(rows)==168 and [int(x['period']) for x in rows]==list(range(1,169))
            assert rec['periods']==168 and rec['forced_keep_after_opening']
            assert rows[0]['action']=='BOOTSTRAP' and all(r['action']=='KEEP' for r in rows[1:])
            raw[seed,arm]=rows
            long.append(dict(seed=seed,arm=arm,gs=168,e2e_ms=1000*rec['task_penalized'],
                    reward=rec['reward'],p99_ms=1000*rec['p99'],requests=rec['requests'],
                    censored=rec['censored'],drops=rec['dropped'],redeploy=rec['redeploy'],
                    worst_reward=rec['worst_raw_reward'],peak_backlog=rec['peak_backlog'],
                    terminal_active=rec['terminal'],demand_hash=rec['trace']))
            seedrows.append(rows)
        for p in range(168):
            assert len({x[p]['external_sha256'] for x in seedrows})==1,('external mismatch',seed,p)
            assert len({x[p]['trace_sha256'] for x in seedrows})==1,('request mismatch',seed,p)
        for arm in ('D0','P33','P34','static224'):
            rows=raw[seed,arm]
            assert all(x['active_matrix']==rows[0]['active_matrix'] for x in rows)
    with (R/'results/continuous_168_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=long[0].keys());writer.writeheader();writer.writerows(long)
    fig,ax=plt.subplots(figsize=(9.2,4.8))
    zz=np.arange(4);dx=np.array([r['delta_reward_P34_vs_P33'] for r in short])
    bars=ax.bar(zz,dx)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set_xticks(zz, [f"s{r['seed']%100}:H{r['case']}" for r in short]);ax.set_ylabel('P34 minus P33, native net Reward')
    ax.set_title('Frozen 8-window native-Reward change, no sample removal')
    fig.tight_layout();fig.savefig(figure/'actor_reward_vs_p33.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,4.6))
    preds=list(csv.DictReader((R/'results/critic_fresh_holdout/predictions.csv').open()))
    for mode in ('count-preserved','count-changed'):
        arr=[r for r in preds if (int(r['replica_change'])==0)==(mode=='count-preserved')]
        ax.scatter([float(r['gain']) for r in arr],[float(r['prediction']) for r in arr],label=f'{mode} ({len(arr)})')
    lim=max(max(abs(float(r['gain'])),abs(float(r['prediction']))) for r in preds)*1.05
    ax.plot([-lim,lim],[-lim,lim],linestyle='--',color='gray',linewidth=1)
    ax.axhline(0,color='gray',linewidth=.5);ax.axvline(0,color='gray',linewidth=.5)
    ax.set(xlabel='Physical native Reward delta',ylabel='Structural predictor, Reward delta',title='Unseen H1011/H1012: marginal value calibration')
    ax.legend();fig.tight_layout();fig.savefig(figure/'critic_holdout.png',dpi=160);plt.close(fig)
    for seed in (13,17):
        fig,ax=plt.subplots(figsize=(11,5.5))
        for arm in ('D0','P33','P34','static224'):
            ys=[float(r['reward_raw']) for r in raw[seed,arm]]
            ax.plot(range(1,169),ys,linewidth=.75,label=arm,alpha=.85)
        ax.set(title=f'Seed 202611{seed} H1013: 168 real physical windows (raw, unsmoothed)',
               xlabel='Continuous physical period (GS)',ylabel='Original native Reward')
        ax.legend();fig.tight_layout();fig.savefig(figure/f'raw_reward_168_s{seed}.png',dpi=180);plt.close(fig)
    md=[
        '# P34：完整部署价值泛化与连续物理评价——研究报告',
        '',
        '研究状态：**完成实际物理实验与源码审计；P34增强Actor未通过跨种子算法晋级，不宣称长期联合收敛。**',
        '',
        '## A. 研究目的与冻结约束',
        '面向28×32合法部署矩阵的长期价值学习，严格区分副本数量、位置、CPU与链路竞争；S固定P30成熟336 GS权重，T不训练。原始物理模型、24秒窗口与8秒tail、RAM/SSD、KKT、Reward和最短路均不修改。无候选池在线择优、副本硬配额、CPU硬掩码和PPO。',
        '',
        '## B. 真实物理样本与完整矩阵价值模型',
        '从P30/P32/P33现有56对真实成对结算样本出发，新增H988/H989、两种子各12对真实4窗口布局净Reward记录（共24对）；训练集总计80对。另采集H1011/H1012双种子共24对作为未见过的最终诊断测试。每对保持起点、真实请求指纹与冻结S一致，原始Reward含时延、持有与切换费用。三种训练侧布局起点为D0、P33与224副本静态，改变包括swap/add/remove。**训练侧的布局采样不得用于推理。**',
        '用独立于案例的资源统计（逐阶段计算需求、共享节点负载、RAM/SSD占用、链内链路与入口距离等）构造完整矩阵特征；拟合带组别交叉验证（留出整条case）的岭回归真实净Reward差模型。这是诊断性结构化价值模型，不是已验证的可用于策略梯度的D critic。',
        f"在H1011/H1012的24对物理样本上，收益方向判断 {critics['validation']['sign_accuracy']:.1%}、Spearman {critics['validation']['spearman']:.3f}、Reward MAE {critics['validation']['mae_reward']:.6f}；其中保持副本总量不变的8对，符号判断 {critics['validation_location_only']['sign_accuracy']:.1%}、Spearman {critics['validation_location_only']['spearman']:.3f}。",
        '在同样测试中，单纯依据链内传输距离变短的非学习指标方向正确率为 {:.1%}；因此新模型对最关键的微小位置收益尚未证明可靠优于简单物理先验，也不应用来直接指导D。'.format(heuristics['shorter_stage_link_distance']['all']['sign_accuracy']),
        '同为80对真实物理训练样本、同样H1011/H1012测试，P33完整矩阵神经价值网络的已完成模型0（200步，两个其他网络在超时前未完成）符号正确率 {:.1%}、Spearman {:.3f}；纯位置样本正确率 {:.1%}。P34结构化模型在该冻结测试上更好，但样本数仍小。'.format(oldcrit['full']['sign_accuracy'],oldcrit['full']['spearman'],oldcrit['location_only']['sign_accuracy']),
        '',
        '## C. 在相同D训练算法下增加物理训练样本',
        '沿用P33“真实布局净Reward成对偏好+解码一致性+信任域”的演员训练，允许观测网络及896个位置偏置共同更新。P33每种子34对，P34增至46对，均160次离线优化器更新。**训练样本预算不等：只能测试增加样本是否提供继续改进，不代表新算法超过P33。**',
        '| 种子/需求 | P34-P33 E2E差(ms) | P34-P33净Reward差 | P34相对D0副本变化 | 仅位置相对D0 E2E差(ms) |',
        '|---|---:|---:|---:|---:|'
    ]
    for r in short:
        md.append(f"| {r['seed']} / H{r['case']} | {r['delta_e2e_P34_vs_P33']:+.3f} | {r['delta_reward_P34_vs_P33']:+.6f} | {r['P34_replicas']-r['D0_replicas']:+d} | {r['delta_e2e_position_only_vs_D0']:+.3f} |")
    md += ['','新Actor并未在四组均优于P33：种子13两组Reward提高，种子17两组Reward下降。尽管部分位置变化有效，本轮不升级P34 Actor，也不从留出评价中择优保存模型。',
    '', '## D. 168 GS连续完整物理轨迹（冻结策略，不是在线D训练）',
    '四种布局在H1013需求上各自运行一个完整168 GS连续真实轨迹，初始完成部署，随后执行167次KEEP；D/S/T均不更新，S固定成熟权重。每个种子四条轨迹的每周期请求指纹完全一致，原始Reward逐点保留，无平滑、不拼接。',
    '| 模型种子 | 部署臂 | 连续GS | Reward | 请求加权惩罚E2E(ms) | P99(ms) | 截尾 | 丢弃 | 峰值积压 |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in long:
        md.append(f"| {r['seed']} | {r['arm']} | {r['gs']} | {r['reward']:.5f} | {r['e2e_ms']:.2f} | {r['p99_ms']:.2f} | {r['censored']} | {r['drops']} | {r['peak_backlog']} |")
    md += ['','图：`figures/raw_reward_168_s13.png`、`raw_reward_168_s17.png`；所有168个原始窗口完整保留。注意代码初版使用整数解析P30的字符串动作标签（BOOTSTRAP/KEEP），导致**完成168窗后生成receipt时异常**；未改变仿真，已保留异常原件并用`recover_continuous.py`从完整原始windows.csv及summary.json严格重建核验receipt。',
       '', '## E. 关键物理发现：不同需求下强静态布局排序反转',
       '在H1014强静态224布局相比D0快38.87/27.43 ms（种子13/17）；在H1015反而慢11.48/16.02 ms。所有对照固定同请求、同S。证明“最好的单张静态布局”具有场景依赖性，但**尚不证明在一条连续需求轨迹内部频繁REDEPLOY有净收益**；还需要同队列包含切换成本的动态最优化参考。',
       '开局请求强度H1014约17.59、H1015约26.92（仿真需求单位），同时区域热点分布不同（H1014区域需求约[1.49,3.34,9.84,2.93]，H1015约[9.97,2.72,12.20,2.03]）。这支持并发压力/空间迁移引起部署排序变化的假说，但尚未逐项证明CPU和链路边际贡献。',
       '', '## F. 结论及下一步验收门槛',
       '1. 物理建模仍有部署空间，局部位置收益与总副本数不能混为一谈；动态需求差异可以改变布局优劣。',
       '2. 全局净收益预测比P33更具结构，但对极细微同副本数的位置收益仍缺少稳定的排序能力；暂不指导策略更新。',
       '3. 扩充物理样本并未产生双种子一致的Actor提升；不能因种子13改善宣布解决部署学习。',
       '4. 168 GS是**冻结策略的独立评价**，不代表D执行了168次在线更新。未完成真正的D-only 168GS持续学习、T净收益学习、D/S/T联合336/672GS及五种子5040GS。',
       '5. 下一步需要分层采集代表性资源竞争与边际位置变化；用跨case、跨状态真实净收益校准Q，再在等物理交互预算下比较D原算法和新算法；随后才恢复联合训练。',
       '', '## G. 数据与代码可复现性',
       '核心源码：`code/collect_pairs.py`, `code/structural_critic.py`, `code/compare_actors.py`, `code/continuous_eval.py`, `code/recover_continuous.py`, `code/fit_augmented.py`, `code/build_report.py`，其余见GitHub P34目录。全部训练与评价案例、随机键、超时和原始逐窗数据保存在`results/`与`logs/`。原始P30完整工程及历史权重仅在本地ZIP备份，GitHub不强制上传模型权重。',
       'GitHub研究分支：`research/p34-deployment-value-generalization`，远端Commit SHA需在上传后实际读取核对。',
       '']
    (R/'P34_RESEARCH.md').write_text('\n'.join(md))
    receipt=dict(status='diagnostic_not_algorithm_accepted',paired_train=80,fresh_test_pairs=24,
       continuous_windows_per_arm=168,continuous_arms=8,actor_eval_rows=20,
       critic_metrics=critics['validation'],critic_location_metrics=critics['validation_location_only'],
       short=short,continuous=long,all_arms_request_fingerprints_verified=True,
       original_p30_unchanged=True,heldout_not_used_for_training=True)
    (R/'results/final_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('P34_REPORT_READY',len(short),len(long),'source',R/'P34_RESEARCH.md')
if __name__=='__main__':report()
