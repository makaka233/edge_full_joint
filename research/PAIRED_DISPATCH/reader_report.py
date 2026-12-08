"""Build the Chinese research brief from measured switch comparisons."""
import argparse
import base64
from html import escape
import json
from pathlib import Path
import pandas as pd


def read(file):
    return json.loads(file.read_text())


def table(names, rows):
    th=''.join(f'<th>{escape(str(x))}</th>' for x in names)
    data=''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)
    return f'<div class="table"><table><thead><tr>{th}</tr></thead><tbody>{data}</tbody></table></div>'


def figure(path,caption):
    payload=base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{payload}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'


def build(root, output):
    report=root/'report'
    early=pd.read_csv(report/'early_fixed.csv',dtype={'case':str})
    crossing=pd.read_csv(report/'common_thresholds.csv',dtype={'case':str})
    thermal=pd.read_csv(report/'temperature_path.csv',dtype={'case':str})
    exposure=pd.read_csv(report/'scheduler_exposure.csv')
    out=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>冷启动对前 32 GS 的影响</title>
<style>body{margin:0;background:#f4f4ef;color:#193037;font:16px/1.65 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1000px;margin:0 auto;background:white;padding:48px min(6vw,64px)}h1,h2{line-height:1.25;color:#173c47}h1{font-size:clamp(27px,4vw,40px);margin:.15em 0 .5em}h2{font-size:23px;margin:1.8em 0 .6em}p{margin:.65em 0 1em}figure{margin:1.2em 0}img{max-width:100%;height:auto}figcaption,small{font-size:13px;color:#50676b}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:7px 10px;border-bottom:1px solid #d8e1df;text-align:right;white-space:nowrap}th{background:#f0f5f3;color:#204d56}th:first-child,td:first-child{text-align:left}.lead{font-size:19px;color:#203e46}.foot{border-top:1px solid #cbd8d5;margin-top:2em;padding-top:1em}code{background:#eef2f1;padding:.1em .25em}@media print{body{background:white}main{padding:0;max-width:none}figure,table{break-inside:avoid}}</style><main>
<h1>冷启动对前 32 GS 的影响</h1><p class="lead">主方案使用带驻留任务数先验的冷启动。关闭开关会改变最初的派单行为。即使在整个评价期间保持相同温度，前 32 GS 学到的调度参数仍能明显改善同一批请求的时延和原始 Reward。</p>
<h2>同一组权重，降低温度能改善多少</h2><p>在两条历史需求上固定同种子的 32 GS 部署与时机策略。每次完整执行 168 个物理窗口，按请求计算惩罚时延，按窗口平均原始 Reward。第一步只替换评分参数，第二步保持已训练的评分参数，将评估温度从 0.5 降到 0。表中数字为两个模型种子等权平均。</p>''']
    groups=[]
    for case in ('923','924'):
        for metric,unit in (('mean_ms','时延（ms）'),('reward','原始 Reward')):
            r=thermal[(thermal['case']==case)&(thermal.metric==metric)].mean(numeric_only=True)
            share=100*r.temperature_change/(r.learned_greedy-r.initial)
            groups.append([case,unit,f'{r.initial:.3f}',f'{r.learned_fixed_temperature:.3f}',
                           f'{r.learned_greedy:.3f}',f'{share:.1f}%'])
    out.extend([table(['需求','指标','初始 S，温度 0.5','32 GS 的 S，温度 0.5','32 GS 的 S，温度 0','降温占此路径变化'],groups),
                figure(report/'temperature.png','相同部署和时机下，参数学习与退火的有序分解。'),
                '<p>两步的仿真场景、费用和请求分母已核对。表中比例依赖于先换权重、再改温度的顺序。训练标签来自短时物理干预，评分器也使用物理特征。这些参数收益只能归给这套学习过程，不能用来证明长期联合策略已收敛。</p>',
                '<h2>达到同一性能水平需要多少训练窗</h2><p>用历史需求 923 和 924 的前 16 窗另做密集测量。每个检查点冻结参数，执行相同请求并保留 8 秒结算尾段。以零训练物理规则 cap10.5 在相同轨迹上的惩罚时延为参照。表中记录首次进入参照值的 5% 以内，且到 32 GS 的所有后续测点都停留在该范围内的 GS。测点间隔为 8 GS，2% 结果用于检查阈值敏感性。</p>'])
    rows=[]
    val=lambda v:'未达到' if pd.isna(v) else str(int(v))
    for _,r in crossing.sort_values(['case','seed','arm']).iterrows():
        rows.append([r['case'],str(r.seed)[-2:],'开' if r.arm=='cold' else '关',f'{r.mean_ms_at_0:,.2f}',
                     f'{r.mean_ms_at_32:.2f}',f'{r.reference_ms:.2f}',val(r.first_stays_within_5pct),
                     val(r.first_stays_within_2pct)])
    order=crossing.pivot(index=['case','seed'],columns='arm',values='first_stays_within_5pct')
    comparable=order.dropna()
    first=int((comparable.cold<comparable.off).sum())
    same=int((comparable.cold==comparable.off).sum())
    later=int((comparable.cold>comparable.off).sum())
    compare_text=(f'<p>有 {len(comparable)} 组配对的两臂都达到了 5% 阈值。开启组较早达到的有 {first} 组，'
                  f'同一个测点达到的有 {same} 组，较晚达到的有 {later} 组。'
                  '这里的时间指首次观察到达标的检查点，精度为 8 GS。</p>')
    out.extend([table(['需求','种子','冷启动','起点（ms）','32 GS（ms）','物理参照（ms）','5% 阈值（GS）','2% 阈值（GS）'],rows),
                compare_text,
                figure(report/'cold-onset.png','相同的 16 个窗口用于各个早期检查点。上排对称对数刻度保留严重拥塞，下排放大 8–32 GS。'),
                '<h2>冷启动在什么时候退出</h2><p>打开时，S 的两个输出头初值为零，首批派单在可行主机间按 1/(1+驻留任务数) 抽样。随着标签和优化步数累积，温度从 0.5 下降，归零后冻住权重的策略选择预测代价最低的主机。关闭时使用随机初始化的非零打分头和零启动温度。两臂均保留原有训练探索、独立物理标签和 D/S 的前置训练。</p>'])
    rr=[]
    for _,r in exposure[exposure.arm=='cold'].sort_values(['seed','gs']).iterrows():
        rr.append([str(r.seed)[-2:],int(r.gs),f'{r.temperature:.4f}',int(r.labels),int(r.s_updates)])
    out.append(table(['种子','GS','实际温度','累计干预标签组','累计 S 更新'],rr))
    out.append('<h2>32 GS 的结果能否在新需求上复现</h2><p>在两条新需求上完整运行 168 个物理窗口。每条需求的两个模型种子均使用同一批请求。下表记录同种子两种设置的 32 GS 端点。</p>')
    rows=[]
    for case in ('925','926'):
        for seed in (20261113,20261117):
            file=f'native_{seed}_32_{case}/summary.json'
            cold=read(root/'frozen'/file)
            off=read(root/'no_cold'/'frozen'/file)
            assert all(cold[k]==off[k] for k in ('requests','trace','external'))
            rows.append([case,str(seed)[-2:],f'{cold["requests"]:,}',
                         f'{cold["reward"]:.4f}',f'{off["reward"]:.4f}',
                         f'{cold["mean_ms"]:.2f}',f'{off["mean_ms"]:.2f}',
                         f'{off["mean_ms"]-cold["mean_ms"]:+.2f}'])
    out.append(table(['需求','种子','请求数','开启 Reward','关闭 Reward','开启（ms）','关闭（ms）','关闭减开启（ms）'],rows))
    out.append('<h2>训练中的初始拥塞</h2><p>本轮复跑的 13 号种子，关闭开关后首段 8 个训练窗的平均原始 Reward 为 −186.88，下一段为 −5.18。启用时两段分别为 −4.86 和 −4.67。17 号种子关闭时两段为 −3.97 和 −4.50。此前项目五种子归档中，关闭时前 32 GS 共出现 15 个严重窗、4,334 个截止截尾请求，开启时均为 0。严重窗采用项目既有阈值 Reward ≤ −20。上述训练现场的需求会变化，速度判断采用前面的固定请求回放。</p>')
    out.append('<details><summary><strong>补充实验：固定探索温度，只用完整轨迹的原始 Reward 学习</strong></summary><p>这项试验将部署固定在同一合法布局，全程保留 0.5 的温度，使用成对策略扰动和 8 窗实际回报更新 S 的 14 个线性系数。每种子更新 8 次，共 64 个主训练窗，另执行 256 个配对分支窗。四组在 32→64 GS 都继续改善。前 32 GS 占各自 0→64 GS 回报改善的 46.8%–72.2%。0→64 GS 的惩罚时延下降 26.3–29.8 ms。温度、监督来源、布局和更新次数同时有区别，这项试验说明完整回报中存在学习信号，无法单独估计冷启动开关的作用。</p>')
    out.append(figure(root/'cold_search'/'cold_search_curve.png','独立固定布局机制试验。每个点来自 168 窗的冻结回放。'))
    out.append('</details>')
    out.append('<h2>复现与适用范围</h2><p>新开的 direct-matrix 训练默认启用 <code>cold-outcome-ranker</code>。明确指定 <code>--scheduler outcome-ranker</code> 可重现关闭对照。续训沿用已保存的调度器配置。两个训练种子、两条主要盲测需求和两条已见诊断需求只能支持本研究设置内的结论。正式五种子长训由研究者启动。</p><p class="foot">训练预算按真实主训练窗口统计。密集回放中，两臂的 0 和 32 GS 端点均与独立联合流程的六个网络指纹和更新计数一致。完整窗口轨迹、请求摘要、源代码和重复测量记录见随附数据包。</p></main></html>')
    output.write_text('\n'.join(out),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    build(a.root,a.output)
