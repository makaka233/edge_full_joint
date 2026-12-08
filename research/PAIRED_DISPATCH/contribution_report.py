"""Summarize measured placement, dispatch, timing and workload effects."""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
import numpy as np
import pandas as pd
from .reader_report import table,figure
from .placement_report import placement_section


def fig_attribution(sh,output):
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fontManager.addfont(font)
    plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    colors=('#426c88','#c06e37','#647b5e')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6))
    entries=sh[sh.metric=='reward']
    for ax,phase,title in zip(axes,('0-32','32-704'),('0 → 32 GS','32 → 704 GS')):
        data=entries[entries.phase==phase]
        for index,(col,name,color) in enumerate(zip(('D_Shapley','S_Shapley','T_Shapley'),
                                                    ('部署 D','调度 S','时机 T'),colors)):
            center=np.array([0.,1.])+(index-1)*.23
            vals=[data.loc[data['case']==k,col].mean() for k in (923,924)]
            ax.bar(center,vals,width=.20,color=color,label=name,alpha=.92)
            for i,case in enumerate((923,924)):
                a=data.loc[data['case']==case,col].values
                ax.scatter(center[i]+np.array([-.029,.029]),a,s=13,color='#273740',zorder=3)
        ax.axhline(0,lw=.9,color='#222')
        ax.grid(axis='y',alpha=.16)
        ax.set_xticks([0,1],['固定需求 923','固定需求 924'])
        ax.set_title(title,loc='left',weight='bold')
        ax.set_ylabel('平均原始 Reward 增量')
        ax.margins(y=.13)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('同一批请求上，每个模块带来的改进',x=.075,ha='left',fontsize=16,weight='bold')
    fig.text(.075,.88,'柱为两个种子的均值，点为每个种子的结果。左右纵轴分别标度。',fontsize=10)
    fig.tight_layout(rect=(0,.10,1,.845),w_pad=2.)
    fig.savefig(output/'contributions.png',dpi=170)
    plt.close(fig)


def fig_environment(root,output):
    frozen=pd.read_csv(root/'variation_seen/frozen_windows.csv')
    sim=pd.read_csv(root/'training_reference/matched_T_training_and_rule.csv')
    fig,axes=plt.subplots(2,1,figsize=(10.25,6.8))
    ax=axes[0]
    for policy,name,color,width in (('cap10.5','冻结物理规则','#c06e37',1.8),('20261113/32','冻结 32 GS','#6e9295',1.0),
                                     ('20261113/704','冻结 704 GS','#264b75',1.0)):
        rows=frozen[(frozen['case']==923)&(frozen.policy==policy)]
        ax.plot(rows.period,rows.reward_raw,label=name,color=color,lw=width)
    ax.set_title('固定需求 923 · 各策略全程冻结',loc='left')
    ax=axes[1]
    g=sim[(sim.seed==20261113)&(sim.cycle==1)]
    ax.plot(g.period,g.rule_reward,color='#c06e37',lw=1.8,label='相同请求的冻结物理规则')
    ax.plot(g.period,g.training_reward,color='#264b75',lw=1.1,label='实际持续训练中的策略')
    ax.set_title('第二条连续 T 训练轨迹 · 两条曲线使用相同外生请求',loc='left')
    for ax in axes:
        ax.set_xlim(1,168)
        ax.set_ylabel('逐窗原始 Reward')
        ax.set_xlabel('原仿真轨迹的窗口')
        ax.grid(axis='y',alpha=.17)
        ax.legend(loc='best',frameon=False,ncol=3,fontsize=9)
    fig.suptitle('策略冻结后仍然出现的 Reward 波动',x=.08,ha='left',fontsize=16,weight='bold')
    fig.text(.08,.915,'显示种子 20261113 的真实窗口，无平滑。上下两幅的需求与运行方式不同。',fontsize=10)
    fig.tight_layout(rect=(.005,.005,1,.88),h_pad=1.2)
    fig.savefig(output/'environment.png',dpi=165)
    plt.close(fig)


def paired_curve(root,output):
    data=[]
    for case in ('923','924','925','926'):
        reference=pd.read_csv(root/'frozen'/f'cap10.5_20261113_0_{case}'/'windows.csv')
        for seed in (20261113,20261117):
            for gs in (0,32,64,176,368,704):
                w=pd.read_csv(root/'frozen'/f'native_{seed}_{gs}_{case}'/'windows.csv')
                assert w[['external_sha256','trace_sha256','requests']].equals(reference[['external_sha256','trace_sha256','requests']])
                gain=w.reward_raw-reference.reward_raw
                data.append(dict(case=case,seed=seed,gs=gs,n=len(w),native_raw=w.reward_raw.mean(),rule_raw=reference.reward_raw.mean(),
                    paired_reward_gain=gain.mean(),paired_gain_sd=gain.std(),windows_won=(gain>0).sum()))
    frame=pd.DataFrame(data)
    frame.to_csv(output/'checkpoint_advantage.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(9.6,5.9),sharex=True,sharey=True)
    for ax,case in zip(axes.flat,('923','924','925','926')):
        for seed,color,style,marker in ((20261113,'#23627c','-','o'),(20261117,'#b06536','--','s')):
            g=frame[(frame['case']==case)&(frame.seed==seed)&(frame.gs>=32)]
            ax.plot(g.gs,g.paired_reward_gain,style,marker=marker,color=color,lw=1.8,ms=4,label='种子 '+str(seed)[-2:])
        ax.axhline(0,color='#354643',ls=':',label='与规则持平')
        ax.set_title('需求 '+case,loc='left',fontsize=12)
        ax.grid(axis='y',alpha=.2)
        ax.set_xticks([32,176,368,704])
    for ax in axes[:,0]:ax.set_ylabel('原始 Reward 同窗均值差')
    for ax in axes[-1]:ax.set_xlabel('训练窗口（GS）')
    fig.suptitle('前 32 GS 之后，同一需求上是否继续优于固定规则',x=.08,ha='left',fontsize=15,weight='bold')
    fig.text(.08,.90,'每点由同一需求的 168 个配对窗口计算，正值表示优于规则。数据表同时保留 0 GS。',fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.86))
    fig.savefig(output/'paired_learning_curve.png',dpi=160)
    plt.close(fig)


def make(root,output):
    output.mkdir(parents=True,exist_ok=True)
    sh=pd.read_csv(root/'ds_attribution/shapley.csv')
    sh['T_Shapley']=sh['conditional_T_increment']
    assert (sh.loc[sh.phase=='0-32','T_Shapley']==0.).all()
    full=pd.read_csv(root/'joint_factorial/three_factor_shapley.csv').rename(columns={
        'D':'D_Shapley','S':'S_Shapley','T':'T_Shapley','total':'actual_total'})
    full['phase']='32-704'
    sh=pd.concat([sh[sh.phase=='0-32'],full],ignore_index=True)
    m=sh.groupby(['phase','case','metric'])[['D_Shapley','S_Shapley','T_Shapley','actual_total']].mean()
    m.to_csv(output/'contribution_means.csv')
    phys=pd.read_csv(root/'rule_factorial/factorial.csv').groupby(['case','metric']).mean(numeric_only=True)
    fixed=pd.read_csv(root/'variation/case_components.csv').set_index('case')
    stats=pd.read_csv(root/'variation/policy_stats.csv')
    train=pd.read_csv(root/'environment_floor/training_phase_statistics.csv')
    reference=pd.read_csv(root/'training_reference/phase_statistics.csv')
    for name in ('reward','mean_ms'):
        for phase in ('0-32','32-704'):
            for case in (923,924):
                r=m.loc[phase,case,name]
                assert abs(r.D_Shapley+r.S_Shapley+r.T_Shapley-r.actual_total)<1e-7
    fig_attribution(sh,output)
    fig_environment(root,output)
    paired_curve(root,output)
    rcols=('D_Shapley','S_Shapley','T_Shapley','actual_total')
    def comp(phase,case,col):
        a=m.loc[(phase,case,'reward'),col]; b=-m.loc[(phase,case,'mean_ms'),col]
        return f'{a:+.4f} / {b:+.2f}'
    intro='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>部署、调度与环境波动的实测结果</title><style>
body{margin:0;background:#f5f5f1;color:#1a333b;font:16px/1.66 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1010px;margin:auto;background:white;padding:40px min(5.5vw,62px)}h1,h2{line-height:1.3;color:#163c48}h1{font-size:clamp(25px,4vw,38px);margin:.2em 0}h2{font-size:23px;margin:1.7em 0 .45em}p{margin:.6em 0 1em}.lead{font-size:19px}figure{margin:1.1em 0}img{max-width:100%}figcaption,small{font-size:13px;color:#4e676c}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:7px 10px;border-bottom:1px solid #d2deda;text-align:right;white-space:nowrap}th{background:#edf4f1}th:first-child,td:first-child{text-align:left}details{margin:1em 0}summary{cursor:pointer;font-weight:650}@media print{body{background:white}main{padding:0}figure,table{break-inside:avoid}}</style><main>'''
    o=[intro,'<h1>部署、调度与环境波动的实测结果</h1><p class="lead">采用当前保留冷启动的原生 D/S/T 流程。相对原生起点，前 32 GS 的大部分收益来自调度。固定同一个强调度器，可以直接看到学习部署在原始费用和真实请求上能改善多少。四条需求里，强静态布局已经给超过 99% 的请求提供了无争用最快路径。聚集的 CPU 工作量则能让某些布局在任何调度器下必然过载。两组对照分别量出当前工作点的边际收益，以及真正受部署限制时的效果。</p>',
       '<h2>把部署、调度和时机分别换回早期权重</h2><p>两个模型种子分别执行同样的 168 个窗口。0 和 32 GS 的 T 冻结决策函数相同，前段只需交叉组合两套 D 和 S。这里的 S 检查点同时包含学习参数和冷启动温度退火，归入 S 的收益包含两者。32→704 GS 则为每组种子、需求完整运行 D/S/T 三者早期或晚期权重的八种组合，每项贡献取六种替换顺序的边际增益均值（Shapley 值），三项之和等于系统实际变化。</p><p>表中每格依次给出原始 Reward 增量和节约的惩罚时延（ms），两个指标均以正数表示改善。每条需求对两个种子等权平均。</p>',
       table(['训练区间','固定需求','部署 D','调度 S','时机 T','总变化'],[[p,k,*[comp(p,k,c) for c in rcols]] for p in ('0-32','32-704') for k in (923,924)]),
       figure(output/'contributions.png','同一需求、相同评估时钟。逐种子结果和交互项保存在数据包中。'),
       '<p>在四条调查需求、两个种子的 0 和 32 GS 冻结回放中，政策都在第一个窗口安装部署，之后每个窗口都 KEEP。0→32 GS 的第一张部署矩阵平均改变了 130.6 个位置（全矩阵 896 个位置）。到 704 GS，这 8 条轨迹共执行了 146 次后续布局变更。参数变化确实传递到了实际执行的动作。</p>',
       '<h2>与零训练物理规则比较</h2><p>在 923、924 上固定实际都在执行的时机动作，即第一窗安装、随后一直保持。分别使用 32 GS 的实际部署矩阵或物理规则的布局、32 GS 的调度器或单位权重物理调度。四组使用完全相同的请求；单独替换调度时，两臂实际部署和费用相同。</p>']
    order=('physical','learned_D_only','learned_S_only','learned_both')
    o.append(table(['需求','指标','物理部署+物理调度','学习部署+物理调度','物理部署+学习调度','学习部署+学习调度'],
                   [[k,'原始 Reward' if n=='reward' else '时延（ms）',*[f'{phys.loc[(k,n),c]:.3f}' for c in order]] for k in (923,924) for n in ('reward','mean_ms')]))
    o+=placement_section(root,output)
    o+=['<h2>冻结策略也会出现怎样的波动</h2><p>对每条需求，比较两个种子的 32、368、704 GS 权重和一套零训练固定规则，共七套冻结政策。完全相同的 32 GS 文件在 923 上又单独执行了一次，168 个窗口的 CSV 字节完全一致。相同外生请求下，各政策仍可形成不同积压，七条时间曲线中共有的变化因而不等同于纯外生因果作用。</p>']
    r=[]
    for k in (923,924,925,926):
        f=fixed.loc[k]
        rule=stats[(stats['case']==k)&(stats.policy=='cap10.5')].iloc[0]
        r.append([k,f'{rule.sd:.4f}',f'{rule.peak_to_peak:.4f}',f'{f.shared_fraction_total:.2%}',f'{f.shared_corr_independent_ceiling:.4f}',
                  int(f.windows_with_different_backlog_in)])
    o.append(table(['需求','固定规则 Reward 标准差','固定规则极差','七策略共享时间方差占比','共享变化与独立物理上界相关','不同入窗积压的窗数'],r))
    o.append('<p>还有一个与策略随机性无关的检验。比较相邻窗口，把后一个窗口的所有请求都允许走无争用最快路径，并只收乐观的最低费用。在 923 和 924 上，各有 10 对相邻窗口，即使取这个乐观上界，也低于前一个窗口的固定规则实得 Reward。只要按当前请求和费用定义原始 Reward，连续逐窗上升就会在这些位置失效。</p>')
    contrasts=pd.read_csv(root/'variation/paired_contrasts.csv')
    late=contrasts[(contrasts.from_policy.str.endswith('/368'))&(contrasts.to_policy.str.endswith('/704'))].copy()
    late=late[late.from_policy.str.slice(0,8)==late.to_policy.str.slice(0,8)]
    late_rows=[[int(r['case']),r.from_policy[6:8],f'{r.mean_paired_reward_gain:+.5f}',f'{r.mean_gain_over_shared_time_sd:.3f}'] for _,r in late.iterrows()]
    o.append(table(['需求','种子','同窗 368→704 GS 平均 Reward 增量','增量 / 共享时间标准差'],late_rows))
    o.append(figure(output/'environment.png','逐窗 Reward 波形。固定规则和学习策略使用相同的请求，所有指标沿用原生结算。'))
    o+=['<h2>直接检验训练现场的波动</h2><p>从原始请求独立重建无线接入等待，再允许每个请求使用无竞争的最快服务链，保留原有截止惩罚约定。这给出一个与 D/S/T 无关的逐窗乐观时延下界。两种子 33→704 GS 共 1,344 行训练结算逐窗通过请求指纹核验。表中从实际原始 Reward 扣除这部分已知外生成本后，统计剩余波动。剩余包含资源竞争、局部决策、费用以及下界与可行物理最优的距离。</p>']
    r=[]
    for phase in ('DS','T'):
        for _,g in train[(train.stage=='369–704')&(train.phase==phase)].iterrows():
            r.append([phase,str(g.seed)[-2:],int(g.windows),f'{g.raw_sd:.4f}',f'{g.residual_sd:.4f}',
                      f'{g.fixed_coefficient_variance_reduction:.1%}',f'{g.correlation_with_exogenous_component:.3f}'])
    o.append(table(['后期阶段','种子','训练窗口','原始 Reward 标准差','扣除外生成本后标准差','方差减少','原始 Reward 与外生成分相关'],r))
    o.append('<p>再在两条真实 T 训练请求流上执行一套可行、零训练、从不更换部署的物理策略。以下差值按同一窗口直接相减，包含原生训练探索造成的运行差异。时延按请求加权，费用取整条 168 窗的总额。</p>')
    r=[]
    for _,g in reference.iterrows():
        r.append([int(g.cycle)+1,str(int(g.seed))[-2:],f'{g.corr_training_rule:.3f}',f'{g.matched_difference_mean:+.4f}',
                  f'{g.training_minus_rule_ms:+.2f}',f'{g.fee_training_minus_rule:+.3f}',f'{g.matched_difference_sd:.4f}'])
    o.append(table(['训练轨迹','种子','训练/规则同窗相关','平均 Reward（训练减规则）','时延差（ms）','总费用差','同窗 Reward 差的标准差'],r))
    o.append('<p>在第二条 168 窗 T 轨迹里，两种子相对于同请求规则的平均 Reward 分别低 0.0408、0.0269。对应时延差为多 0.30 ms、少 1.09 ms，费用分别多 5.72、5.36。固定规则已能复现绝大多数波形；相同需求下，联合训练策略还有清楚可度量的费用差距。</p>')
    o+=['<h2>如何评价训练进展</h2><p>使用同一套固定需求，在每个检查点报告逐种子原始 Reward，并同时报告该策略与固定可行规则的同窗均值差。持续训练的逐窗 Reward 则按 D/S 回合和连续 T 阶段分开保留。这样能看到绝对服务质量、与可行替代方案的差距，以及超出共同环境波动的进步。两条诊断需求用于机制验证，正式泛化结论仍需独立需求和更多种子。第五阶段正式长训保留给研究者。</p></main></html>']
    o[-1]=o[-1].replace('</main></html>','')
    o.append(figure(output/'paired_learning_curve.png','正值代表在相同请求上取得比固定规则更高的原始 Reward。'))
    pilot=json.loads((root/'report/pilot_decisions.json').read_text())
    o.append('<details><summary>冷启动与队列调度的小规模对照</summary><p>在两条独立需求、两个模型种子的四组 704 GS 对比中，以下两种改法都未达到预设的晋级条件。原生主方案已保留冷启动。</p>')
    o.append(table(['方案','同预算同时胜过原生时延和 Reward','368→704 两指标都改善','安全指标持平或更好'],
                   [[{'paired':'用持续队列训练调度','no_cold':'关闭调度冷启动'}[g['arm']],f"{g['outperforms_original']} / 4",
                     f"{g['improved_after_368']} / 4",f"{g['safety_matches']} / 4"] for g in pilot]))
    o.append('<p>去冷启动的种子 13 在计算中断后从头重跑。五个重叠检查点的网络与除随机数状态以外的全部保存内容一致，两种进程级随机数状态不同，已记录的重叠训练结算逐行相同。本表使用完整重跑的 704 GS 检查点。部署归因和环境对照使用独立的原生权重。</p></details></main></html>')
    (output/'ds-environment.html').write_text('\n'.join(o),encoding='utf-8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();make(a.root.resolve(),a.output.resolve())
