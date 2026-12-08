"""Report the value of learned deployment against feasible static and dynamic controls."""
import json
import matplotlib.pyplot as plt
import pandas as pd
from .reader_report import figure, table


def deployment_curve(root, out):
    extras = pd.read_csv(root/'deployment_fixed_curve'/'keep_physicalS_requested_checkpoints.csv')
    native = pd.read_csv(root/'deployment_control704'/'physical_metrics.csv')
    prior = native[native.arm.isin(['keep32_physicalS','keep704_physicalS'])].copy()
    prior['gs'] = prior.arm.map({'keep32_physicalS':32,'keep704_physicalS':704})
    curves = pd.concat([extras,prior],ignore_index=True)
    rule = native[native.arm=='cap10.5'].set_index(['case','seed'])
    for metric in ('reward','mean_ms','p99_ms','fee'):
        curves['paired_'+metric] = [getattr(p,metric)-rule.loc[(p.case,p.seed),metric] for p in curves.itertuples()]
    assert len(curves)==16 and not curves.duplicated(['case','seed','gs']).any()
    curves.sort_values(['case','seed','gs']).to_csv(out/'learned_placement_curve.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9.7,4.45),sharey=True)
    colors=['#23627c','#b06536']
    for ax,case in zip(axes,(923,924)):
        for color,(seed,g) in zip(colors,curves[curves['case']==case].groupby('seed')):
            g=g.sort_values('gs')
            ax.plot(g.gs,g.paired_reward,marker='o',ms=4.5,lw=1.9,label=f'模型种子 {str(seed)[-2:]}',color=color)
        ax.axhline(0,color='#414c50',ls=':',lw=1.25,label='与物理部署持平')
        ax.set_xticks([0,32,368,704],['0','32','368','704'],rotation=33)
        ax.set_title(f'固定需求 {case}',loc='left')
        ax.set_xlabel('联合训练检查点（GS）')
        ax.grid(axis='y',alpha=.20)
    axes[0].set_ylabel('原始 Reward 相对物理部署的增量')
    fig.suptitle('只换部署器，和同一套物理调度配合',x=.08,ha='left',fontsize=15,weight='bold')
    fig.text(.08,.89,'每点重演同一批请求 168 窗。第一窗安装，之后保持。纵轴零点为可行的固定物理布局。',fontsize=9.8)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(.005,.08,1,.855))
    fig.savefig(out/'deployment_only.png',dpi=170)
    plt.close(fig)
    return curves,native


def placement_section(root,out):
    curves,native=deployment_curve(root,out)
    metrics=native.groupby(['case','arm']).mean(numeric_only=True)
    o=['<h2>同一套强调度器下，学习 D 是否有独立价值</h2><p>从原生联合训练的四个检查点取出 D。每次都使用同一套根据队列和后续服务链选主机的物理调度器。T 第一个窗口安装、以后一直保持，于是每两个检查点的差异只来自 D 选出的第一张布局。另从同一 704 GS 检查点开放 T，并让它在实际队列上逐窗作出选择。</p>',
       figure(out/'deployment_only.png','两个种子单列。折线仅连接已经评价的检查点。'),
       table(['需求','部署与时机','平均惩罚时延（ms）','P99（ms）','168 窗总费用','原始 Reward'],
             [[c,label,f'{metrics.loc[(c,arm),"mean_ms"]:.2f}',f'{metrics.loc[(c,arm),"p99_ms"]:.2f}',
               f'{metrics.loc[(c,arm),"fee"]:.3f}',f'{metrics.loc[(c,arm),"reward"]:.4f}']
              for c in (923,924) for arm,label in [('cap10.5','固定物理布局'),('keep32_physicalS','D32 初装后保持'),
                    ('keep704_physicalS','D704 初装后保持'),('native704_physicalS','D704 + T704 动态部署')]])]
    o+=['<h2>同样的钱，副本放在哪里有多重要</h2><p>将 32 台主机按相同 RAM 和 SSD 容量分为八组。每个预算下先构造强物理布局，再用两个事先固定的随机种子在每组内部互换主机的整列布局。另用开局可见需求在同价主机间搜索能降低无竞争服务链时延的单副本移动。四种方法的每阶段副本数、每个资源档位的副本数及实际全期费用完全相同，所有方案均合法。这里测试的扰动范围有限。</p>']
    loc=pd.read_csv(root/'placement_location'/'matched_locations.csv')
    a=[]
    for (case,design),g in loc.groupby(['case','design'],sort=False):
        s=g[g.arm.str.startswith('shuffle')].set_index('arm')
        v=g[g.arm=='local_search'].iloc[0]
        a.append([case,design,int(v.replicas),f'{v.fee:.3f}',f'{s.loc["shuffle_4103","minus_reference_mean_ms"]:+.3f}',
                 f'{s.loc["shuffle_4109","minus_reference_mean_ms"]:+.3f}',f'{v.minus_reference_mean_ms:+.3f}'])
    o.append(table(['需求','费用上限','副本','实际总费用','换位一的时延差（ms）','换位二的时延差（ms）','局部搜索的时延差（ms）'],a))
    o.append('<p>正时延差代表变慢。该对照量出强基线附近对有限位置变化的敏感度。它不能代表所有合法布局的最佳或最差表现。</p>')
    demand = json.loads((root/'demand_structure/summary.json').read_text())
    rows = []
    for case,record in demand.items():
        regions = record['region_service']
        rows.append([case,record['fixed_rule_replicas'],f"{regions['mean_opening_top_quintile_mass_after_block1']:.1%}",
                     f"{regions['mean_top_quintile_mass_after_block1']:.1%}",
                     f"{record['full_chain_stages_represented_in_access_region']:.1%}",
                     f"{record['rule_solo_gap_mean_ms']:.3f}"])
    o.append('<h2>需求确实迁移，固定部署已经覆盖多少</h2><p>把四个区域和十类服务组成 40 个单元，按每八窗的实际到达数量排序。表中对比开场最热八个单元在后续二十个时间块中的平均流量占比，以及各时间块当时最热八个单元的占比。最后一列把排队和资源竞争都拿掉，比较固定物理布局和允许在所有主机部署时的最快完整服务链，按真实请求加权。</p>')
    o.append(table(['需求','固定布局副本数','开场热点的后续占比','当时热点的占比','接入区有全链各阶段的请求占比','无争用路径差（ms）'],rows))
    o.append('<p>热点会转移。四条流中的每个实际请求在自身接入区都有全链各阶段可选主机，强静态布局的最短路径已接近全节点开放的松弛解。实际排队、CPU 争用和费用继续受布局影响。因而，测一般性的需求波动不足以证明部署是瓶颈，还应测它是否让原布局中负责相关阶段的主机持续超载。</p>')
    o.append('<h2>多放副本和随需求换布局分别值多少</h2>')
    mg=pd.read_csv(root/'deployment_bottleneck'/'marginals.csv')
    o.append(table(['需求','费用上限变化','新增副本','时延减少（ms）','原始 Reward 增量'],
               [[r.case,r.lower+' → '+r.higher,int(r.extra_replicas),f'{r.mean_ms_saved:.3f}',f'{r.raw_reward_gain:+.5f}']
                for r in mg.itertuples()]))
    o.append('<p>cap6、cap10.5、cap13.5 是这里构造物理布局采用的全期费用上限。capacity 是先满足硬件容量得到的一张可行布局。这些上限用于考察开支的边际收益，原生 D 可以在原费率下选择自己的开支。</p>')
    dynamic=pd.read_csv(root/'opportunity'/'blind_minus_selected_static.csv')
    o.append(table(['需求','相对相同初装后一直保持','重新部署次数','节约时延（ms）','总费用差','原始 Reward 增量'],
                 [[r.case,{'gate_every_8':'预估收益覆盖换位费才更换','refresh_every_8':'每八窗重新配置'}[r.arm],
                   int(r.changed),f'{-r.mean_ms:.2f}',f'{r.fee:+.4f}',f'{r.reward:+.5f}']
                  for r in dynamic[dynamic.arm.isin(['gate_every_8','refresh_every_8'])].itertuples()]))
    o.append('<p>两种动态部署规则都只用当前可见需求，沿用在两条训练需求上选定的 cap6，起始布局和静态对照相同。两条独立需求各执行 168 窗，均无严重窗、截尾、丢弃或终端积压。可行部署算法可以改善成绩。这里量到的是这些具体策略的改善幅度，全局最优仍未知。</p>')
    cert=pd.read_csv(root/'placement_certificate'/'summary.csv')
    o.append('<h2>同一费用上限下，何时只有部署能解除瓶颈</h2><p>取能保留全部 320 种入口与服务组合的单请求无争用最快路径的最低费用 4.830391，作为诊断预算。该布局把多类服务阶段限制在同一台主机。按实际请求逐类累计这些阶段强制占用的 CPU 秒数，甚至让这台主机从开场到最终期限 4,040 秒全程只执行这些任务，仍能给出必然无法完成的请求数下界。随后在相同费用上限下，用第一窗可见需求和多条可供分流的服务路径构造另一张布局，在原仿真器中用固定 S 实际运行。</p>')
    o.append(table(['需求','请求数','单请求最快路径布局的副本数','该布局必然无法完成的请求至少','替代布局副本数','替代布局实付','替代布局实际时延（ms）','实际终端积压 / 截尾 / 丢弃'],
            [[r.case,r.requests,r.certified_replicas,f'{r.certified_min_unfinished:,}（{r.certified_min_unfinished_fraction:.1%}）',
              r.alternate_replicas,f'{r.alternate_fee:.4f}',f'{r.alternate_mean_ms:.2f}',
              f'{r.alternate_terminal} / {r.alternate_censored} / {r.alternate_dropped}'] for r in cert.itertuples()]))
    o.append(table(['需求','前一布局在任意调度下的原始 Reward 上界','替代布局实测原始 Reward','可保证的改善'],
                   [[r.case,f'{r.certified_layout_raw_reward_upper:.4f}',f'{r.alternate_reward:.4f}',
                     f'+{r.min_guaranteed_raw_reward_gain:.4f}'] for r in cert.itertuples()]))
    o.append('<p>只用必然无法完成的请求数，取代价最低的对应数量的请求，按各自所在窗口的请求数折算原始截止惩罚。其余请求的时延乐观地按零计，最后扣除准确的静态费用，即得上表的 Reward 上界。</p>')
    o.append('<p>必然无法完成的请求数来自容量证明，替代布局的数据来自真实可行重演。这个诊断展示了在同一原始费率、同一费用上限、同一请求下，部署本身可以决定吞吐可行性。这个预算是为检验机制从原模型推导出来的，应用中采用哪个费用上限还需业务依据。替代布局无需训练即可取得这里报告的结果，学习型部署仍须独立超过它。</p>')
    o.append('<h2>部署作为研究核心时的判据</h2><p>主实验从 0 GS 起就给所有方法同一套因果调度规则。展示学习 D 相对固定物理部署的逐检查点差值，同时与按当前需求调整的物理部署比较，并保留真实时延、尾时延和费用。另设开放 T 的一组量化时机的额外作用。联合 D/S/T 曲线用于评价整套系统。</p><p>如果要论证动态部署能解除一个实际瓶颈，应先用应用记录决定主机可用内存、区域迁移持续时间和并发需求，并根据业务 SLA 或经济价值预设值得改善的幅度。用独立需求比较持续持有同一布局、可行的因果动态布局及具备事后信息的布局参考。事后参考只衡量机会。若强静态与多种动态可行对照已经接近，先检验场景能否承载研究假设。若实测有足够间距，再训练 D 在同一队列状态比较局部增删或迁移的多窗净收益，让保持原布局成为一个可选动作。</p>')
    return o
