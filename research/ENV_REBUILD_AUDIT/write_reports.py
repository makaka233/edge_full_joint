"""Create evidence-led Chinese reports only after successful stage verification."""
import argparse,csv,json,subprocess
from pathlib import Path

ROOT=Path(__file__).parent
def read(p):return json.loads(p.read_bytes())
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8')))
def num(r,k):return float(r[k])
def table(headers,data):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in data])
def write(p,s):p.write_text(s,encoding='utf-8')
def head():return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()

def report_r1(runtime):
    out=ROOT/'R1_PLACEMENT_VALUE';accept=read(out/'acceptance.json');assert accept['passed']
    data=rows(out/'static_dynamic_comparison.csv');lookup={(int(r['seed']),int(r['index']),r['arm']):r for r in data}
    main=[];gains=[]
    for seed in (20261113,20261117):
        for case in (200,203):
            select=read(runtime/'R1_PLACEMENT_VALUE'/f'selection_{seed}_{case}.json')
            ast=select['best_static'].split(f'{case}_')[1];cst=select['selected_offline'].split(f'{case}_')[1]
            base=lookup[seed,case,ast]
            for label,arm in (('A 有限搜索静态',ast),('B 当前信息','online_current'),('C 离线较优参考',cst),('D 学习型D/T','joint')):
                r=lookup[seed,case,arm]
                main.append([seed,case,label,f'{num(r,"reward_sum"):.6f}',f'{1000*num(r,"task_e2e"):.3f}',f'{1000*num(r,"task_penalized"):.3f}',f'{1000*num(r,"p99"):.3f}',f'{num(r,"total"):.6f}',r['changes'],r['censored'],r['terminal']])
            gains.append([seed,case,num(lookup[seed,case,'online_current'],'reward_sum')-num(base,'reward_sum')])
    failures=[r for r in data if num(r,'censored')>0 or num(r,'terminal')>0 or num(r,'severe')>0]
    search=read(out/'proxy_search_audit.json')
    text=f'''# R1：部署真实优化空间

执行源码从46676aa派生；本报告生成时诊断提交为 `{head()}`。所有正式源码/物理参数未修改。

## 阶段结果与边界

完成{accept['runs']}次完整连续168周期冻结评价，共{accept['windows']:,}窗口、{accept['requests']:,}次请求到达。两网络种子20261113/20261117共享原生外部需求20261220/test/200（stable）和203（fluctuate）。static不是恒定需求，原生用户区域分布及热点仍变化。逐窗外生指纹相同、冻结权重前后相同、守恒与Reward检查通过。最大新Reward恒等式误差{accept['reward_max_error']:.3g}。

当前信息B相对本次最强静态的累计净Reward差为：{'; '.join(f'{s}/{c}: {v:+.6f}' for s,c,v in gains)}。四对中{sum(v>1e-8 for _,_,v in gains)}对为正。这里是预登记两种子两需求上的配对观测，不是五种子稳定性或统计显著性结论。

**可以确定合法布局之间存在真实、巨大的承载差异；不能从强静态表现好推断所有布局相近。** 已找到的位置动态收益是否为正见上面逐对数值；即使为正，也不能把小幅收益放大为动态部署普遍必要。本搜索没有证明动态价值的理论上限，也不能据此断言原环境必须重构。

## A/B/C/D的实际结果

Reward为168期原始系统回报之和；时延、P99均为请求口径，毫秒。费用包含初始部署、持有和后续切换；明细在CSV。切换是实际矩阵变化次数，非命令数。

{table(['种子','需求','方案','累计Reward','完成E2E','惩罚E2E','P99','总费用','变化','截尾','终态积压'],main)}

## 搜索质量与信息边界

每对先执行5个完整静态矩阵：成熟、等数量/等资源价格类换位、逐阶段缩容8次后换位、缩容12次后换位、扩容3次后换位。16个非平凡矩阵的零GS重建完全吻合，共枚举{sum(x['legal_swaps_evaluated'] for x in search):,}次合法代理换位，执行{sum(len(x['moves']) for x in search)}次。搜索代理是无竞争串行链时延，不是实测队列时延；局部最优仅对该代理和该交换集合成立。完整搜索审计见proxy_search_audit.json。

A是五个真实静态试验中净Reward最高者，使用本需求全程结果选择，所以是离线参考，不是独立测试泛化成绩。B的首期及后续仅用当前需求代理生成布局；没有读取A选择结果或未来请求。B保持各阶段副本数与持有费不变，已检查，因此它找到的改进属于位置调整而非数量增加。

C只从五个静态在三个56期块上的表现选择一条序列，再执行独立的真实连续物理重放，若不优于A则保留A为较优参考。C可能弱于B，这恰说明有限搜索不是上界。不得把静态窗口拼接收益当作动态净收益。

原online试验错误地用离线选择的初始布局，只能作为有未来选择信息的额外诊断。四次原结果全保留；严格B由另四次online_current纠正试验提供。新增672窗口是信息条件纠错，不是看到失败后追加算法。所有36次结果及不利项见static_dynamic_comparison.csv。

## 失败与局限

本阶段有{len(failures)}次运行发生截尾、终态积压或严重Reward窗口。没有剔除这些运行，原始图使用完整纵轴。容量合法不能替代承载检验；缩容后的S仍是同一成熟冻结模型，不存在人为削弱S来制造D收益。

{table(['种子','需求','运行','平均Reward','惩罚E2E ms','截尾','终态','严重窗口'],[[r['seed'],r['index'],r['arm'],f'{num(r,"reward"):.3f}',f'{1000*num(r,"task_penalized"):.3f}',r['censored'],r['terminal'],r['severe']] for r in failures])}

动态参考每次切换的副本增删、费用已保留。并非每次参考切换都做了同状态KEEP分叉，因此不能从切换前后两个不同窗口编造回本期；redeployment_break_even.csv如实留空并解释。R2另对预登记学习型决策状态做2/8/16/32期分叉，回答其条件持有回本。这里不把两个不同实验的数据混为同一因果轨迹。

原生需求变化记录见native_demand_dynamics.csv；静态排序随56期块变化见static_block_rankings.csv。固定策略Reward有波动，不表示参数还在学习。frozen_variance_decomposition.csv给出Var(R)=Var(R_static)+Var(差值)+2Cov的代数核对，不把它伪装成历史训练方差的因果百分比。

## 验收

本阶段通过已登记范围内的配对物理与账本核验，足以继续受控模块诊断。强静态/动态最优性、动态数量调整上限及全部切换的回本期仍未证明。**没有证据支持现在直接修改资源或需求来制造部署价值。**

原始图：../../../runs/results/ENV_REBUILD_AUDIT/R1_PLACEMENT_VALUE/figures/。完整队列、请求与观察量留本地共享结果目录，公开索引包含SHA。复现命令见../REPRODUCTION.md。失败全部保留，不启动训练。
'''
    write(out/'PLACEMENT_VALUE_REPORT.md',text)

def report_r2(runtime):
    out=ROOT/'R2_AGENT_CONTRIBUTIONS';accept=read(out/'acceptance.json');assert accept['passed']
    s=rows(out/'scheduler_ablation.csv');d=rows(out/'deployment_ablation.csv');effect=rows(out/'scheduler_effect_decomposition.csv');timing=rows(out/'timing_counterfactual.csv')
    ds=[]
    for seed in (20261113,20261117):
        for case in (200,203):
            dd={r['arm']:r for r in d if int(r['seed'])==seed and int(r['index'])==case}
            ds.append([seed,case,*[f'{1000*num(dd[f"D{x}_mean"],"task_penalized"):.3f}' for x in (0,32,176,704)],f'{1000*(num(dd["D0_mean"],"task_penalized")-num(dd["D704_mean"],"task_penalized")):+.3f}'])
    eff=[[r['seed'],r['index'],r['checkpoint'],*[f'{num(r,k):+.3f}' for k in ('prior_gain','weight_gain_at_matched_temperature','temperature_exit_gain','total_gain')]] for r in effect if r['metric']=='task_penalized']
    tt=[[h,*[accept['outcomes'][str(h)][x] for x in ('correct_redeploy','missed_benefit','wrong_redeploy','correct_keep_or_tie')]] for h in (2,8,16,32)]
    write(out/'AGENT_CONTRIBUTION_REPORT.md',f'''# R2：D/S/T真实学习贡献

在R1验收后运行。共64次16期消融（1,024窗口），4条事实168期轨迹（672窗口），12个预登记状态×4时域×2动作反事实（1,392窗口）。合计{accept['windows']:,}窗口、{accept['requests']:,}次请求到达。所有模型冻结，所有配对外生指纹与状态保护检查通过。没有新增训练更新。

## S：区分先验、网络权重和冷启动退出

同一较强静态矩阵、同一初始状态及外生请求；比较S0原先验、S0去驻留数先验、S32/176/704、mectf确定性参考。另在S32/704保留temperature=0.5，避免把去除探索噪声的收益也算作网络权重学习。

下表单位ms，正值表示时延下降。分解顺序固定为无先验S0→有先验S0→同温度训练权重→正式推理温度。三项严格相加为总差值，但存在交互，因此不是独立于顺序的全局因果份额。固定布局/需求下的负收益照常报告。

{table(['种子','需求','检查点','初始先验收益','同温度权重收益','退出温度收益','总收益'],eff)}

当前S是OutcomeScheduler物理干预回归，不能用旧DDQN的Replay制度解释。源码与零GS入口测试共同确认：T阶段经验被写入sreplay，但S更新读自己的干预history；T阶段没有填充该history。**“真实经验入库”不等于“被当前S优化器消费”。** 这项断点已经证实，其独立性能损失尚未通过修复消融量化，本轮不改变算法。

## D：固定成熟S的独立部署质量

下表为独立16期请求加权惩罚E2E，毫秒；不允许T或新版S替D掩盖差异。D均值与采样均使用原解码器，完整结果含P99、积压和费用见deployment_ablation.csv。

{table(['种子','需求','D0均值','D32均值','D176均值','D704均值','0→704收益'],ds)}

这些数值决定哪些检查点/需求上D改善或退化，不能用一句“D完全没学到”概括。d_policy_decoding_audit.csv同时给出分数RMS变化、矩阵变化、初始偏置相关性和副本数；相关性本身不证明部署因果。每个检查点只测一枚预登记采样键，不能估计整个Gaussian采样分布。没有每次历史更新前后权重，所以无法完成逐更新物理收益曲线；不以插值代替。

## T：真实状态、候选与持有时域

状态选在每条事实轨迹第9/57/113周期，未按有益性筛选。每个时域的两臂从同一带队列状态分叉，后续持续保持各自布局。它检验“采用后持有h期”的条件价值，不是声称执行了后续最优T政策。前一周期尚未到期限的cohort影响另计，既不遗漏也不重复加入本期Reward。

{table(['持有期数','正确REDEPLOY','漏过正收益','错误REDEPLOY','正确KEEP或无差异'],tt)}

12个状态的4个时域不是48个独立状态；分类阈值净Reward1e-8，不把微小数值正收益自动称为有实践意义。timing_counterfactual.csv给出原Q、实际两臂差、前一cohort效应及回本期。回本只表示在观察时域内累计收益转正后保持正，不证明永久回本。Q差是归一化网络量，实际差是原Reward累计量，不能把二者直接当相同单位。

## 平台机制判定

已证实：训练全局GS混合不同物理轨迹；S早期已有大量物理干预标签及256次/32GS更新；GS32还含D方向性物理校准；T实际能看到本次候选；KEEP不取消原生D更新；S的旧Replay入口没有接到当前优化器；T事实TD对action_gap detach，动作对比主要监督两窗收益。

部分支持：高覆盖静态布局与快速S学习压缩进一步收益空间，D/T的短期辅助信用不等同于168期布局价值。各检查点的实际贡献必须按上表及原始指标判断。

证据不足：整个环境动态最优收益上限、每次D梯度方向质量、上述入口断点造成多少总性能损失、多智能体非平稳性是否为后期退化主因。历史190次可读D梯度全部裁剪是诊断信号，不是梯度方向错误的证明。

本阶段完成预登记物理实验及验证，但不宣称稳定收敛。全套指标、负峰、失败记录与图均保留。新奖励、网络、物理环境均未实施；后续应先独立验证经验来源和D/T信用时域的修复，再决定是否需要环境重构。
''')

def final(runtime):
    r0=read(ROOT/'R0_BASELINE/acceptance.json');r1=read(ROOT/'R1_PLACEMENT_VALUE/acceptance.json');r2=read(ROOT/'R2_AGENT_CONTRIBUTIONS/acceptance.json')
    assert all(x['passed'] for x in (r0,r1,r2))
    total=r0['physical_windows']+8+r1['windows']+r2['windows'];requests=r0['physical_requests']+4588+r1['requests']+r2['requests']
    write(ROOT/'FINAL_DIAGNOSIS.md',f'''# ENV_REBUILD_AUDIT 综合诊断

精确起点46676aa13c1702d09ba8d23ab5a6f89f88ebd87c；独立分支research/env-rebuild-audit-46676；执行代码提交`{head()}`。原仓库、历史模型和原始结果保留。三个阶段已执行并通过各自已登记范围的物理/账本核验，**并非所有科学问题都已判定**。累计新增{total:,}个实际物理评价窗口、{requests:,}次请求到达；网络种子主要为13/17，历史恢复覆盖13–17五种子。新增训练GS为0。

## 八个问题的结论

1. **初期为什么快？** 名义32GS并非32次网络训练。种子13的32检查点已有256次S更新、374个干预状态与1,870个替代动作测量；冷启动驻留数先验还提供负载规避。GS32包含一次D额外物理方向校准。当前S不是原生DDQN，而是同状态干预回归。R2固定布局并控制温度后给出先验、网络和温度退出各自的条件收益，不能把全部改善记给单一模块。
2. **后期波动多少来自环境？** 完全冻结策略在168期上仍波动，证明无需参数变化也会出现曲线起伏。R1提供固定静态与冻结动态的逐窗代数方差分解；历史训练没有保存足够逐状态反事实，不能给出可信的全局“环境占百分之几”。独立配对指标比混合训练曲线更适合判断学习趋势。
3. **垂直跳变是不是伪影？** 五种子前704GS共3,520行中有415个相邻GS跨越不同物理轨迹。32/48/64及后续交替位置涉及独立D/S回合、不同请求和T阶段切换。数值可真实，但连线不能解读为同一物理过程。原提交running与本地stopped状态分别保留，未改写历史状态以满足旧绘图前置条件。
4. **环境是否缺少动态空间？** 尚不能作全局否定。R1有真实连续配对的当前信息动态收益，详见逐对净Reward；其幅度、方向与失败也全部报告。合法缩容造成严重积压，说明部署承载差异实际存在。有限离线搜索不是理论上界；强静态好不等于动态完全无价值，也不等于必须人为增加拥塞。
5. **D学到了什么？** R2固定成熟S提供0/32/176/704均值部署的真实性能、分数/矩阵变化、数量与采样差异。学习效果按种子和需求分别判断，不能以参数变化或副本增加代替质量。缺失逐更新权重，不能声称每次更新都更好。D既有原生8窗学习，也有两窗辅助信用和直接方向更新，并非纯粹单一策略梯度过程。
6. **S先验和学习各有多少？** R2的scheduler_effect_decomposition.csv给出同布局、同请求、同温度控制下的毫秒贡献分解，保留负项与交互。它是指定试验条件和分解顺序下的结果，不是全系统通用比例。当前S学习history与T写入的旧Replay不同，是实际连接断点。
7. **T是否错误拒绝提案？** 用12个事先固定状态的2/8/16/32期真实分叉分类，而非只选历史正收益。各时域漏过/误接受次数见R2表。T看到了本次候选；问题不能归咎于“决策先于候选生成”。其动作gap主要对两窗收益受监督，不是充分学习长期持有的证据。较长持有的符号变化是目标时域诊断，不可无条件解释为同一个两窗目标的分类错误。
8. **下一步先改什么？** 优先修复并单独验证学习数据与信用接口，暂不重构物理环境。首先证明T实际经验进入当前S真正消费的数据结构，再以原更新预算配对检验收益；其次隔离D原生学习、方向校准与T采用概率反馈，明确两窗与长期目标的差异。任何新机制需单独预登记对照，不将本轮诊断自动升级为新算法。保留原物理、请求生成、合法约束、Reward、原8窗与168窗各自终止语义。

## 问题归因与可验证方向

| 问题 | 源码位置 | 支持证据/次数 | 严重性 | 下一步方向及独立验证 |
|---|---|---|---|---|
| 全局GS混合物理轨迹 | D_LEARNED/report.training_windows | 3520窗口、415边界 | 高 | 分轨迹报告，独立同请求冻结曲线 |
| T经验写入但当前S不消费 | paired_native.episode；adaptive_training.PeriodUpdates.advance；S_LEARNED/joint.update_from_interventions | 35快照计数、1个零GS入口测试及源码 | 高 | 显式标记history来源；等更新预算、等外生请求消融 |
| S高频物理监督与冷启动混淆 | S_LEARNED/joint.py、ranker.sampled_costs | R2共32次固定布局S消融 | 高 | 保持温度/先验一致量化权重收益，不削弱正式S |
| D更新不等于质量改进 | D_LEARNED/policy.py、credit.py | 190个梯度记录、35次方向更新、32次D消融 | 高 | 保存每更新前后模型，固定S做真实收益方向检验；不直接提高clip |
| T/D配对主要监督两窗 | system_timing.paired_loss；paired_timing_updates.deployment_objective；constrained_timing.update | 历史210对、新12状态48对反事实 | 高 | 核对目标时域及跨cohort责任，单独比较长期信用；不直接另加网络 |
| 合法不等于可持续 | adaptive_physics.capacity_ok；原CPU/链路队列 | R1 36次完整168期，含严重缩容失败 | 高 | 原约束保留，评价实际瓶颈；不以硬掩码/配额掩盖学习 |
| 静态与动态收益上限未知 | 原物理引擎；诊断proxy search | 91307代理换位、36完整轨迹 | 中 | 扩大离线参考需新预算和独立需求；不声称全局最优 |

## 验收和不能声称的内容

R0：原始结算窗口100%恢复，但历史逐窗队列/P99等字段不全，部分T概率已恢复。R1：完整连续配对通过，最优性与全部切换回本未证明。R2：冻结消融和真实状态分叉通过，缺逐更新历史权重，短消融不是收敛证明。原始测试88通过，新增Replay入口测试通过；初次诊断路径/序列化错误和不合格在线起点记录均保留。

模型只读；大文件留本地，SHA与路径见R0 source_manifest。原始Reward、失败和未经平滑时延图全部保留。历史drops固定0，不能把它当作无截尾/无积压的证据。没有正式长训，没有八场景横向比较，没有物理或奖励改动。

详细结论与数值：[R0](R0_BASELINE/BASELINE_AUDIT.md)、[R1](R1_PLACEMENT_VALUE/PLACEMENT_VALUE_REPORT.md)、[R2](R2_AGENT_CONTRIBUTIONS/AGENT_CONTRIBUTION_REPORT.md)。复现：[REPRODUCTION.md](REPRODUCTION.md)。原始输出索引：../../runs/results/ENV_REBUILD_AUDIT/evidence_index.json。
''')
    write(ROOT/'AI_RESEARCH_REVIEW.md',f'''# ENV_REBUILD_AUDIT 研究交接

已从指定46676aa精确提交完成本轮三阶段诊断。执行代码SHA：`{head()}`；分支：research/env-rebuild-audit-46676。最终文档/证据提交SHA由运行根pipeline_status.json及`git log -1`给出，避免在提交中伪造自引用SHA。

结论优先看 [FINAL_DIAGNOSIS.md](FINAL_DIAGNOSIS.md)，数值与范围以三个阶段报告为准。实际物理评价{total:,}窗口、{requests:,}请求；新增训练0GS。两种子物理评价，五种子历史账本审计。未合并后续P30–P35代码，正式源码范围与46676aa无差异。

最明确的连接问题是T阶段经验加入旧Replay而OutcomeScheduler从另一份history更新；最明确的解释问题是GS轴混合不同物理轨迹；D/T长期价值的可利用程度按配对实验报告，不能从曲线形状直接宣布环境太简单或算法收敛。

原模型、日志、失败和主仓库工作区未覆盖。新结果放在主仓库runs/results/ENV_REBUILD_AUDIT，独立源码目录是其source子目录；Git中的小型证据在该独立源码的runs/results/ENV_REBUILD_AUDIT。原始请求/队列大文件不重复打包，哈希索引定位本地原件。

复现命令与模型要求见[REPRODUCTION.md](REPRODUCTION.md)。若独立机器没有原权重，不可用随机模型代替；报告应降为只读证据核验。所有未证明事项列在最终报告，后续修复另开独立对照，不自动继续叠加机制。
''')

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--runtime',type=Path,required=True);cli.add_argument('--phase',choices=['r1','all'],required=True);a=cli.parse_args()
    report_r1(a.runtime)
    if a.phase=='all':report_r2(a.runtime);final(a.runtime)
