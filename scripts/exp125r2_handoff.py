"""Generate a complete, bounded-claim handoff from completed EXP125R2 evidence."""
from pathlib import Path
import json
from scripts.exp125r2_value_replay import ROOT as VALUE

DOC=Path('research/EXP125R2')
ROOT=Path('runs/results/EXP125R2')


def main():
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    gate=read(ROOT/'stage_a_gate.json');report=read(VALUE/'comparison.json');arms=report['arms']
    status='通过' if gate['passed'] else '未通过'
    lines=[f'# EXP125R2研究交接：阶段A{status}', '',
        f'最终自动验收 `passed={str(gate["passed"]).lower()}`。本轮完成源码修复、固定四组历史回放和零GS检查；新增物理GS为0。阶段B和正式联合训练均未授权、未启动。', '',
        '源码提交：`03f8b5bb41d8877aedeec063a8cae73fe9802c86`；分支：`research/exp125r2-horizon-value`。最终交付提交见同目录evidence/delivery_identity.json及Git分支HEAD。起点b227c38及全部历史成果保留。', '',
        '## 研究问题与实际改动', '',
        '新价值函数以决策前已发布信用的历史均值预测基础长期回报，再学习状态相关残差；显式使用折扣剩余期限约束终止价值。经验权重改为每个决策周期在真实168GS仿真段内具有相同累计名义损失权重。没有改D部署算法、S或冻结物理。', '',
        '| 文件 | 实际作用 |', '|---|---|',
        '| edge_joint/core_value.py | 增加HorizonGraphValue和R2Value，V/KEEP/REDEPLOY共用因果基础值，实际调用保留跨8GS目标修订 |',
        '| edge_joint/causal_value.py | 冻结决策前历史均值、剩余期限和身份；逐GS合法发布后更新；保存恢复 |',
        '| edge_joint/value_weighting.py | 明确校正重复呈现权重，不复制独立样本 |',
        '| scripts/exp125_train.py | 主入口实例化新价值类，预测前冻结context、信用发布后更新history；D只更新当前行为 |',
        '| scripts/exp125r2_history.py | 读取新context字典，不编造历史缺失概率 |',
        '| scripts/exp125r2_* | 固定回放、原始图、审计、门槛、交接和证据登记 |', '',
        '完整数学定义见VALUE_DESIGN.md与WEIGHT_DESIGN.md；独立代码审查见CODE_REVIEW.md，连续入口及完整恢复限制见INTEGRATION_REVIEW.md。', '',
        '## 数学与范围', '',
        r'$d(H)=(1-0.99^H)/(1-0.99)$，$B=m_{<t}d(H)$，$g=d(H)/d(168)$。', '',
        r'$V=B+g\Delta V$，$Q_K=B+g\Delta Q_K$，$Q_R=Q_K+g\Delta Q_R(s,X^c)$。H=0时三者严格为0。', '',
        '完整基础预测不再另加已知负担；负担保留为状态输入。残差能看到同一历史均值，替换一个原本重复的直接输入，原完整图状态不删信息、参数数量不变。PopArt只作用于内部残差目标，所有报告采用原累计Reward单位。', '',
        '每8GS更新、每段21次。第j次更新加入的每条经验，在后续每次出现时的权重为1/[8(22−j)]，整段累计1/8；旧方式早晚权重比76.55，新方式名义比1。总样本呈现、优化次数和总名义损失权重保持相同。每次更新的损失权重总和会变化，PopArt、g、裁剪及Adam之后的实际影响不保证均衡，原单位误差系数已逐条保存。', '',
        '跨8GS传播只纳入已发布真实信用；真实终点bootstrap=0，不跨仿真段传播回报。D Actor只使用当前真实采样及决策前基线，历史critic重放不产生旧Actor梯度。仍存在bootstrap近似及共同学习的行为变化，历史已选动作Q不能直接称为当前策略最优Q。', '',
        '## 固定受控实验', '',
        'A=原R1；B=只改期限基础预测；C=只改经验权重；D=二者同时改。四组同24848参数、初始化seed1257101、优化器/学习率、历史经验及计算预算。每组252次优化、22176次样本呈现；总1008次优化、88704次呈现。只有一个配对critic初始化，不能称为多模型初始化稳定性验证。', '',
        '六条EXP124行为历史共2016条真实宏观经验；冻结确认使用四条EXP123完整168GS，共672条。它们在以前研究中均已使用，本轮没有全新独立泛化数据。冻结确认固定使用C/20320111末critic，不按结果选择best。未结束的88GS前缀没有伪造完整后继回报。', '',
        '| 组别 | 主历史V MAE | 主历史Q MAE | 主历史V RMSE | 外部V MAE | 外部Q MAE | 梯度裁剪比例 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,a in arms.items():
        p=a['paired_history']['all'];e=a['external_history']['all']
        lines.append(f"| {arm} | {p['value']['MAE']:.3f} | {p['selected_q']['MAE']:.3f} | {p['value']['RMSE']:.3f} | {e['value']['MAE']:.3f} | {e['selected_q']['MAE']:.3f} | {a['gradient_clip_fraction']:.2%} |")
    for scope,label in [('paired_history','主历史'),('external_history','冻结外部历史')]:
        base=arms['D'][scope]['all']['past_reward_mean_baseline']
        lines += ['',f"{label}简单因果均值基线：MAE={base['MAE']:.3f}，RMSE={base['RMSE']:.3f}。",'',
            f'### {label}末期与压力分组', '', '| 子集 | 样本数 | A的V MAE | D的V MAE | 因果均值MAE | D的Q MAE | D的V偏差 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for subset in ('last8','last32','cpu_overload','severe_backlog'):
            a=arms['A'][scope][subset];d=arms['D'][scope][subset]
            if not d['count']:lines.append(f'| {subset} | 0 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |');continue
            lines.append(f"| {subset} | {d['count']} | {a['value']['MAE']:.3f} | {d['value']['MAE']:.3f} | {d['past_reward_mean_baseline']['MAE']:.3f} | {d['selected_q']['MAE']:.3f} | {d['value']['bias']:.3f} |")
    lines += ['', '## 判定与未识别部分', '',
        ('固定预测门槛通过，限于已见历史范围；仍未证明新物理决策收益。' if gate['passed'] else
         '固定阶段A门槛未通过；不能宣布已恢复可信的长期价值学习，不能绕过失败进入物理实验或联合长训。'), '',
        '未通过的综合项目：'+(', '.join(gate['failure_reasons']) or '无')+'。详细逐条件结果见evidence/stage_a_gate.json及value_replay_v2/value_gate.json。', '',
        '必须按四组条件差异解释结果：B/A检验期限预测整体设计，C/A检验权重修复，D/B与D/C检验加入另一项后的条件影响；不能把非线性交互相加。逐历史方案、逐种子、V/Q MAE/RMSE、偏差、期限和压力全部结果见VALUE_RESULTS.md和comparison.json。', '',
        '物理状态残差、同期限敏感性及优势方差见后处理诊断；目标误差和最后真实终点的传播核验见TARGET_AUDIT.md。若残差没有比基础值更准确，就不能把基础值带来的进步称为网络学到了CPU或链路效应。输入敏感性只说明网络响应，不是物理反事实因果证据。', '',
        '本轮不重新拟合第二套方法，不增加优化预算，也没有实测不同新候选的KEEP/REDEPLOY回报；不能唯一分解历史预测失败中状态信息、函数拟合与同时变化行为各自的因果比例。任何后续建议必须先依据本轮目标误差、残差和压力证据限定到具体问题，不能笼统要求更多训练。', '',
        '## 测试、保护与工程负证据', '',
        f"最终非重复测试集共{gate['final_tests']}项。完整恢复包括真实存档队列、模型、优化器、跨块经验、待更新动作、因果历史、S事件信用及随机状态。组件恢复夹具组合不同历史来源，只验证序列化与接口，不是假装一条新物理训练轨迹。", '',
        'R1原48个CPU面板重解完全复现：0超载，最大理想负载率0.8869508758，副本74–104。相同旧样本再解不是新独立物理可靠性证据。D/S等5个模块SHA相同，原价值定义AST保留；15865个历史文件、35278073428字节前后SHA检查通过。', '',
        '工程负记录均保留：首次完整恢复因并发源码变动被seal拒绝；首次保护测试因编码名拼写错误失败；首个回放封存tuple/list比较错误在0优化时阻断。修正后采用新证据身份，没有换种子或增加算法训练预算。', '',
        '## 文件、模型和下一阶段', '',
        '原始运行：runs/results/EXP125R2；正式历史回放：value_replay_v2。每组每条历史保存critic.last.pt，完整SHA在evidence/local_artifact_index.json；没有best选择，没有新D/S部署模型。完整预测、目标修订、梯度、权重及不平滑原始图已备份到本研究目录。', '',
        '执行、重现与数据schema见REPRODUCE.md。源码与轻量原始证据推送GitHub，大模型/历史队列留本地并登记SHA；未制作ZIP。', '',
        '用户要求确认长任务正常后停止人工轮询；剩余零GS评价、绘图和报告由一次性后台流程完成。最终运行状态与Git推送状态见runs/results/EXP125R2/completion_status.json。后台流程无任何物理或长训启动命令。', '',
        '阶段B须另行授权及封存≤100GS协议，阶段C正式联合训练未获授权。当前不得自动执行。']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':main()
