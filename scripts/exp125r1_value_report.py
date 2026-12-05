"""Posthoc metrics and the preregistered EXP125R1 value gate; no learning."""
from pathlib import Path
import json
import numpy as np
from scripts.exp125r1_value_replay import ROOT,JOBS,ARMS,rows_from,score,write,sha


def strict_less(candidate,controls):
    return all(candidate[name]['MAE'] < reference[name]['MAE']
               for name in ('value','selected_q') for reference in controls)


def no_worse(candidate,controls):
    return all(candidate[name]['MAE'] <= reference[name]['MAE']
               for name in ('value','selected_q') for reference in controls)


def mean_reference(scored):
    return {name:scored['past_reward_mean_baseline'] for name in ('value','selected_q')}


def main():
    records={};summary={};local={}
    for arm in ARMS:
        records[arm]=[];local[arm]={}
        for job in JOBS:
            directory=ROOT/f'{arm}.{job}'
            values=list(rows_from(directory/'predictions.jsonl.gz'))
            for row in values:row['job']=job
            records[arm].extend(values)
            local[arm][job]=json.loads((directory/'summary.json').read_text(encoding='utf8'))
        allrows=records[arm]
        summary[arm]=dict(all=score(allrows),
            A_pressure=score([r for r in allrows if r['job'].startswith('train.A.')]),
            cpu_overload=score([r for r in allrows if r['ideal_cpu_rho']>1.]),
            committed_overload=score([r for r in allrows if r['committed_cpu_rho']>1.]),
            seeds={str(seed):score([r for r in allrows if r['job'].endswith(str(seed))]) for seed in (20320111,20320112)},
            updates=sum(v['optimizer_updates'] for v in local[arm].values()),
            presentations=sum(v['presentations'] for v in local[arm].values()),
            unique_historical_samples=len(allrows),
            no_op_fraction=float(np.mean([r['no_op'] for r in allrows])),
            changed_candidate_count=sum(not r['no_op'] for r in allrows),
            changed_candidate_delta_min=min(r['delta'] for r in allrows if not r['no_op']),
            changed_candidate_delta_max=max(r['delta'] for r in allrows if not r['no_op']),
            changed_candidate_delta_std=float(np.std([r['delta'] for r in allrows if not r['no_op']])),
            external=json.loads((ROOT/f'external.{arm}'/'summary.json').read_text(encoding='utf8')))
    checks={}
    cross=summary['cross_block'];old=[summary[a] for a in ('old_once','old_replay')]
    checks['all_prequential_V_and_Q_better_than_both_controls']=strict_less(cross['all'],[r['all'] for r in old])
    checks['all_prequential_V_and_Q_better_than_causal_mean']=strict_less(cross['all'],[mean_reference(cross['all'])])
    checks['A_pressure_no_worse']=no_worse(cross['A_pressure'],[r['A_pressure'] for r in old]+[mean_reference(cross['A_pressure'])])
    checks['cpu_overload_no_worse']=(no_worse(cross['cpu_overload'],[r['cpu_overload'] for r in old]+[mean_reference(cross['cpu_overload'])])
        if cross['cpu_overload']['count'] else True)
    checks['external_V_and_Q_better_than_controls']=strict_less(cross['external']['all'],[r['external']['all'] for r in old])
    checks['external_V_and_Q_better_than_causal_mean']=strict_less(cross['external']['all'],[mean_reference(cross['external']['all'])])
    # This is deliberately only the empirical value gate, not full stage A.
    write(ROOT/'comparison.json',dict(aggregate=summary,by_job=local))
    evidence=dict(path=str(ROOT/'comparison.json'),sha256=sha(ROOT/'comparison.json'))
    check_records={name:dict(passed=passed,reason=('All preregistered V/Q MAE inequalities hold.' if passed else
        'At least one preregistered V/Q MAE inequality fails; exact scoped errors are in comparison.json.'),evidence=evidence)
        for name,passed in checks.items()}
    result=dict(passed=all(checks.values()),scope='Preregistered empirical long-value prediction subgate only',
        checks=check_records,new_physical_GS=0,protocol='research/EXP125R1/VALUE_GATE_PREREGISTRATION.md',
        protocol_sha256=sha('research/EXP125R1/VALUE_GATE_PREREGISTRATION.md'),
        limitations=['Historical evolving behavior returns are not current frozen policy values.',
                    'Only selected actions have factual labels; no counterfactual T ranking is validated.',
                    'Retrospective final target equality to MC is an identity, not an online prediction success.',
                    'No new demand generalization or new physical learning is tested.'])
    write(ROOT/'value_gate.json',result)
    write(Path('research/EXP125R1/evidence/value_comparison.json'),dict(aggregate=summary,by_job=local))
    write(Path('research/EXP125R1/evidence/value_gate.json'),result)
    lines=['# EXP125R1 长期价值零GS实测结果','',
           '本文件由固定协议的全部18次历史回放与3次冻结外部历史预测生成。新物理GS=0。',
           '不同历史转移2016条/臂（同一轨迹内相关，不是独立同分布样本）；old_once呈现2016次，old_replay/cross_block各22176次；每臂252次优化。',
           '', '| 范围 | 方法 | V MAE | 已选择Q MAE | 因果均值基线MAE |', '|---|---|---:|---:|---:|']
    for scope in ('all','A_pressure','cpu_overload','external'):
        for arm in ARMS:
            stats=summary[arm][scope]
            if scope=='external':stats=stats['all']
            if not stats['count']:continue
            lines.append(f"| {scope} | {arm} | {stats['value']['MAE']:.6f} | {stats['selected_q']['MAE']:.6f} | {stats['past_reward_mean_baseline']['MAE']:.6f} |")
    lines += ['','| 历史job | old_once V MAE | old_replay V MAE | cross_block V MAE | cross_block Q MAE | 因果均值MAE |',
              '|---|---:|---:|---:|---:|---:|']
    for job in JOBS:
        a=local['old_once'][job]['all'];b=local['old_replay'][job]['all'];c=local['cross_block'][job]['all']
        lines.append(f"| {job} | {a['value']['MAE']:.6f} | {b['value']['MAE']:.6f} | {c['value']['MAE']:.6f} | {c['selected_q']['MAE']:.6f} | {c['past_reward_mean_baseline']['MAE']:.6f} |")
    lines += ['',f"固定价值子门槛：passed={str(result['passed']).lower()}。",'']
    lines += [f'- {name}: {passed}' for name,passed in checks.items()]
    lines += ['', '这里只评价长期事实回报预测。跨块回报已发生后的修订可以正确，并不保证当前V/Q已经学会长期判断。T不同候选的真实收益排序仍需通过阶段A以后才允许进行的物理分叉；本批数据不能给未执行动作制造标签。',
              '', '原始预测、每次目标修订、版本、优化记录、模型和逐世界不平滑图位于runs/results/EXP125R1/value_replay。评价固定使用末检查点，不按测试结果选择模型。']
    destination=Path('research/EXP125R1/VALUE_RESULTS.md')
    destination.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
