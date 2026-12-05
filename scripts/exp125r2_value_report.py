"""Posthoc EXP125R2 metrics and fixed empirical gate. No learning or physics."""
from pathlib import Path
import json
import platform
import subprocess
import numpy as np
import torch
import scipy
from scripts.exp125r2_value_replay import ROOT,JOBS,ARMS,rows_from,score,write,sha

def better(candidate,reference,metrics=('MAE','RMSE'),strict=True):
    if not candidate.get('verified') or not reference.get('verified'):return False
    return all((candidate[key][m]<reference[key][m] if strict else candidate[key][m]<=reference[key][m])
        for key in ('value','selected_q') for m in metrics)

def mean_reference(scored):
    return dict(count=scored.get('count',0),verified=scored.get('verified',False),
        **{name:scored.get('past_reward_mean_baseline',{}) for name in ('value','selected_q')})

def tail_better(candidate,original,mean):
    if not all(x.get('verified') for x in (candidate,original,mean)):return False
    return all(candidate[k]['MAE']<original[k]['MAE'] and abs(candidate[k]['bias'])<abs(original[k]['bias'])
        and candidate[k]['MAE']<=mean[k]['MAE'] and abs(candidate[k]['bias'])<=abs(mean[k]['bias'])
        for k in ('value','selected_q'))

def collection(rows):
    return dict(all=score(rows),last8=score([r for r in rows if r['remaining']<=8]),
        last32=score([r for r in rows if r['remaining']<=32]),
        cpu_overload=score([r for r in rows if r['ideal_cpu_rho']>1.]),
        severe_backlog=score([r for r in rows if r['severe_backlog']]),
        remaining_groups={f'{lo}_{hi}':score([r for r in rows if lo<=r['remaining']<=hi]) for lo,hi in ((1,8),(9,32),(33,80),(81,168))})

def make_checks(summary):
    checks={};a=summary['A'];d=summary['D']
    for scope in ('paired_history','external_history'):
        original=a[scope];new=d[scope]
        checks[f'{scope}_V_Q_MAE_RMSE_better_than_A']=better(new['all'],original['all'])
        checks[f'{scope}_V_Q_MAE_RMSE_better_than_causal_mean']=better(new['all'],mean_reference(new['all']))
        for tail in ('last8','last32'):
            checks[f'{scope}_{tail}_MAE_bias_improved']=tail_better(new[tail],original[tail],mean_reference(new[tail]))
        for pressure in ('cpu_overload','severe_backlog'):
            checks[f'{scope}_{pressure}_nonempty']=bool(new[pressure]['count'])
            checks[f'{scope}_{pressure}_not_worse']=better(new[pressure],original[pressure],strict=False) and better(new[pressure],mean_reference(new[pressure]),strict=False)
    checks['A_exact_R1_reproduction']=all(v['R1_reproduction_max_abs_prediction_difference']<=1e-9 for v in a['jobs'].values())
    checks['same_parameter_budget']=len({summary[arm]['parameter_count'] for arm in ARMS})==1
    checks['same_fixed_optimizer_budget']=all(summary[arm]['updates']==252 for arm in ARMS)
    checks['same_sample_presentation_budget']=all(summary[arm]['sample_presentations']==22176 for arm in ARMS)
    checks['same_unique_historical_sample_count']=all(summary[arm]['unique_historical_samples']==2016 for arm in ARMS)
    checks['C_D_nominal_period_weight_balanced']=all(abs(v['cumulative_weight_ratio']-1)<1e-12 and abs(v['total_nominal_weight']-42)<1e-10 for arm in ('C','D') for v in summary[arm]['jobs'].values())
    return checks

def main():
    summary={};records={}
    for arm in ARMS:
        rows=[];jobs={};parameters=set()
        for job in JOBS:
            path=ROOT/f'{arm}.{job}'
            values=list(rows_from(path/'predictions.jsonl.gz'))
            for row in values:row['job']=job
            rows.extend(values);jobs[job]=json.loads((path/'summary.json').read_text('utf8'))
            parameters.add(json.loads((path/'run_identity.json').read_text('utf8'))['trainable_parameters'])
        assert len(parameters)==1
        external=list(rows_from(ROOT/f'external.{arm}'/'predictions.jsonl.gz'))
        records[arm]=rows
        summary[arm]=dict(paired_history=collection(rows),external_history=collection(external),jobs=jobs,
            parameter_count=next(iter(parameters)),updates=sum(j['updates'] for j in jobs.values()),
            sample_presentations=sum(j['sample_presentations'] for j in jobs.values()),unique_historical_samples=len(rows),
            seed_results={str(s):collection([r for r in rows if r['job'].endswith(str(s))]) for s in (20320111,20320112)},
            external_jobs={j:collection([r for r in external if r['job']==j]) for j in sorted({r['job'] for r in external})},
            external_seed_results={str(s):collection([r for r in external if r['job'].endswith(str(s))]) for s in (20310111,20310112)},
            gradient_clip_fraction=float(np.mean([j['gradient_clip_fraction'] for j in jobs.values()])),
            changed_candidate_count=sum(not r['no_op'] for r in rows),
            selected_Q_delta_std=float(np.std([r['delta'] for r in rows])))
    checks=make_checks(summary)
    conditional={}
    for improved,control in (('B','A'),('C','A'),('D','B'),('D','C'),('D','A')):
        conditional[f'{improved}_minus_{control}']={scope:{k:{m:summary[improved][scope]['all'][k][m]-summary[control][scope]['all'][k][m]
            for m in ('MAE','RMSE','bias')} for k in ('value','selected_q')} for scope in ('paired_history','external_history')}
    write(ROOT/'comparison.json',dict(arms=summary,conditional_differences=conditional,new_physical_GS=0,
        interpretation='Conditional differences of paired historical forecasts; do not add effects or infer physical policy improvement.'))
    sealed=json.loads((ROOT/'protocol.json').read_text('utf8'))
    source_check={p:dict(sealed=h,current=sha(p),unchanged=h==sha(p)) for p,h in sealed['code_sha256'].items()}
    write(ROOT/'completion_identity.json',dict(
        execution_source_commit='03f8b5bb41d8877aedeec063a8cae73fe9802c86',
        report_checkout_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol_sha256=sha(ROOT/'protocol.json'),source_check=source_check,
        all_execution_source_unchanged=all(r['unchanged'] for r in source_check.values()),
        runtime=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__),
        total_optimizer_updates=sum(v['updates'] for v in summary.values()),
        total_sample_presentations=sum(v['sample_presentations'] for v in summary.values()),
        unique_historical_training_rows=2016,external_confirmatory_rows=672,
        network_initialization_seeds=[1257101],new_physical_GS=0,
        fitting_wall_seconds=sum(j['wall_seconds'] for arm in summary.values() for j in arm['jobs'].values())))
    evidence=dict(path=str(ROOT/'comparison.json'),sha256=sha(ROOT/'comparison.json'))
    records_checks={k:dict(passed=v,reason=('Fixed criterion met.' if v else 'At least one fixed inequality or evidence availability condition failed.'),evidence=evidence) for k,v in checks.items()}
    write(ROOT/'value_gate.json',dict(passed=all(checks.values()),checks=records_checks,
        scope='EXP125R2 empirical value and sample-weight subgate; parent mathematical/protection gate also required',
        protocol='research/EXP125R2/VALUE_PROTOCOL.md',protocol_sha256=sha('research/EXP125R2/VALUE_PROTOCOL.md'),
        new_physical_GS=0,stage_B_authorized=False,stage_C_authorized=False,
        limitations=['All training and confirmation histories have been seen in earlier project research.',
            'Only selected actions have factual outcomes; no T counterfactual physical ranking.',
            'Offline presentation and optimizer counts are not new physical experience.']))
    lines=['# EXP125R2：固定四组价值结果','',f"自动预测门槛：**passed={all(checks.values())}**。新增物理GS=0，未授权阶段B/C。",
        '', '| 组 | 主历史V MAE | 主历史Q MAE | 主历史V RMSE | 外部V MAE | 外部Q MAE | 裁剪比例 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,v in summary.items():
        s=v['paired_history']['all'];e=v['external_history']['all']
        lines.append(f"| {arm} | {s['value']['MAE']:.6f} | {s['selected_q']['MAE']:.6f} | {s['value']['RMSE']:.6f} | {e['value']['MAE']:.6f} | {e['selected_q']['MAE']:.6f} | {v['gradient_clip_fraction']:.3%} |")
    for scope,label in (('paired_history','主历史'),('external_history','外部历史')):
        base=summary['D'][scope]['all']['past_reward_mean_baseline']
        lines.append(f"\n{label}因果均值基线 MAE={base['MAE']:.6f}，RMSE={base['RMSE']:.6f}。")
    lines+=['','## 逐轨迹V MAE','', '| 轨迹 | A | B | C | D | 因果均值 |','|---|---:|---:|---:|---:|---:|']
    for job in JOBS:
        values=[summary[a]['jobs'][job]['all']['value']['MAE'] for a in ARMS]
        base=summary['D']['jobs'][job]['all']['past_reward_mean_baseline']['MAE']
        lines.append('| '+job+' | '+' | '.join(f'{v:.6f}' for v in values+[base])+' |')
    for scope,label in (('paired_history','主历史'),('external_history','冻结外部历史')):
        lines+=['',f'## {label}期限及压力结果','',
            '| 子集 | 组 | 数量 | V MAE | V RMSE | V bias | Q MAE | Q RMSE | Q bias |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for subset,title in (('last8','最后8GS'),('last32','最后32GS'),('cpu_overload','CPU负载率>1'),('severe_backlog','严重积压')):
            for arm in ARMS:
                v=summary[arm][scope][subset]
                if not v['count']:
                    lines.append(f'| {title} | {arm} | 0 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |')
                else:
                    metrics=[v[k][m] for k in ('value','selected_q') for m in ('MAE','RMSE','bias')]
                    lines.append(f'| {title} | {arm} | {v["count"]} | '+' | '.join(f'{x:.3f}' for x in metrics)+' |')
            v=summary['D'][scope][subset]
            if v['count']:
                b=v['past_reward_mean_baseline'];metrics=[b[m] for _ in range(2) for m in ('MAE','RMSE','bias')]
                lines.append(f'| {title} | 因果均值 | {v["count"]} | '+' | '.join(f'{x:.3f}' for x in metrics)+' |')
    lines+=['','完整末8/32、压力、期限分组、每周期权重、参数变化、Q和逐种子结果见comparison.json；不能只引用总体MAE。',
        '', '未通过项目：'+', '.join(k for k,v in checks.items() if not v),
        '', 'A/B/C/D共享相同旧真实经验和优化预算；仅1个固定配对critic随机初始化seed1257101，多个历史行为种子不等于多初始化模型验证。差异不能证明新的部署或时机动作获得真实E2E收益。']
    doc=Path('research/EXP125R2');doc.mkdir(parents=True,exist_ok=True)
    (doc/'VALUE_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(dict(passed=all(checks.values()),failures=[k for k,v in checks.items() if not v],physical_GS=0)),flush=True)

if __name__=='__main__':main()
