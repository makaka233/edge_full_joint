"""Posthoc factual-return/critic-target audit; no optimizer or physical work.

Run only after all four paired historical replays have completed. This script
does not change a learner, a prediction, a threshold, or the empirical gate.
It reports continuous target errors, not a selected good/bad-target cutoff.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_ROOT=Path('runs/results/EXP125R2/value_replay_v2')
JOBS=[f'train.{a}.{s}' for a in ('A','B','C') for s in (20320111,20320112)]
ARMS=('A','B','C','D')
GAMMA=.99
WORLD_LENGTH=168
BLOCK_SIZE=8


def read_rows(path):
    with gzip.open(path,'rt',encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete_returns(predictions,world_length=WORLD_LENGTH,gamma=GAMMA):
    """Recompute labels only from already completed segments' actual rho."""
    result={};pending=[];closed=set()
    for row in predictions:
        if not pending:
            if row['world'] in closed or row['period']!=1:raise ValueError('Invalid segment start')
        elif row['world']!=pending[0]['world']:raise ValueError('Missing true segment terminal')
        if row['period']!=len(pending)+1:raise ValueError('Noncontiguous actual decision periods')
        pending.append(row)
        if bool(row['terminal'])!=(row['period']==world_length):raise ValueError('Wrong physical endpoint')
        if row['terminal']:
            carry=0.
            for actual in reversed(pending):
                carry=float(actual['rho'])+gamma*carry
                result[(actual['world'],actual['period'])]=carry
            closed.add(row['world']);pending=[]
    if pending:raise ValueError('No full-return label for an unfinished segment')
    return result


def enrich_targets(audits,updates,truth,world_length=WORLD_LENGTH,block_size=BLOCK_SIZE,gamma=GAMMA):
    """Attach posthoc truth and verify the exact bootstrap-error identity."""
    boundaries={(r['world'],r['period']):r for r in updates}
    result=[];seen=set();identity_error=0.
    for item in audits:
        world=item['world'];period=int(item['period']);h=int(item['observed_through'])
        key=(world,period,h)
        if key in seen:raise ValueError('Repeated presentation identity')
        seen.add(key)
        if not (1<=period<=h<=world_length and h%block_size==0):raise ValueError('Bad observed frontier')
        fresh=period>h-block_size
        if fresh!=(item['previous_target'] is None):raise ValueError('Fresh/retained target identity mismatch')
        prefix=h-period+1
        if int(item['prefix_steps'])!=prefix:raise ValueError('Incorrect actual observed prefix length')
        update=boundaries[(world,h)]
        bootstrap=float(update['metrics']['bootstrap'])
        next_truth=0. if h==world_length else truth[(world,h+1)]
        target=float(item['target']);actual=truth[(world,period)]
        error=target-actual
        expected=(gamma**prefix)*(bootstrap-next_truth)
        identity_error=max(identity_error,abs(error-expected))
        if not math.isclose(error,expected,rel_tol=1e-9,abs_tol=1e-8):
            raise ValueError('Target differs from observed-credit plus frontier-bootstrap identity')
        weight=float(item['loss_weight']);raw=float(item['raw_squared_error_coefficient_per_head'])
        if not (math.isfinite(weight) and math.isfinite(raw) and weight>0 and raw>0):
            raise ValueError('Invalid recorded loss coefficient')
        result.append(dict(world=world,period=period,observed_through=h,
            remaining=world_length-period+1,block_position=(period-1)%block_size+1,
            observed_prefix_steps=prefix,fresh=fresh,terminal_target=h==world_length,
            target=target,factual_return=actual,error=error,loss_weight=weight,
            raw_squared_error_coefficient_per_head=raw,bootstrap=bootstrap,
            factual_return_after_frontier=next_truth,bootstrap_error=bootstrap-next_truth))
    for (world,h) in boundaries:
        if sum(r['world']==world and r['observed_through']==h for r in result)!=h:
            raise ValueError('Incomplete observed-prefix presentation records')
    return result,identity_error


def error_summary(rows):
    if not rows:return dict(count=0,verified=False)
    error=np.asarray([r['error'] for r in rows],dtype=np.float64)
    result=dict(count=len(rows),verified=True,
        unique_decision_records=len({(r.get('job'),r['world'],r['period']) for r in rows}),
        MAE=float(np.abs(error).mean()),RMSE=float(np.sqrt(np.square(error).mean())),
        bias=float(error.mean()),max_abs_error=float(np.abs(error).max()))
    boot=np.asarray([not r['terminal_target'] for r in rows],dtype=bool)
    for key,name in (('loss_weight','nominal'),('raw_squared_error_coefficient_per_head','raw_squared_error_coefficient')):
        weights=np.asarray([r[key] for r in rows],dtype=np.float64);mass=float(weights.sum())
        result[name]=dict(total_mass=mass,bootstrap_target_mass=float(weights[boot].sum()),
            bootstrap_target_mass_fraction=float(weights[boot].sum()/mass),
            weighted_absolute_error_mass=float(np.dot(weights,np.abs(error))),
            weighted_squared_error_mass=float(np.dot(weights,np.square(error))),
            weighted_MAE=float(np.dot(weights,np.abs(error))/mass),
            weighted_RMSE=float(np.sqrt(np.dot(weights,np.square(error))/mass)),
            weighted_bias=float(np.dot(weights,error)/mass))
    return result


def split_summary(rows):
    return dict(all_presentations=error_summary(rows),
        fresh=error_summary([r for r in rows if r['fresh']]),
        retained_from_previous_updates=error_summary([r for r in rows if not r['fresh']]),
        at_true_terminal=error_summary([r for r in rows if r['terminal_target']]),
        before_true_terminal=error_summary([r for r in rows if not r['terminal_target']]))


def grouped(rows,key):
    return {str(value):split_summary([r for r in rows if r[key]==value]) for value in sorted({r[key] for r in rows})}


def analyze(root):
    # Refuse partial panels. No partial result may change the experiment design.
    required=[root/f'{arm}.{job}'/'summary.json' for arm in ARMS for job in JOBS]
    missing=[str(p) for p in required if not p.exists()]
    if missing:raise FileNotFoundError('All four paired replays must be complete before audit: '+str(missing))
    arms={};identities={};input_hashes={}
    for arm in ARMS:
        allrows=[];jobs={};bootstrap_records=[];max_identity_error=0.;max_saved_truth_error=0.
        for job in JOBS:
            directory=root/f'{arm}.{job}'
            names=('predictions.jsonl.gz','target_revisions.jsonl.gz','updates.jsonl.gz')
            for name in names:input_hashes[str(directory/name)]=sha(directory/name)
            predictions=read_rows(directory/names[0]);audits=read_rows(directory/names[1]);updates=read_rows(directory/names[2])
            if len(predictions)!=336 or len(updates)!=42 or len(audits)!=3696:raise ValueError('Unexpected fixed replay budget')
            truth=complete_returns(predictions)
            identity=[(r['world'],r['period'],r['rho'],r['action']) for r in predictions]
            if arm=='A':identities[job]=identity
            elif identity!=identities[job]:raise ValueError('Actual historical experience differs across arms')
            max_saved_truth_error=max(max_saved_truth_error,max(abs(truth[(r['world'],r['period'])]-r['factual_return']) for r in predictions))
            rows,err=enrich_targets(audits,updates,truth)
            if max_saved_truth_error>1e-8:raise ValueError('Saved factual-return label differs from reconstructed actual rho')
            max_identity_error=max(max_identity_error,err)
            jobs[job]=split_summary(rows)
            for row in rows:row['job']=job
            allrows.extend(rows)
            for update in updates:
                world=update['world'];h=update['period'];expected=0. if h==WORLD_LENGTH else truth[(world,h+1)]
                bootstrap=float(update['metrics']['bootstrap'])
                bootstrap_records.append(dict(job=job,world=world,observed_through=h,
                    remaining_after_frontier=WORLD_LENGTH-h,bootstrap=bootstrap,
                    factual_return_after_frontier=expected,error=bootstrap-expected,
                    terminal=h==WORLD_LENGTH))
        arms[arm]=dict(**split_summary(allrows),jobs=jobs,
            by_observed_through=grouped(allrows,'observed_through'),
            by_remaining=grouped(allrows,'remaining'),by_8GS_position=grouped(allrows,'block_position'),
            by_remaining_range={f'{lo}_{hi}':split_summary([r for r in allrows if lo<=r['remaining']<=hi])
                for lo,hi in ((1,8),(9,32),(33,80),(81,168))},
            by_observed_through_and_8GS_position={str(h):grouped([r for r in allrows if r['observed_through']==h],'block_position')
                for h in range(BLOCK_SIZE,WORLD_LENGTH+1,BLOCK_SIZE)},
            frontier_bootstraps=bootstrap_records,
            bootstrap_error_identity_max_abs=max_identity_error,
            saved_full_return_reconstruction_max_abs=max_saved_truth_error,
            optimizer_updates=len(bootstrap_records),unique_historical_records=len(identities)*336,
            sample_presentations=len(allrows))
    return dict(experiment='EXP125R2',new_physical_GS=0,new_optimizer_updates=0,
        method='Posthoc continuous target-error statistics against completed factual returns; no fitted threshold or changed gate.',
        arms=arms,input_sha256=input_hashes,script_sha256=sha(__file__),
        interpretation=[
            'Fresh and retained are sample presentations, not independent new physical events.',
            'For lambda=1 every nonterminal target error equals gamma**prefix_steps times the observed-frontier bootstrap error.',
            'A nonterminal bootstrap-target mass fraction is not a fraction proven wrong: continuous weighted MAE/RMSE quantify its actual error.',
            'Raw squared-error coefficients are pre-clipping/Adam loss coefficients, not measured optimizer influence.',
            'Exact terminal labels do not establish accurate earlier bootstrap targets or successful state-residual learning.',
            'These factual returns follow recorded changing behavior, not current-policy or unexecuted-action counterfactual values.'])


def write_report(result,root,document):
    root.mkdir(parents=True,exist_ok=True)
    output=root/'target_audit.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    lines=['# EXP125R2：长期目标与真实后继回报审计','',
        '仅对已完成的四组历史回放做事后统计。新增物理GS=0，新增优化步=0，不修改原门槛、不选择新的误差阈值。',
        '', '| 组 | fresh目标MAE | 旧经验修订目标MAE | 全部目标MAE | 名义权重加权MAE | 原单位损失系数加权MAE | 最终目标最大误差 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,r in result['arms'].items():
        a=r['all_presentations']
        lines.append(f"| {arm} | {r['fresh']['MAE']:.6f} | {r['retained_from_previous_updates']['MAE']:.6f} | {a['MAE']:.6f} | {a['nominal']['weighted_MAE']:.6f} | {a['raw_squared_error_coefficient']['weighted_MAE']:.6f} | {r['at_true_terminal']['max_abs_error']:.3g} |")
    lines+=['','| 组 | 非终止目标的名义损失权重比例 | 非终止目标的原单位损失系数比例 | bootstrap误差恒等式最大误差 |',
        '|---|---:|---:|---:|']
    for arm,r in result['arms'].items():
        a=r['all_presentations']
        lines.append(f"| {arm} | {a['nominal']['bootstrap_target_mass_fraction']:.3%} | {a['raw_squared_error_coefficient']['bootstrap_target_mass_fraction']:.3%} | {r['bootstrap_error_identity_max_abs']:.3g} |")
    lines+=['', '完整分组见`'+str(output).replace('\\','/')+'`：每个已观察边界、真实剩余周期、8GS内位置及边界×位置；同时保留fresh/旧经验、bias、RMSE、逐轨迹统计和每次边界的bootstrap预测。',
        '', '在本轮lambda=1下，目标误差满足：`G_prefix − G_full = gamma^(已观察周期数) × (V_target(真实边界后继) − G_full(边界后继))`。脚本逐条核对，而非仅比较总体Loss。真正168周期终点没有bootstrap，其完整目标误差应仅剩浮点误差。',
        '', '非终止目标占用的权重比例不等于“错误目标比例”；没有事后挑选严重误差阈值。连续加权MAE/RMSE记录这些系数实际对应多少目标误差，原单位系数仍不等同于裁剪和Adam之后的实际参数影响。',
        '', '若目标误差及其加权误差仍大，可确认critic仍在反复拟合不准确的边界bootstrap；若完整目标已经准确而预测仍差，仅能把问题进一步缩小到有限优化机会、表示/残差拟合或历史分布变化，不能单凭本表证明其中某一项是唯一根因。必须与预测和冻结残差诊断联合解释。',
        '', '本结果不证明T动作排序正确，也不授权物理验证或长训。']
    document.parent.mkdir(parents=True,exist_ok=True)
    document.write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--document',type=Path,default=Path('research/EXP125R2/TARGET_AUDIT.md'))
    args=p.parse_args();result=analyze(args.root);write_report(result,args.root,args.document)
    print(json.dumps(dict(completed='target_audit',output=str(args.root/'target_audit.json'),new_physical_GS=0,new_optimizer_updates=0)))


if __name__=='__main__':main()
