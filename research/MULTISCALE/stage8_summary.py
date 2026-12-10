"""Strict independent evidence review: no sampled proxy promotion to exact 7200s."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import math


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return None


def lines(path):
    try:return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]
    except (OSError,ValueError):return []


def analyze_seed(root:Path,seed:int,gs:int=336):
    report=read(root/f'seed_{seed}_summary.json') or {}
    train=lines(root/f'seed_{seed}_train.jsonl')
    evaluations=lines(root/f'seed_{seed}_eval.jsonl')
    updates=lines(root/f'seed_{seed}_updates.jsonl')
    valid=[r for r in train if isinstance(r.get('reward_sampled'),(float,int)) and math.isfinite(r['reward_sampled'])]
    risk=[r for r in train if r.get('risk')]
    tid={r.get('trajectory') for r in train}
    times=[r.get('gs') for r in train]
    correct=times==list(range(len(train))) and len(tid)==(gs//168)
    model=report.get('counts',{})
    evals={str(i):[r for r in evaluations if r.get('checkpoint')==i and r.get('timing_mode','learned')=='learned' and r.get('deployment_mode','current')=='current'] for i in (0,168,336)}
    def avg(rows,key):
        vals=[r[key] for r in rows if isinstance(r.get(key),(int,float)) and math.isfinite(r[key])]
        return sum(vals)/len(vals) if vals else None
    holdout={k:dict(rows=len(v),valid=sum(x.get('reward_sampled') is not None for x in v),
                    reward=avg(v,'reward_sampled'),mean_e2e=avg(v,'e2e_sampled')) for k,v in evals.items()}
    keep=[r for r in evaluations if r.get('checkpoint')==gs and r.get('timing_mode')=='always_keep']
    initial_d=[r for r in evaluations if r.get('checkpoint')==gs and r.get('deployment_mode')=='initial']
    fixed_keep=dict(valid=sum(r.get('reward_sampled') is not None for r in keep),
         mean_reward=avg(keep,'reward_sampled'),mean_e2e=avg(keep,'e2e_sampled'))
    fixed_d=dict(valid=sum(r.get('reward_sampled') is not None for r in initial_d),
         mean_reward=avg(initial_d,'reward_sampled'),mean_e2e=avg(initial_d,'e2e_sampled'))
    low=holdout['0'];end=holdout[str(gs)];
    comparative=bool(low['rows'] and end['rows'] and low['valid']>=.75*low['rows']
        and end['valid']>=.75*end['rows'] and low['reward'] is not None
        and end['reward'] is not None and low['mean_e2e'] is not None and end['mean_e2e'] is not None)
    improved=(comparative and end['reward']>low['reward'] and end['mean_e2e']<low['mean_e2e'])
    operational=(report.get('status')=='complete_sampled_objective' and len(train)==gs
                 and correct and all(model.get(k,0)>0 for k in ('D','S','T')))
    return dict(seed=seed,requested=gs,observed=len(train),trajectories=sorted(tid),
        real_network_optimizers=model,valid_sampled_rewards=len(valid),
        abstained_samples=len(risk),valid_fraction=len(valid)/len(train) if train else 0,
        physical_sample_seconds=sum(r.get('probe_seconds',0.) for r in train),
        original_full_clock_seconds_exactly_simulated=0,
        holdout=holdout,matched_always_keep_sampled=fixed_keep,matched_initial_D_sampled=fixed_d,
        raw_training_reward=avg(valid,'reward_sampled'),
        independent_sampled_holdout_comparable=comparative,
        sampled_independent_improvement=bool(improved),
        low_error_macro_certified=False,
        **{"7200s_real_queue_continuity_verified":False},
        operational_168_336_sampled_pass=operational,
        **{"7200s_scientific_acceptance":False},
        discarded_fake_raw_7200_labels=all(r.get('reward_raw_full_7200') is None for r in train),
        updates=len(updates),status=report.get('status','missing'))


def summarize(root,gs=336,seeds=(20261113,20261117)):
    cal=read(root/'calibration.json')
    seed_results=[analyze_seed(root/f'seed_{s}',s,gs) for s in seeds]
    cal_results=(cal or {}).get('cases',[])
    cal_ok=bool(cal_results and all(
        x.get('error_mean_seconds') is not None for x in cal_results)
        and all(x.get('duration_seconds')==192 for x in cal_results))
    sampled_smoke=all(x['operational_168_336_sampled_pass'] for x in seed_results)
    improved=all(x['sampled_independent_improvement'] for x in seed_results)
    return dict(kind='strict_sampled_two_timescale_validation',seeds=seed_results,
        calibration_192s_executed=cal_ok,
        original_network_sampled_training_336s_done=sampled_smoke,
        original_network_independent_sampled_improved_both=improved,
        true_7200s_long_physical_accuracy_certified=False,
        true_7200s_D_T_reward_verified=False,
        **{"168_336_exact_continuous_joint_training_converged":False},
        five_seed_5040GS_ready=False,
        production_promotion_allowed=False,
        scientific_conclusion=('Sampled objective passed a limited engineering smoke only; '
             'the skipped 7200s physical intervals have unknown queues, tail delay and reward. '
             'Do not claim continuous full-physical 168/336GS convergence.'),
        unresolved=['Full-7200s exact high-load calibration unavailable',
                    'Non-regenerative skipped intervals cannot be certified from cold-start probes',
                    'D/T contribution requires paired fixed-S/KEEP counterfactual evaluation',
                    'Sampled-score improvements are not proven actual long-macro returns'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gs',type=int,choices=(168,336),default=336)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report=summarize(a.root,gs=a.gs)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='seeds'},ensure_ascii=False,indent=2))
    if not report['original_network_sampled_training_336s_done']:
        raise SystemExit(2)

if __name__=='__main__':main()
