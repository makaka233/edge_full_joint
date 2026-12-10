"""Audit the existing original 74-feature T short-training trace, fail closed.

This reads the canonical from-zero historical 176 GS run; the original trainer
interleaves independent 8-GS D/S episodes with a continuous short-window T
trajectory. It is NOT the proposed 7200s multiscale joint trainer.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def _read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _jsonl(path: Path):
    if not path.exists(): return []
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def _number(v):
    try: return float(v) if math.isfinite(float(v)) else None
    except (TypeError, ValueError, OverflowError): return None


def audit(root: Path, seeds, *, expected_gs=176, raw_to: Path | None=None):
    if expected_gs < 8 or len(set(seeds)) != len(seeds):
        raise ValueError('Invalid requested audit')
    summaries=[]
    for seed in seeds:
        worker=root/'training'/'workers'/'paired'/str(seed)
        receipt=worker/'finished.json'
        if not receipt.exists():
            summaries.append(dict(seed=seed,status='missing_finished_receipt',accepted=False));continue
        meta=_read(receipt);counts=meta.get('counts',{})
        if meta.get('checkpoint_gs') != expected_gs or meta.get('stopped') is not False:
            summaries.append(dict(seed=seed,status='stopped_or_incomplete',receipt=meta,accepted=False));continue
        trace_files=sorted(worker.glob('timing.*.jsonl'))
        trajectories=[]
        for file in trace_files:
            records=_jsonl(file)
            rewards=[_number(r.get('reward_raw')) for r in records]
            delays=[_number(r.get('e2e_penalized')) for r in records]
            clean_reward=[r for r in rewards if r is not None]
            clean_delay=[v for v in delays if v is not None]
            periods=[r.get('period') for r in records]
            monotone=(len(periods)==len(set(periods)) and
                      all(isinstance(p,int) for p in periods) and
                      all(a<b for a,b in zip(periods,periods[1:])))
            trajectories.append(dict(file=file.name,rows=len(records),
                unique_monotone_periods=monotone,raw_reward_count=len(clean_reward),
                e2e_penalized_count=len(clean_delay),
                reward_mean=fmean(clean_reward) if clean_reward else None,
                e2e_penalized_mean_ms=1000*fmean(clean_delay) if clean_delay else None,
                reward_min=min(clean_reward) if clean_reward else None,
                reward_max=max(clean_reward) if clean_reward else None,
                t_actions={a:sum(r.get('action')==a for r in records) for a in ['KEEP','REDEPLOY','BOOTSTRAP']}))
            if raw_to is not None:
                dest=raw_to/str(seed)/file.name;dest.parent.mkdir(parents=True,exist_ok=True)
                # Raw file is COPIED byte-for-byte; nothing is smoothed or concatenated.
                dest.write_bytes(file.read_bytes())
        ds=_jsonl(worker/'native.jsonl')
        tcount=int(counts.get('T',0));dcount=int(counts.get('D',0));scount=int(counts.get('S',0))
        accepted=bool(trajectories and tcount>0 and dcount>0 and scount>0 and
            all(t['rows']>0 and t['unique_monotone_periods'] and t['raw_reward_count']>0
                for t in trajectories))
        summaries.append(dict(seed=seed,status='native_original_74_smoke_complete' if accepted else 'missing_real_updates_or_rewards',
            accepted=accepted,checkpoint_gs=expected_gs,stopped=False,
            actual_network_updates=dict(D=dcount,S=scount,T=tcount),
            native_ds_independent_rows=len(ds),
            continuous_t_micro_trajectories=trajectories,
            full_7200s_multiscale_physics=False,independent_frozen_evaluation=False))
    return dict(kind='historical_original_74_dimensional_T_training_audit',
        seeds=summaries,complete_original_74_integration=all(s['accepted'] for s in summaries),
        new_multiscale_DST_convergence=False,physical_semantics='24s micro windows, independent 8GS DS and continuous 168 T',
        frozen_holdout_evaluation_completed=False,certified_7200_second_reward=False,
        caveat='Optimizer connectivity is not evidence of stable convergence or D/T contribution.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--raw-to',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261117])
    p.add_argument('--expected-gs',type=int,default=176)
    a=p.parse_args()
    result=audit(a.root,a.seeds,expected_gs=a.expected_gs,raw_to=a.raw_to)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(complete=result['complete_original_74_integration'],
        seeds=[{k:v for k,v in z.items() if k in ('seed','status','actual_network_updates')} for z in result['seeds']]),indent=2))
    if not result['complete_original_74_integration']:raise SystemExit(2)

if __name__=='__main__':main()
