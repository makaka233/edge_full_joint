"""Frozen attribution of the centered p=.25 deployment and original cold scheduler at 0/64 GS."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from scripts import exp115_parallel,exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES,SEEDS
from .opportunity import csv_rows,write_json
from .prior_free_initial import sha,csv_read

METRICS=('mean_ms','reward','p99_ms','fee','severe','censored','dropped','terminal')


def simulate(job):
    case,seed,checkpoints,root,out=job
    torch.set_num_threads(1);native.install('multi')
    cf={};md={}
    for g in (0,64):
        p=checkpoints/'snapshots'/str(seed)/f'{g}.pt'
        md[g]=json.loads(p.with_suffix('.json').read_bytes())
        assert sha(p)==md[g]['checkpoint_sha256'] and md[g]['counts']['T']==0 and md[g]['counts']['T_decisions']==0
        assert md[g]['deployment_specification']['centered_initial_scores'] and md[g]['deployment_specification']['initial_active_probability']==.25
        cf[g],_=restored(p)
        assert cf[g].hashes()==md[g]['hashes']
    src=root/'prior_free_initial'/f'{case}_{seed}_prior_free_center25_cold'
    original=json.loads((src/'summary.json').read_bytes());rr=csv_read(src/'windows.csv')
    assert original['windows']==sha(src/'windows.csv')
    expected=[(int(r['period']),int(r['requests']),r['trace'],r['external']) for r in rr]
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    case_seed,idx,_=CASES[case];demand=exp115_train.make_case(case_seed,'test',idx,h=168)
    dirs=[]
    for dg,sg in ((0,0),(64,0),(0,64),(64,64)):
        dest=out/f'{case}_{seed}_D{dg}_S{sg}';dest.mkdir(parents=True,exist_ok=True)
        # Recreate the same non-D/S learner state for each cell before donor replacement.
        ck=checkpoints/'snapshots'/str(seed)/'0.pt';learner,_=restored(ck)
        learner.d=cf[dg].d;learner.s=cf[sg].s
        h=learner.hashes()
        assert h['D']==md[dg]['hashes']['D'] and all(h[k]==md[sg]['hashes'][k] for k in ('S_online','S_target'))
        assert all(h[k]==md[0]['hashes'][k] for k in ('baseline','T','T_target'))
        temp=learner.s.online.cold_temperature;sstate=native.digest(learner.s.state_dict())
        with TemporaryDirectory(dir=dest) as tmp,patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
            native.ROOT=Path(tmp)
            run=physical_evaluation(learner,demand,candidate,periods=16,policy='keep')
        assert learner.hashes()==h and native.digest(learner.s.state_dict())==sstate
        rows=run['rows'];keys=[(r['period'],r['requests'],r['trace_sha256'],ext) for r,ext in zip(rows,run['external_step_hashes'],strict=True)]
        assert keys==expected and run['trace_hash']==original['trace'] and run['new_T_updates']==0 and not run['train']
        assert len({r['active_matrix'] for r in rows})==1 and [r['action'] for r in rows]==['BOOTSTRAP']+['KEEP']*15
        m=run['metrics'];stats=dict(reward=m['reward'],mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],fee=m['total'],
                    severe=m['severe'],censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'])
        if dg==sg==0:
            for k in METRICS:np.testing.assert_allclose(stats[k],original[k],atol=1e-10,rtol=1e-11)
        windows=[dict(period=r['period'],requests=r['requests'],reward_raw=r['reward_raw'],mean_ms=1000*r['e2e_penalized'],
                censored=r['censored'],drops=r['drops'],holding=r['holding_cost'],switch=r['switch_cost'],
                backlog_in=r['backlog_in'],backlog_out=r['backlog_out'],matrix=r['active_matrix'],
                external=ext,trace=r['trace_sha256']) for r,ext in zip(rows,run['external_step_hashes'],strict=True)]
        csv_rows(dest/'windows.csv',windows)
        write_json(dest/'summary.json',dict(case=case,seed=seed,d_gs=dg,s_gs=sg,temperature=temp,requests=m['requests'],
                  stage26_replicas=sum(x.bit_count() for x in bytes.fromhex(rows[0]['active_matrix'])[26*4:27*4]),
                  opening_replicas=sum(x.bit_count() for x in bytes.fromhex(rows[0]['active_matrix'])),
                  matrix=rows[0]['active_matrix'],D_sha256=md[dg]['checkpoint_sha256'],S_sha256=md[sg]['checkpoint_sha256'],
                  S_full_state=sstate,weights=h,trace=run['trace_hash'],window_sha256=sha(dest/'windows.csv'),**stats))
        dirs.append(dest)
    return [str(p) for p in dirs]


def summarize(out):
    vals=[];effects=[]
    for c in ('923','924'):
        for seed in SEEDS:
            grid={}
            for dg,sg in ((0,0),(64,0),(0,64),(64,64)):
                p=out/f'{c}_{seed}_D{dg}_S{sg}';x=json.loads((p/'summary.json').read_bytes());grid[dg,sg]=x
                assert x['window_sha256']==sha(p/'windows.csv')
                windows=csv_read(p/'windows.csv')
                rewards=np.array([float(q['reward_raw']) for q in windows])
                x['worst_reward']=float(rewards.min()); x['q25_window_reward']=float(np.quantile(rewards,.25))
                x['peak_backlog']=max(int(q['backlog_out']) for q in windows)
                vals.append({k:x[k] for k in ('case','seed','d_gs','s_gs','temperature','requests','opening_replicas','stage26_replicas',*METRICS,'worst_reward','q25_window_reward','peak_backlog','window_sha256')})
            a,b,h,z=[grid[key] for key in ((0,0),(64,0),(0,64),(64,64))]
            assert a['matrix']==h['matrix'] and b['matrix']==z['matrix']
            assert a['fee']==h['fee'] and b['fee']==z['fee']
            for k in METRICS:
                sign=1 if k=='reward' else -1
                d_first=(b[k]-a[k])*sign;d_second=(z[k]-h[k])*sign
                s_first=(h[k]-a[k])*sign;s_second=(z[k]-b[k])*sign
                total=(z[k]-a[k])*sign
                d_avg=(d_first+d_second)/2;s_avg=(s_first+s_second)/2
                assert abs(total-d_avg-s_avg)<1e-7
                effects.append(dict(case=c,seed=seed,metric=k,total_gain=total,D_given_S0=d_first,S_given_D64=s_second,
                                S_given_D0=s_first,D_given_S64=d_second,D_order_average=d_avg,S_order_average=s_avg,
                                D_fraction_total=d_avg/total if abs(total)>1e-12 else None,
                                S_fraction_total=s_avg/total if abs(total)>1e-12 else None,interaction=d_second-d_first))
    csv_rows(out/'cells.csv',vals);csv_rows(out/'effects.csv',effects)
    lines=['# 双中心 p=.25，0 至 64 GS 的 D 与 S 时延归因','','在历史需求 923、924 的前 16 个连续窗独立执行 16 次冻结物理评估，末尾保留 8 秒结算。每种子配对交换完整 D 与完整 S，保留原冷调度器温度与历史，T 始终保持开场实际部署。正数表示时延降低，单位为毫秒。', '',
        '| 需求 | 种子 | D0/S0 | D64/S0 | D0/S64 | D64/S64 | 总降幅 | D 两顺序平均 | S 两顺序平均 | D 占比 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    es=[x for x in effects if x['metric']=='mean_ms']
    for x in es:
        sub=[r['mean_ms'] for r in vals if r['case']==x['case'] and r['seed']==x['seed']]
        lines.append(f'| {x["case"]} | {x["seed"]} | '+' | '.join(f'{q:.2f}' for q in sub+[x['total_gain'],x['D_order_average'],x['S_order_average']])+f' | {x["D_fraction_total"]:.1%} |')
    lines+=['','| 需求 | 种子 | 先换 D | 再换 S | 先换 S | 再换 D |','|---|---:|---:|---:|---:|---:|']
    for x in es:
        lines.append(f'| {x["case"]} | {x["seed"]} | '+' | '.join(f'{x[n]:.2f}' for n in ('D_given_S0','S_given_D64','S_given_D0','D_given_S64'))+' |')
    means={k:sum(v[k] for v in es)/len(es) for k in ('total_gain','D_order_average','S_order_average')}
    lines+=['',f'四组等权平均，总降幅 {means["total_gain"]:.2f} ms。D 两条替换顺序的平均贡献为 {means["D_order_average"]:.2f} ms（占平均总降幅 {means["D_order_average"]/means["total_gain"]:.1%}），S 为 {means["S_order_average"]:.2f} ms。', '',
            'S 的替换同时包含由物理反事实标签拟合的打分器和原有冷启动温度从 0.5 至 0 的变化。双中心 p=.25 臂取消了 D 的启发式读出与物理辅助更新，D 使用原始收益的策略梯度训练，保留合法部署约束。这里的归因针对各模块整体的冻结行为，顺序平均把交互各分一半。各需求仅含一个连续轨迹，效果不能直接外推到正式训练或新需求。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'verification.json',dict(cells=16,windows=256,holdouts='historical 923/924',mean_gain_positive=means,
                manifest={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='verification.json' and p.suffix in ('.csv','.md','.json','.py')}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training',type=Path,default=Path('/tmp/prior_free_centered'))
    p.add_argument('--root',type=Path,default=Path('/tmp/paired_dispatch'));p.add_argument('--output',type=Path,default=Path('/tmp/paired_dispatch/prior_free_centered_swaps'))
    p.add_argument('--workers',type=int,default=2,choices=(1,2));p.add_argument('--summary-only',action='store_true');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if not a.summary_only:
        prepare()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(simulate,[(c,s,a.training.resolve(),a.root.resolve(),out) for c in ('923','924') for s in SEEDS]))
    summarize(out)


if __name__=='__main__':
    main()
