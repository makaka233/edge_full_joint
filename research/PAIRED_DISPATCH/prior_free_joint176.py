"""Evaluate the registered 176-GS two-seed pilot on the same full historical demand."""
import argparse
import csv
import json
import shutil
import hashlib
import zipfile
from functools import lru_cache
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from edge_d.physical import hasharr
from edge_joint import matched_service as native
from scripts.exp115_train import make_case
from research.FACTUAL_DST import evaluate as frozen
from research.FACTUAL_DST.summarize import native_continuous_gs
from research.PAIRED_DISPATCH.prior_free_pilot import Job,evaluate
from scripts.prepare_joint_inputs import prepare

SEEDS=(20261113,20261117)
CASES=('923','924')
METRICS=('reward','mean_ms','p99_ms','fee','worst_reward','severe','censored','dropped','terminal','redeploy')


def read(p):
    return json.loads(p.read_text())


def csv_read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def store(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def equivalent(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return type(a) is type(b) and len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b


def assert_shared_prefix(pilot,reference,seed):
    checks={}
    for gs in (0,32,64):
        paths=[r/'snapshots'/str(seed)/f'{gs}.pt' for r in (pilot,reference)]
        a,b=(torch.load(p,map_location='cpu',weights_only=False) for p in paths)
        for name in ('original_counts','scales'):
            if not equivalent(a[name],b[name]):
                raise ValueError(f'Prior-free repeats differ in {name}, seed {seed} at GS {gs}')
        for name in ('d','s','t','gate','hashes','steps','s_actions','d_updates','value_updates',
                     'dopt','gopt','sreplay','drng','srng','offset','episodes','arm'):
            if not equivalent(a['state'][name],b['state'][name]):
                raise ValueError(f'Prior-free repeats differ in {name}, seed {seed} at GS {gs}')
        for ck in (a,b):
            arch=ck['state']['d_architecture']
            if arch['kind']!='prior-free-matrix' or arch['initial_active_probability']!=.5 or arch.get('centered_initial_scores',False) or ck.get('return_only_credit',False):
                raise ValueError('Mismatched registered prior-free initialization')
        checks[gs]=dict(current_sha256=frozen.checksum(paths[0]),earlier_sha256=frozen.checksum(paths[1]),
                        networks=a['state']['hashes'],counts=a['original_counts'],identical_inference_state=True,
                        independent_process_rng_equal=equivalent(a['state']['rng'],b['state']['rng']))
    return checks


def physical_source(root, earlier, native, historic, arm,seed,gs,case):
    key=f'{arm}_{seed}_{gs}_{case}'
    if arm=='prior_free' and gs==176:
        return root/'frozen_168'/key,root/'snapshots'/str(seed)/f'{gs}.pt'
    archive = earlier/'frozen_168' if arm=='prior_free' else historic
    weights = earlier if arm=='prior_free' else native
    return archive/key,weights/'snapshots'/str(seed)/f'{gs}.pt'


@lru_cache(maxsize=4)
def opening_identities(index):
    prior=native.ROOT
    try:
        with TemporaryDirectory() as tmp:
            native.ROOT=Path(tmp)
            case=make_case(20261113,'DS',index,8)
            env=native._world(case,native.read('runs/results/EXP112/protocol.json')['candidate'])
            identifiers=[]
            for i in range(8):
                batch=env.w.arrivals(24*i,24*(i+1),None)
                identifiers.append((len(batch),hasharr(batch)))
                if i<7:
                    env.w.advance()
                    env.w.t=(i+1)*24
            return case['id'],identifiers
    finally:
        native.ROOT=prior


def training_rows(root, arm, seed):
    collection={}
    run=root/'training'
    folder=run/'episodes'/'paired'/str(seed)/'training'
    logged_ds=[json.loads(line) for line in (run/'workers'/'paired'/str(seed)/'native.jsonl').read_text().splitlines()]
    for path in sorted(folder.glob('*.json')):
        if not (path.name.startswith('warmup_') or path.name.startswith('ds_')):
            continue
        result=read(path)
        for i,r in enumerate(result['rows']):
            gs=r['training_gs']
            if gs<=176:
                assert gs not in collection
                index=int(path.stem.rsplit('_',1)[1])
                if index<4:
                    case,batch=opening_identities(index)
                    assert result['meta']['case_id']==case and batch[i][0]==r['requests']
                    identity=batch[i][1]
                    where='regenerated for matching archived case, period and count'
                else:
                    item=logged_ds[(index-4)*8+i]
                    assert int(item['period'])==i+1 and item['requests']==r['requests']
                    assert np.isclose(item['reward_raw'],r['raw_reward'])
                    identity=item['trace_sha256']
                    where='recorded native physical row'
                collection[gs]=dict(arm=arm,seed=seed,gs=gs,phase='D/S',requests=r['requests'],
                                    raw=r['raw_reward'],mean_ms=r['penalized_e2e_ms'],censored=r['censored'],
                                    dropped=r['dropped'],action=r['action'],fee=r['holding_cost']+r['switch_or_initial_cost'],
                                    identity=identity,identity_source=where)
    timing=run/'workers'/'paired'/str(seed)/'timing.0.jsonl'
    for line in timing.read_text().splitlines():
        r=json.loads(line)
        gs=native_continuous_gs(0,r['period'])
        if gs<=176:
            assert gs not in collection
            collection[gs]=dict(arm=arm,seed=seed,gs=gs,phase='T',requests=r['requests'],raw=r['reward_raw'],
                                mean_ms=1000*r['e2e_penalized'],censored=r['censored'],dropped=r['drops'],
                                action=r['action'],fee=r['holding_cost']+r['switch_cost'],identity=r['trace_sha256'],identity_source='recorded native physical row')
    if set(collection)!=set(range(1,177)):
        raise ValueError(f'{arm}/{seed} training clock incomplete: {set(range(1,177))-set(collection)}')
    return [collection[k] for k in sorted(collection)]


def distance(a,b):
    x=int.from_bytes(bytes.fromhex(a),'big')
    y=int.from_bytes(bytes.fromhex(b),'big')
    return (x^y).bit_count()


def common_variation(seed,case,first,second,group,keys):
    a,b=[np.array([float(row['reward_raw']) for row in data]) for data in (first,second)]
    sd_a=float(a.std(ddof=1));sd_b=float(b.std(ddof=1))
    sd_delta=float((b-a).std(ddof=1))
    if min(sd_a,sd_b)<=0:
        raise ValueError('Correlation undefined for a constant physical trajectory')
    return dict(seed=seed,case=case,comparison=group,first=keys[0],second=keys[1],windows=len(a),
                raw_pearson=float(np.corrcoef(a,b)[0,1]),first_raw_sd=sd_a,second_raw_sd=sd_b,
                paired_delta_sd=sd_delta,ratio_to_first_sd=sd_delta/sd_a,ratio_to_second_sd=sd_delta/sd_b)


def summarize(a):
    root=a.root.resolve()
    metrics,changes,comparisons,training,training_stats=[],[],[],[],[]
    proof,states,series={},{},{}
    variation=[]
    for seed in SEEDS:
        worker=root/'training/workers/paired'/str(seed)
        clock=read(root/f'train_{seed}_process.json')
        original_clock=clock
        recovery=None
        if clock['exit_code'] != 0:
            recovery=read(root/f'recovery_{seed}.json')
            assert recovery['complete_repeat']
            worker=root/'retry/training/workers/paired'/str(seed)
            clock=read(root/f'retry_{seed}_process.json')
        finish=read(worker/'finished.json')
        if finish['stopped'] or finish['checkpoint_gs']!=176 or clock['exit_code']!=0:
            raise ValueError(f'Pilot stopped for {seed}')
        states[seed]=assert_shared_prefix(root,a.earlier,seed)
        ck=torch.load(root/'snapshots'/str(seed)/'176.pt',map_location='cpu',weights_only=False)
        if ck['original_counts']['T']<=0:
            raise ValueError('No timing learning during this purported joint pilot')
        (root/'frozen_168').mkdir(exist_ok=True)
        for arm in ('native','prior_free'):
            for gs in (64,176):
                for case in CASES:
                    source,path=physical_source(root,a.earlier,a.native,a.historical_frozen,arm,seed,gs,case)
                    s=read(source/'summary.json')
                    if (s['weights']!=frozen.checksum(path) or s['windows_sha256']!=frozen.checksum(source/'windows.csv')
                            or s['periods']!=168 or (s['seed'],s['gs'],s['case'])!=(seed,gs,case)):
                        raise ValueError(f'Invalid snapshot/window source {source}')
                    rows=csv_read(source/'windows.csv')
                    assert [int(r['period']) for r in rows]==list(range(1,169))
                    assert sum(int(r['requests']) for r in rows)==s['requests']
                    assert sum(float(r['reward_raw'])<=-20 for r in rows)==s['severe']
                    assert sum(int(r['censored']) for r in rows)==s['censored']
                    assert sum(int(r['drops']) for r in rows)==s['dropped']
                    assert np.isclose(min(float(r['reward_raw']) for r in rows),s['worst_reward'])
                    assert np.isclose(np.mean([float(r['reward_raw']) for r in rows]),s['reward'])
                    assert np.isclose(sum(float(r['holding_cost'])+float(r['switch_cost']) for r in rows),s['fee'])
                    assert np.isclose(sum(float(r['e2e_penalized'])*int(r['requests']) for r in rows)/s['requests']*1000,s['mean_ms'])
                    assert sum(r['action']=='REDEPLOY' for r in rows)==s['redeploy']
                    series[seed,case,gs,arm]=rows
                    key=f'{arm}_{seed}_{gs}_{case}'
                    if source.parent!=root/'frozen_168':
                        dest=root/'reused'/key
                        dest.mkdir(parents=True,exist_ok=True)
                        for name in ('summary.json','windows.csv'):
                            shutil.copyfile(source/name,dest/name)
                    proof[key]=dict(source_snapshot_sha256=s['weights'],summary_sha256=frozen.checksum(source/'summary.json'),
                                    windows_sha256=s['windows_sha256'],trace=s['trace'],external=s['external'],requests=s['requests'])
                    metrics.append(dict(seed=seed,case=case,gs=gs,arm=arm,**{k:s[k] for k in METRICS}))
        for case in CASES:
            reference=series[seed,case,64,'native']
            for gs in (64,176):
                for arm in ('native','prior_free'):
                    r=series[seed,case,gs,arm]
                    for left,right in zip(reference,r,strict=True):
                        if tuple(left[k] for k in ('period','requests','trace_sha256','external_sha256'))!=tuple(right[k] for k in ('period','requests','trace_sha256','external_sha256')):
                            raise ValueError('Unmatched exogenous fixed-demand comparison')
                variation.append(common_variation(seed,case,series[seed,case,gs,'native'],series[seed,case,gs,'prior_free'],
                                 'arms_at_same_checkpoint',(f'native_{gs}',f'prior_free_{gs}')))
                reference_policy=next(x for x in metrics if (x['seed'],x['case'],x['gs'],x['arm'])==(seed,case,gs,'native'))
                candidate=next(x for x in metrics if (x['seed'],x['case'],x['gs'],x['arm'])==(seed,case,gs,'prior_free'))
                bits=[distance(x['active_matrix'],y['active_matrix']) for x,y in zip(series[seed,case,gs,'prior_free'],series[seed,case,gs,'native'],strict=True)]
                arm_rows=series[seed,case,gs,'prior_free']
                old_rows=series[seed,case,gs,'native']
                tariff_change={k:sum(float(r[k]) for r in arm_rows)-sum(float(r[k]) for r in old_rows)
                               for k in ('holding_cost','switch_cost')}
                np.testing.assert_allclose(sum(tariff_change.values()),candidate['fee']-reference_policy['fee'],atol=1e-9)
                comparisons.append(dict(seed=seed,case=case,gs=gs,contrast='prior_free_minus_native',
                                        **{k:candidate[k]-reference_policy[k] for k in METRICS},opening_changed_slots=bits[0],
                                        candidate_opening_replicas=int(arm_rows[0]['active_matrix'],16).bit_count(),
                                        native_opening_replicas=int(old_rows[0]['active_matrix'],16).bit_count(),
                                        holding_fee_difference=tariff_change['holding_cost'],switch_fee_difference=tariff_change['switch_cost'],
                                        mean_changed_active_slots=float(np.mean(bits)),max_changed_active_slots=max(bits)))
            for arm in ('native','prior_free'):
                variation.append(common_variation(seed,case,series[seed,case,64,arm],series[seed,case,176,arm],
                                 'checkpoints_within_arm',(f'{arm}_64',f'{arm}_176')))
                low,high=[next(x for x in metrics if (x['seed'],x['case'],x['gs'],x['arm'])==(seed,case,g,arm)) for g in (64,176)]
                bits=[distance(x['active_matrix'],y['active_matrix']) for x,y in zip(series[seed,case,64,arm],series[seed,case,176,arm],strict=True)]
                changes.append(dict(seed=seed,case=case,arm=arm,contrast='176_minus_64',**{k:high[k]-low[k] for k in METRICS},
                                    opening_changed_slots=bits[0],mean_changed_active_slots=float(np.mean(bits))))
        lab={arm:training_rows(path,arm,seed) for arm,path in [('native',a.native),('prior_free',root)]}
        for x,y in zip(lab['native'],lab['prior_free'],strict=True):
            assert tuple(x[k] for k in ('gs','phase','requests','identity'))==tuple(y[k] for k in ('gs','phase','requests','identity'))
        for arm,data in lab.items():
            training.extend(data)
            for span,selected in [('1-64',data[:64]),('65-176',data[64:]),('1-176',data)]:
                worst=min(selected,key=lambda r:r['raw'])
                training_stats.append(dict(arm=arm,seed=seed,span=span,windows=len(selected),
                                           real_timing_windows=sum(r['phase']=='T' for r in selected),
                                           raw_reward=float(np.mean([r['raw'] for r in selected])),
                                           severe=sum(r['raw']<=-20 for r in selected),worst_reward=worst['raw'],worst_gs=worst['gs'],
                                           censored=sum(r['censored'] for r in selected),drops=sum(r['dropped'] for r in selected)))
        states[seed]['176']=dict(hash=frozen.checksum(root/'snapshots'/str(seed)/'176.pt'),counts=ck['original_counts'],
                                 elapsed_seconds=clock['elapsed_seconds'],first_attempt_seconds=original_clock['elapsed_seconds'],
                                 original_exit_code=original_clock['exit_code'],recovered=recovery is not None,
                                 finished=finish,boundary=read(worker/'budget_boundary.json'))
        if recovery is not None:
            states[seed]['176']['repeat_176_snapshot_sha256']=frozen.checksum(root/'retry/snapshots'/str(seed)/'176.pt')
            states[seed]['176']['repeat_receipt_sha256']=frozen.checksum(root/f'recovery_{seed}.json')
            states[seed]['176']['simulator_transition_records_retired']=recovery['cleanup']['retired_simulator_transition_records']
    for name,rows in [('frozen.csv',metrics),('endpoint_contrast.csv',comparisons),('phase_delta.csv',changes),
                      ('training_windows.csv',training),('training_spikes.csv',training_stats),('common_variation.csv',variation)]:
        csv_write(root/name,rows)
    lines=['# 去除 D 物理先验的 176 GS 联合先导','',
           '两名模型种子均从零训练，初始化正分概率为 0.5，保留原始 S 冷启动。每个种子前 64 窗训练 D/S，随后在真实联合阶段训练 T 并更新 D/S。'
           '固定对照始终使用同一个模型种子、同一检查点、同一条历史需求的 168 个连续物理窗口和 8 秒尾窗。对照为原生 direct-matrix。','',
           '| 种子 | 需求 | GS | 候选原始 Reward | 原生原始 Reward | 候选减原生 | 均值时延差（ms） | P99 差（ms） | 费用差 | 候选最差窗 Reward | 候选/原生 severe |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        match=[x for x in metrics if (x['seed'],x['case'],x['gs'])==(r['seed'],r['case'],r['gs'])]
        old=next(x for x in match if x['arm']=='native')
        new=next(x for x in match if x['arm']=='prior_free')
        lines.append(f"| {r['seed']} | {r['case']} | {r['gs']} | {new['reward']:.4f} | {old['reward']:.4f} | "
                     f"{r['reward']:+.4f} | {r['mean_ms']:+.2f} | {r['p99_ms']:+.2f} | {r['fee']:+.3f} | "
                     f"{new['worst_reward']:.3f} | {new['severe']}/{old['severe']} |")
    lines.extend(['','| 种子 | 训练臂 | 真实 GS 范围 | 最差窗原始 Reward | 发生 GS | Severe 窗数 | 未按评分期限完成的请求数 |',
                  '|---|---|---|---:|---:|---:|---:|'])
    for r in training_stats:
        if r['span']!='1-176':
            lines.append(f"| {r['seed']} | {r['arm']} | {r['span']} | {r['worst_reward']:.3f} | "
                         f"{r['worst_gs']} | {r['severe']} | {r['censored']} |")
    lines.extend(['','Severe 按原项目阈值计为单窗原始 Reward ≤ −20。frozen.csv 另列两臂每格的费用、重部署、截尾、丢弃与终端积压。'
                  'phase_delta.csv 列出 64→176 的真实变化，endpoint_contrast.csv 列出实际部署矩阵有多少阶段/主机位不同。'
                  '验收时逐窗匹配了需求流量和请求指纹。四份候选 64 GS 冻结结果只在两次独立运行的推断状态完全相同时复用，176 GS 均重新物理运行。'
                  '这两条需求此前已见，不能据此估计未见需求上的故障率或宣告训练收敛。'])
    same=[r for r in variation if r['comparison']=='arms_at_same_checkpoint']
    lines.extend(['','同种子、同需求与同检查点下，两训练臂在 168 个逐窗原始 Reward 上的 Pearson 相关系数范围为 '
                  f"{min(r['raw_pearson'] for r in same):.3f}–{max(r['raw_pearson'] for r in same):.3f}，"
                  f"配对差的标准差为原生单臂标准差的 {min(r['ratio_to_first_sd'] for r in same):.1%}–"
                  f"{max(r['ratio_to_first_sd'] for r in same):.1%}。common_variation.csv 也列出同臂跨检查点的对应量。"
                  '这些描述量衡量共同波动，不识别由环境导致的方差份额。'])
    if any(states[s]['176']['recovered'] for s in SEEDS):
        lines.extend(['','种子17的第一次进程已写完全部训练窗口和 176 GS 快照，随后在冻结结算期间收到 SIGKILL。'
                      '单工人从零重演，核对既有快照、优化器与所有已结算物理行后，补齐全部 96 个后续冻结窗口。'
                      f"重演在冻结后续窗开始前检查了模拟器临时经验列表，清理条目数为 {states[20261117]['176']['simulator_transition_records_retired']}。" ])
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    store(root/'verification.json',dict(physical=proof,completed=states,frozen_cells=len(metrics),
          measured_new_episodes=4,measured_new_frozen_windows=672,full_horizon_windows=len(metrics)*168,
          training_cases_and_windows_matched=2*176,training_recorded_request_fingerprint_pairs=2*144,
          warmup_pairs_reconstructed_from_registered_case_and_matched_counts=2*32,reused_64_only_after_full_inference_state_identity=True))


def pack(root):
    files={}
    include=('registration.json','summary.csv','frozen.csv','endpoint_contrast.csv','phase_delta.csv',
             'training_windows.csv','training_spikes.csv','common_variation.csv','verification.json','RESULTS.md',
             'independent_training_spike_check.csv')
    for name in include:
        if (root/name).is_file():
            files[name]=root/name
    for group in ('reused','frozen_168','snapshots'):
        for p in (root/group).rglob('*'):
            if p.is_file() and p.suffix in ('.csv','.json','.pt') and not any(part.startswith('tmp') for part in p.relative_to(root).parts):
                files[str(p.relative_to(root))]=p
    for pattern in ('train_*process.json','retry_*process.json','recovery_*.json','train_*.log','retry_*.log'):
        for p in root.glob(pattern):
            files[p.name]=p
    for seed in SEEDS:
        for prefix in ('','retry/'):
            worker=root/prefix/'training/workers/paired'/str(seed)
            for name in ('initial.json','started.json','finished.json','progress.json','budget_boundary.json',
                         'timing.0.jsonl','native.jsonl','post_budget.0.jsonl','updates.jsonl','online_timing.jsonl','pairs.0.jsonl'):
                p=worker/name
                if p.is_file():
                    files[str(p.relative_to(root))]=p
    package=Path(__file__).parent
    for name in ('prior_free_joint176.py','prior_free_joint176_protocol.json','prior_free_recover176.py','prior_free_joint_check.py'):
        files['source/research/PAIRED_DISPATCH/'+name]=package/name
    target=root/'pilot_evidence.zip'
    temp=target.with_suffix('.partial')
    digest={}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(files.items()):
            raw=p.read_bytes()
            z.writestr(name,raw)
            digest[name]=hashlib.sha256(raw).hexdigest()
        z.writestr('SHA256SUMS.json',json.dumps(digest,indent=2))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in digest.items())
    temp.replace(target)
    store(root/'archive_verification.json',dict(sha256=frozen.checksum(target),bytes=target.stat().st_size,
          payload_files=len(digest),all_payload_checksums_verified=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('evaluate','summarize'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--earlier',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--historical-frozen',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS,help='Evaluate one completed training seed')
    parser.add_argument('--jobs',type=int,choices=(1,2),default=2)
    a=parser.parse_args()
    if a.phase=='evaluate':
        prepare()
        out=a.root/'frozen_168'
        out.mkdir(exist_ok=True)
        jobs=[Job(a.root.resolve(),out.resolve(),'prior_free',s,176,c,168) for s in ([a.seed] if a.seed is not None else SEEDS) for c in CASES]
        with ProcessPoolExecutor(max_workers=a.jobs,initializer=frozen._worker_init) as workers:
            list(workers.map(evaluate,jobs))
    else:
        prepare()
        native.install('multi')
        summarize(a)
        pack(a.root.resolve())


if __name__=='__main__':
    main()
