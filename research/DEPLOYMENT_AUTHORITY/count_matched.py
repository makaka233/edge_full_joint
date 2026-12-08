"""Compare trained placement with GS0 rank at the trained opening replica count."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack,nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.D_LEARNED.policy import decode_scores
from research.S_LATENCY.dispatch import DispatchWeights,policy_context
from research.PAIRED_DISPATCH.prior_free_initial import csv_read,sha
from research.PAIRED_DISPATCH.opportunity import write_json,csv_rows
from scripts import exp115_train,exp115_parallel
from scripts.prepare_joint_inputs import prepare


PROTOCOL=Path(__file__).with_name('count_matched_protocol.json')
LEGACY_PROBE_AMPLITUDE=.6


def get(path):
    return json.loads(path.read_bytes())


def choose_threshold(env,rank,target):
    """The count is monotone in the rank cutoff because coverage order stays fixed."""
    rank=rank.astype(np.float64)
    levels=np.unique(rank)[::-1]
    cuts=np.r_[np.nextafter(levels[0],np.inf),(levels[:-1]+levels[1:])/2,
               np.nextafter(levels[-1],-np.inf)]
    def at(i):
        matrix=decode_scores(env,rank-cuts[i]).matrix
        return matrix,float(cuts[i])
    low,high=0,len(cuts)-1
    while low<high:
        i=(low+high)//2
        if at(i)[0].sum()<target:low=i+1
        else:high=i
    alternatives=[at(i) for i in {low,max(0,low-1)}]
    return min(alternatives,key=lambda entry:(abs(int(entry[0].sum())-target),int(entry[0].sum())))


def lock(root,out,expected_probe):
    native.install('multi');torch.set_num_threads(1)
    cfg=native.read('runs/results/EXP112/protocol.json')['candidate']
    spec=get(PROTOCOL)
    cells=[];sources={}
    for seed in spec['model_seeds']:
        models={};weights={}
        source=root/'training/workers/paired'/str(seed)/'return_deployment_updates.jsonl'
        actual=[json.loads(line) for line in source.read_text().splitlines() if line]
        if [x['gs'] for x in actual] != [32,64] or any(x.get('perturbation',LEGACY_PROBE_AMPLITUDE)!=expected_probe for x in actual):
            raise ValueError(f'Unexpected measured training amplitude for seed {seed}')
        sources[str(seed)]=dict(training_updates_sha256=sha(source),amplitudes=[x.get('perturbation',LEGACY_PROBE_AMPLITUDE) for x in actual])
        for gs in (0,64):
            ck=root/'snapshots'/str(seed)/f'{gs}.pt'
            metadata=get(ck.with_suffix('.json'));weights[gs]=sha(ck)
            assert metadata['checkpoint_sha256']==weights[gs] and metadata['return_only_credit']
            saved=torch.load(ck,map_location='cpu',weights_only=False)
            if (not saved['return_only_credit'] or saved.get('return_probe_amplitude',LEGACY_PROBE_AMPLITUDE)!=expected_probe
                    or metadata.get('return_probe_amplitude',LEGACY_PROBE_AMPLITUDE)!=expected_probe):
                raise ValueError(f'Snapshot does not match the requested probe amplitude: {ck}')
            models[gs],_=restored(ck)
            assert models[gs].d.specification()['centered_initial_scores']
            assert models[gs].d.specification()['initial_active_probability']==.25
            assert models[gs].hashes()==metadata['hashes']
        for case,(ds,split,ix,horizon) in spec['demands'].items():
            with TemporaryDirectory(dir=out) as tmp:
                native.ROOT=Path(tmp)
                env=native._world(exp115_train.make_case(ds,split,ix,h=horizon),cfg);env.w.t=0
                with torch.no_grad():
                    trained=decode_scores(env,models[64].d(env).numpy()).matrix
                    initial=models[0].d(env).numpy().reshape(trained.shape)
                np.testing.assert_array_equal(initial,(models[0].d.cell_bias-models[0].d.finish).detach().numpy())
                reference,delta=choose_threshold(env,initial,int(trained.sum()))
                trained_count=int(trained.sum()); initial_count=int(reference.sum())
                for arm,mat,gs in [('trained',trained,64),('initial_rank',reference,0)]:
                    cells.append(dict(case=case,seed=seed,arm=arm,gs=gs,weights=weights[gs],target=trained_count,
                        installed=int(mat.sum()),signed_count_difference=initial_count-trained_count,
                        matrix=matrix_hex(mat),stage_counts=mat.sum(axis=1).astype(int).tolist(),
                        absolute_finish=float(models[gs].d.finish.item()+(delta if gs==0 else 0)),
                        differed_cells=int(np.count_nonzero(trained!=reference)),
                        changed_stages_replica_count=int((trained.sum(axis=1)!=reference.sum(axis=1)).sum())))
    write_json(out/'locked_matrices.json',dict(protocol_sha256=sha(PROTOCOL),cells=cells,
            measured_probe_amplitude=expected_probe,sources=sources,registration_sha256=sha(out/'registration.json')))
    return cells


def run(job):
    root,out,archive,c=job
    native.install('multi');torch.set_num_threads(1)
    archive_cell=archive/f'original_physical_{c["seed"]}_64_{c["case"]}'
    signed=get(archive_cell/'summary.json')
    assert sha(archive_cell/'windows.csv')==signed['windows_sha256']
    signed_rows=csv_read(archive_cell/'windows.csv')[:16]
    src=root/'snapshots'/str(c['seed'])/f'{c["gs"]}.pt'
    assert sha(src)==c['weights']
    learner,_=restored(src);model_before=learner.hashes()
    ds,split,ix,horizon=get(PROTOCOL)['demands'][c['case']]
    demand=exp115_train.make_case(ds,split,ix,h=horizon)
    cfg=native.read('runs/results/EXP112/protocol.json')['candidate']
    expected=np.unpackbits(np.frombuffer(bytes.fromhex(c['matrix']),dtype=np.uint8)).reshape(28,32).astype(bool)
    with TemporaryDirectory(dir=out) as tmp,ExitStack() as stack:
        native.ROOT=Path(tmp)
        stack.enter_context(patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()))
        stack.enter_context(patch.object(learner.s,'observe_dispatch',None))
        stack.enter_context(policy_context(learner,DispatchWeights()))
        transform=None if c['arm']=='trained' else lambda e,m,p:expected
        result=physical_evaluation(learner,demand,cfg,periods=16,policy='keep',placement_transform=transform)
    assert learner.hashes()==model_before and not result['train'] and result['new_T_updates']==0
    rows=[]
    for r,e,b in zip(result['rows'],result['external_step_hashes'],signed_rows,strict=True):
        assert (r['period'],r['requests'],r['trace_sha256'],e)==(int(b['period']),int(b['requests']),b['trace_sha256'],b['external_sha256'])
        assert r['active_matrix']==c['matrix'] and r['action']==('BOOTSTRAP' if r['period']==1 else 'KEEP')
        rows.append(dict(period=r['period'],requests=r['requests'],raw_reward=r['reward_raw'],mean_ms=1000*r['e2e_penalized'],
                fee=r['holding_cost']+r['switch_cost'],censored=r['censored'],drops=r['drops'],ending_backlog=r['backlog_out'],
                active_matrix=r['active_matrix'],trace=r['trace_sha256'],external=e))
    folder=out/f'{c["case"]}_{c["seed"]}_{c["arm"]}';folder.mkdir(exist_ok=True)
    csv_rows(folder/'windows.csv',rows)
    m=result['metrics'];a=dict(**c,reward=m['reward'],mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],
                       fee=m['total'],severe=m['severe'],censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'],
                       trace=result['trace_hash'],windows_sha256=sha(folder/'windows.csv'),requests=m['requests'],
                       known_full_demand_windows_sha256=signed['windows_sha256'])
    write_json(folder/'summary.json',a)
    return a


def summarize(out):
    locked=get(out/'locked_matrices.json');assert locked['protocol_sha256']==sha(PROTOCOL)
    merged=[];pairs=[]
    for c in locked['cells']:
        folder=out/f'{c["case"]}_{c["seed"]}_{c["arm"]}'
        x=get(folder/'summary.json'); merged.append(x)
        assert x['windows_sha256']==sha(folder/'windows.csv') and all(x[k]==v for k,v in c.items())
    for x in merged:
        if x['arm']!='trained':continue
        y=next(r for r in merged if r['case']==x['case'] and r['seed']==x['seed'] and r['arm']=='initial_rank')
        assert x['trace']==y['trace'] and x['requests']==y['requests']
        metrics=('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal')
        pairs.append(dict(case=x['case'],seed=x['seed'],requests=x['requests'],trained_count=x['installed'],
             matched_count=y['installed'],different_cells=x['differed_cells'],stages_with_changed_copy_count=x['changed_stages_replica_count'],
             **{f'trained_{k}':x[k] for k in metrics},**{f'initial_rank_{k}':y[k] for k in metrics},
             **{f'delta_{k}':x[k]-y[k] for k in metrics},shared_request_trace=x['trace'],
             trained_windows_sha256=x['windows_sha256'],initial_rank_windows_sha256=y['windows_sha256']))
    amplitude=locked.get('measured_probe_amplitude',LEGACY_PROBE_AMPLITUDE)
    lines=[f'# 相同实际副本数下的冻结部署对照（训练扰动幅度 {amplitude:.2f}）','',
           '这是主评估以外的事后机制诊断。每个模型种子在同一开场分别使用已训练 64 GS 的真实矩阵，以及仅校准阈值的同种子 GS0 随机排序。校准只读取可安装副本数，所有矩阵在执行前锁定。两臂保持开局部署，用固定因果物理调度器运行相同前 16 个连续窗口，按真实 8 秒尾部结算。', '',
           '| 需求 | 种子 | 双方副本数 | 训练 / 初始排序均时延 ms | 训练 / 初始排序 P99 ms | 训练 / 初始排序总费用 | 原始 Reward 变化 | 不同部署格数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in sorted(pairs,key=lambda x:(x['case'],x['seed'])):
        lines.append(f'| {q["case"]} | {q["seed"]} | {q["trained_count"]} / {q["matched_count"]} | {q["trained_mean_ms"]:.2f} / {q["initial_rank_mean_ms"]:.2f} | {q["trained_p99_ms"]:.2f} / {q["initial_rank_p99_ms"]:.2f} | {q["trained_fee"]:.4f} / {q["initial_rank_fee"]:.4f} | {q["delta_reward"]:+.5f} | {q["different_cells"]} |')
    means={k:float(np.mean([q['delta_'+k] for q in pairs])) for k in ('mean_ms','p99_ms','reward','fee')}
    lines+=['',f'四组等权，训练版减去匹配初始排序后的平均时延差为 {means["mean_ms"]:+.2f} ms，P99 差为 {means["p99_ms"]:+.2f} ms，原始 Reward 差为 {means["reward"]:+.5f}，费用差为 {means["fee"]:+.4f}。',
            '', '同一总副本数下，训练版在各阶段之间重新分配了副本，也更换了宿主。该对照可测两者合计产生的布局差异。完整 168 窗的主检验另行报告。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    csv_rows(out/'pairs.csv',pairs)
    write_json(out/'verification.json',dict(arms=len(merged),physical_windows=16*len(merged),
            protocol_sha256=sha(PROTOCOL),locked_sha256=sha(out/'locked_matrices.json'),paired_sha256=sha(out/'pairs.csv'),
            measured_probe_amplitude=amplitude,
            matched_cases=sum(x['trained_count']==x['matched_count'] for x in pairs)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/tmp/prior_free_return'))
    p.add_argument('--reference',type=Path,default=Path('/tmp/deployment_authority/return_validation'))
    p.add_argument('--output',type=Path,default=Path('/tmp/deployment_authority/return_count_matched'))
    p.add_argument('--expected-probe-amplitude',type=float,default=LEGACY_PROBE_AMPLITUDE)
    p.add_argument('--workers',type=int,default=2,choices=(1,2));p.add_argument('--summary-only',action='store_true');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if not a.summary_only:
        registration=out/'registration.json'
        if registration.exists() and get(registration).get('expected_probe_amplitude',LEGACY_PROBE_AMPLITUDE)!=a.expected_probe_amplitude:
            raise ValueError('Distinct perturbation treatments require separate output directories')
        write_json(registration,dict(get(PROTOCOL),expected_probe_amplitude=a.expected_probe_amplitude,
                                     matrix_protocol_sha256=sha(PROTOCOL)))
        prepare()
        cells=lock(a.root.resolve(),out,a.expected_probe_amplitude)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(run,[(a.root.resolve(),out,a.reference.resolve(),c) for c in cells]))
    summarize(out)
