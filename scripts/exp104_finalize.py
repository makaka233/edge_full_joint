"""Validate and archive EXP104 completed evidence without any physical execution."""
import sys
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import torch
from scripts import exp104_run as run


def main():
    torch.set_num_threads(1)
    p=run.read(run.ROOT/'protocol.json');run.verify(p)
    receipt=run.read(run.ROOT/'completion_receipt.json');b=run.budget()
    assert receipt['status']=='completed_stopped_after_A'
    assert b['attempted']==b['completed']==344 and b['tail_completed']==184
    assert (b['D'],b['baseline'],b['S'],b['T'])==(21,21,1344,0)
    assert not (run.ROOT/'models/B.last.pt').exists()
    L,state=run.load(p,'A.last');initial,source=run.load(p,'initial')
    assert run.digest(state['state']['t'])==run.digest(source['state']['t'])
    assert all(L.hashes()[k]!=initial.hashes()[k] for k in ('D','baseline','S_online'))
    trains=[run.read(f) for f in sorted((run.ROOT/'episodes').glob('A.train.*.json'))]
    assert len(trains)==21
    for z in trains:
        assert len(z['rows'])==8 and z['true_terminal'] and not z['bootstrap_used'] and z['T_frozen']
        assert z['changes']['s_updates_this_episode']==64
        assert all(row['score_deadline']==row['end']+8 for row in z['rows'])
        assert max(row['conservation_error'] for row in z['rows'])<1e-6
        assert max(row['capacity_error'] for row in z['rows'])<1e-6
    z=run.read(run.ROOT/'episodes/A_eval.2h.json');m=z['metrics']
    ref=run.read(run.SOURCE/'episodes/eval.0.initial.2h.json')
    arrivals=lambda a:[[q[k] for k in ('id','arrival','service','access')] for q in a['ledger']]
    assert arrivals(z)==arrivals(ref) and len(z['ledger'])==90130
    assert z['full_evaluation_state_preserved'] and z['full_DS_frozen']
    assert abs(sum(r['reward_raw'] for r in z['rows'])-m['reward_sum'])<1e-9
    for metric,field,count in [('task_e2e','task_completed_sum','completed'),('task_penalized','penalized_sum','requests')]:
        assert abs(m[field]/m[count]-m[metric])<1e-12
    assert abs(np.percentile([v for r in z['rows'] for v in r['penalized_delays']],99)-m['p99'])<1e-12
    tms=[v['metrics'] for v in trains]
    summary=dict(requests=sum(v['requests'] for v in tms),completed=sum(v['completed'] for v in tms),
        completed_delay_sum=sum(v['task_completed_sum'] for v in tms),penalized_delay_sum=sum(v['penalized_sum'] for v in tms),
        reward_sum=sum(v['reward_sum'] for v in tms),
        **{k:sum(v[k] for v in tms) for k in ('censored','dropped','terminal','severe','holding','switch','initial','total')})
    summary['task_e2e']=summary['completed_delay_sum']/summary['completed']
    summary['task_penalized']=summary['penalized_delay_sum']/summary['requests']
    run.write(run.ROOT/'training_summary.json',summary)
    manifest={}
    for folder in ('models','episodes','prefix'):
        for f in sorted((run.ROOT/folder).glob('*')):
            if f.is_file():manifest[str(f)]=dict(bytes=f.stat().st_size,sha256=run.sha(f),upload=False)
    run.write(run.ROOT/'local_manifest.json',manifest)
    run.write(run.ROOT/'completion_audit.json',dict(A_training_complete=True,A_evaluation_complete=True,A_pass=False,
        B_executed=False,from_scratch_executed=False,from_scratch_entry_implemented=False,
        T_full_state_unchanged=True,full_request_flow_identical=True,source_files_unchanged=True,
        complete_state_restore=True,all_jobs_exit_zero=True,physical_retry_gs=0,budget=b,
        reason='A task means +1.591570% exceed pre-registered1%; stop before B and large-entry implementation'))
    run.write(run.ROOT/'eta.json',dict(status='finished_after_A',remaining_authorized_work_gs=0,
        B_cancelled_gs=504,at=receipt['at'],note='Earlier ETA assumed both stages; A gate closed B'))
    run.report(p)
    path=run.DOC/'AI_RESEARCH_REVIEW.md'
    text=path.read_text(encoding='utf8')
    text=text.replace('阶段B直接调用EXP100的run_episode及ContinuousTiming：','阶段B已接通但未执行，原登记安排为调用EXP100的run_episode及ContinuousTiming：')
    text=text.replace('阶段B仅新增自己的167条事实经验','阶段B原计划新增自己的167条事实经验，本轮实际新增0条')
    text=text.replace('阶段A21×8+阶段B168训练，不把重复评价计为学习经验。','实际训练只有阶段A的21×8步；阶段B计划168步未执行，不把评价计为学习经验。')
    text=text.replace('若A/B均正面，仅实现下一阶段从零训练入口，不在本轮启动5040步或多种子长训。若阶段失败，明确停止，不新增算法或搜索权重。',
                      '阶段A未通过，因此没有进入阶段B，也没有触发从零完整交替训练入口的实现条件。本轮到此结束；未执行的504步后续计划不自动补跑。')
    text+='''
## 最终核验与结论边界

本轮不是只做诊断：已真实执行21个8步D/S训练回合和一次168步固定评价。新训练共80760个到达请求，训练完成任务加权E2E为404.9711 ms；训练期间censor/drop/terminal/severe均为0。不同训练回合需求不同，不能将该均值与固定评价均值直接相减称学习收益。

固定评价90130个请求全部完成，请求id、arrival、service和access逐条与旧成熟起点一致；请求级P99、Reward累计和以及两项均值已从原始样本/分子重新核对。完整账本已保存，本轮没有EXP103式的记录缺口。原始最差Reward为−5.374631，位于p155，未删峰。普通窗口末在途22个请求与真正8秒tail后残留0分别保留，不把自然在途当失败。

与成熟起点相比：平均时延+6.1659 ms（+1.5916%），P99由680.9356升至702.7599 ms（+3.2051%）；原Reward累计和由−690.905861变为−697.783853，下降0.9955%。总资源费用由43.245866降至40.009056（−7.4847%），后续switch减少8.8877%，实际布局变化仍为162次。费用降低不能抵消预登记时延稳定门槛失败。

与EXP102连续D/S更新及EXP103连续D-only相比，8步恢复后的评价分别快9.4607 ms和7.8435 ms，但本轮改变了训练回合组织和训练流，不能把改善量归因于bootstrap这一个因素。已验证独立8步从零训练有效，并不意味着成熟状态继续更新21个短回合必定保持同场景性能。

所有网络、target、优化器、Replay和随机状态按完整检查点恢复。阶段A后T完整状态与起点逐字段指纹相同；D、原基线和S在线参数均改变；评价完整学习状态不变。成熟源状态的SHA256为`2303ada8deff6d45d2e2a58bb44378db2d94825f7701c5f88aca2e19e6262cb0`；其余身份及本地大文件SHA256见protocol.json、restoration_audit.json、A_restore_audit.json与local_manifest.json。

正式运行前修正了新输出目录尚未创建的问题，发生在0物理步、0梯度阶段；preflight_protocol.json保留原登记草稿。此后烟测、正式训练及评价三个子进程均正常退出，未发生物理重试。原EXP093、EXP100、EXP102、EXP103成果只读保留，既有工作区修改未纳入本轮。

烟测给出的全计划预计结束区间为北京时间16:56–17:11；阶段A门槛未通过，程序于16:51:02提前停止。登记至停止6.84分钟不包含更早实现审核和后续归档。实际344步、184秒tail、2180121物理事件；剩余预算未继续消费。

**结论：本轮部分减轻了成熟D/S继续学习的退化，但没有证明两种已验证时域可组成稳定持续优化的D/S/T系统。失败发生在阶段A，而不是已检验后否定阶段B；阶段B与从零交替长训均尚未验证。** 保留既有成熟D/S和成熟T作为有效成果。本轮不再调整权重、冻结额外参数或换架构，也不启动新的诊断或长训。

最终报告及原始图可在零物理成本下重建：`C:\\tool\\python\\python.exe scripts/exp104_finalize.py`。预登记执行入口仍为`C:\\tool\\python\\python.exe scripts/exp104_run.py --phase all`，在当前完整缓存下只核对既有阶段并复现停止决定，不会启动阶段B。
'''
    path.write_text(text,encoding='utf8')
    final=run.ROOT/'final_receipt.json'
    if not final.exists():run.write(final,dict(status='finished_negative_A_gate',at=run.now().isoformat(),budget=b,registered_code='79f4c27',report=str(path)))
    print(json.dumps(dict(status='finished_negative_A_gate',budget=b,report=str(path)),ensure_ascii=False))


if __name__=='__main__':main()
