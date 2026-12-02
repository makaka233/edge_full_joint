"""Bounded EXP108 model-factor evaluation and exact physical intervention."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
from functools import partial
import json
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp107_engine as prior
from edge_joint.adaptive_storage import random_state, restore_random, run_lock
from edge_joint.versioned_timing import VersionedTransition

c = prior.c
physics = prior.physical
ROOT = Path('runs/results/EXP108')
DOC = Path('research/EXP108')
SOURCE = Path('runs/results/EXP107/seed20261113')
BASE = '20cfbc204fbaf5e8d6b1e8eec80874ef3718517d'
COMBINATIONS = {'A': ('best', 'best'), 'B': ('best', 'last'),
                'C': ('last', 'best'), 'D': ('last', 'last')}


def source_model(ds_name, t_name):
    old = c.read(SOURCE.parent / 'protocol.json')
    engine = prior.Engine(SOURCE, old, SOURCE.parent)
    rng = random_state()
    try:
        learners, checkpoint = engine.load(ds_name)
        if t_name != ds_name:
            other, _ = engine.load(t_name)
            learners.t.restore(other.t.state())
        assert learners.t.arm == 'B' and learners.t.lam == 1
        assert learners.t.online.encoder[0].in_features == 54
        return learners, checkpoint
    finally:
        restore_random(rng)


def audit():
    ROOT.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for path in sorted((SOURCE / 'models').glob('*.pt')):
        model, checkpoint = source_model(path.stem, path.stem)
        state = model.state()
        # source_model preserves the caller RNG after validating restoration internally.
        state['rng'] = checkpoint['state']['rng']
        assert c.digest(state) == c.digest(checkpoint['state'])
        inventory[path.stem] = dict(path=str(path), sha256=c.sha(path), hashes=model.hashes(),
            counts=model.counts(), full_state_roundtrip=True,
            optimizers={name: len(opt.state) for name, opt in [('D',model.dopt),('baseline',model.gopt),('S',model.s.optimizer),('T',model.t.optimizer)]},
            validation=checkpoint.get('validation'), job=checkpoint.get('job'))
    best, _ = source_model('best', 'best')
    last, _ = source_model('last', 'last')
    assert best.t.scales == last.t.scales
    old = c.read(SOURCE / 'episodes/test.0.last.json')
    metric_names = ('task_e2e','task_penalized','reward_sum','p99','completed_p99','severe','censored','dropped','terminal','changes','holding','switch','initial','total')
    comparisons = {}
    for name in ('test.0.last','test.0.2h','val.altT.0','val.altDS.0','val.altDS.1','val.altT.1'):
        z = c.read(SOURCE / f'episodes/{name}.json')
        comparisons[name] = {k: z['metrics'][k] for k in metric_names}
    rows = old['rows']
    q_audit = []
    max_error = 0.
    for row in rows[1:]:
        obs = [*row['timing_observation'], (169-row['period'])/167]
        assert len(obs) == 54
        q_last = last.t.act(obs, 0)[1]
        q_best = best.t.act(obs, 0)[1]
        max_error = max(max_error, max(abs(a-b) for a,b in zip(q_last,row['q_centered'])))
        assert int(np.argmax(q_last)) == row['t_action']
        q_audit.append(dict(period=row['period'],last=q_last,best_on_last_state=q_best,
                            last_action=row['t_action'],best_action=int(np.argmax(q_best))))
    assert max_error <= 1e-6
    row = rows[18]
    requests = [q for q in old['ledger'] if row['start'] <= q['arrival'] < row['end']]
    assert len(requests) == row['requests']
    score_sum = sum(q['finish']-q['arrival'] if q['finish'] is not None and q['finish'] <= row['score_deadline'] else row['score_deadline']-q['arrival']+10 for q in requests)
    assert np.isclose(score_sum, sum(row['penalized_delays']))
    logs = physics.rows_read(SOURCE / 'updates/T.alt.1.jsonl')
    assert len(logs) == 334
    version = last.t.current_version
    current = [t for t in last.t.replay.data if t.ds_version == version]
    assert len(current) == 167
    assert all(list(log['sampled_versions']) == [version] for log in logs)
    population = [log['eligible_unique_transitions'] for log in logs]
    replay = dict(current_version=version,current_unique=167,updates=334,
        stale_version_sample_draws=0,min_eligible=min(population),max_eligible=max(population),
        updates_with_fewer_than64_unique=sum(n<64 for n in population),
        first_log=logs[0],last_log=logs[-1],sample_draws=sum(len(log['indices']) for log in logs),
        distinct_sampled_indices=len({i for log in logs for i in log['indices']}),
        note='Valid current-version sampling with replacement. Repeated draws do not add state coverage.')
    extracted = []
    for r in rows[13:23]:
        z = {k:r[k] for k in ('period','start','end','score_deadline','reward_raw','t_action','q_centered','requests','censored','backlog_in','backlog_out','demand_rate','hot_service','candidate_matrix','active_matrix','timing_audit','released_cohorts','credit_available_micro')}
        z['cpu_work'] = [v['work_pending'] for v in r['cpu']]
        z['link_work'] = sum(v['work_pending'] for v in r['wired'])
        z['replicas'] = r['stage_replicas']
        extracted.append(z)
    out = dict(complete=True,physical_gs=0,new_gradients=0,inventory=inventory,
        comparisons=comparisons,Q_reproduction_max_error=max_error,Q_rows=q_audit,
        last_T_replay=replay,anomaly_rows=extracted,
        cohort19=dict(arrivals=len(requests),arrival_start=432,arrival_end=456,deadline=464,
            penalized_delay_sum=score_sum,credit_release_period=20,credit_available_micro=480,
            completed_after_window=sum(q['finish'] is not None and q['finish']>456 for q in requests),
            censored=row['censored'],reward=row['reward_raw']),
        full_old_opening_snapshot_available=False,
        saved_latest_state=c.read(SOURCE/'states/current.json'))
    c.write(ROOT/'zero_audit.json',out)
    return out


def register():
    path = ROOT/'protocol.json'
    if path.exists():
        return c.read(path)
    evidence = audit()
    old = c.read(SOURCE.parent/'protocol.json')
    cases = {'failure': c.read(SOURCE/'episodes/test.0.last.json')['case']}
    used = set()
    def visit(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in ('population','scene','decoder','decoder_key') and isinstance(item,int): used.add(item)
                visit(item)
        elif isinstance(value,list):
            for item in value: visit(item)
    for name in ('protocol.json','learning_plan.json','case_registry.json'):
        for file in ROOT.parent.glob('EXP*/'+name): visit(c.read(file))
    for part in ('diagnostic','confirmation'):
        keys = {k:c.r.stable_seed('EXP108-v1',part,k) for k in ('population','scene','decoder')}
        assert not used.intersection(keys.values())
        used.update(keys.values())
        cases[part] = dict(id='EXP108.'+part,seed=20261113,part=part,index=0,slots=168,split='holdout',**keys)
    inputs = {}
    files = list((SOURCE/'models').glob('*.pt')) + [SOURCE.parent/'protocol.json',SOURCE/'states/current.pkl',SOURCE/'states/current.json',SOURCE/'updates/T.alt.1.jsonl']
    files += [SOURCE/f'episodes/{name}.json' for name in ('test.0.last','test.0.2h','val.altT.0','val.altDS.0','val.altDS.1','val.altT.1','T.alt.1')]
    files += [SOURCE.parent/'seed20261117/models/last.pt']
    for file in files: inputs[str(file)] = dict(sha256=c.sha(file),bytes=file.stat().st_size)
    dependencies = dict(old['dependencies'])
    for file in ('scripts/exp108_run.py',): dependencies[file] = c.sha(file)
    p = dict(experiment='EXP108',base=BASE,branch='exp108-seed13-reliability-repair',
        candidate=old['candidate'],DS_execution_identity=old['DS_execution_identity'],sampling_mode='current_version',
        physical_limit=2500,cases=cases,combinations=COMBINATIONS,inputs=inputs,dependencies=dependencies,
        planned_diagnostic_gs=1548,
        matrix='failure A/B/C new; D and lastDS2h reused; bestDS2h new. diagnostic A/B/C/D and lastDS2h new. Total9*168=1512.',
        opening=dict(period=19,prefix_steps=18,branch_decisions=8,settlement_ordinary_steps=1,branch_end=27,
            continuation='same frozen last greedy policy from p20 onwards; natural state-specific actions',
            reason='cohort19 anomaly, first changed demand slot; specified before new physics',
            tail=0,scoring='intervened cohorts19..26 at absolute deadlines; cohort18 separately; cohort27 not mature'),
        conditional_repair_budget=dict(training=168,confirmation_three_policies=504,optional_seed17=168,total_with_diagnostic=2388),
        repair_gate='same-direction T or DS effects on both diagnostic cases, physical intervention consistent, concrete mechanism; otherwise stop. One factor, register before repair training; no best-to-last relabeling.',
        inference='A=bestDS/bestT B=bestDS/lastT C=lastDS/bestT D=lastDS/lastT. Experimental interpretation of unspecified A/B/C/D in user task.',
        contrasts='DS under bestT=C-A; DS under lastT=D-B; T under bestDS=B-A; T under lastDS=D-C; interaction=D-C-B+A',
        success='independent confirmation both request-weighted means <=1.01 sameDS2h; reliability not worse; changes/switch strictly less,total no higher',
        retries='all attempts counted; no automatic retry; resume only exact checkpoint and unchanged dependencies',
        registered=c.now().isoformat())
    c.write(path,p)
    DOC.mkdir(parents=True,exist_ok=True)
    (DOC/'PROTOCOL.md').write_text('''# EXP108 预登记

基准20cfbc204fbaf5e8d6b1e8eec80874ef3718517d。旧模型、Replay、优化器、账本只读。

任务未展开A/B/C/D定义，本轮采用A=best D/S+best T，B=best D/S+last T，C=last D/S+best T，D=last D/S+last T。全部T为54维原归一化效用，关闭探索。D/S参数及训练规则保持源契约。

先完成零GS恢复、请求批次、Q输出与版本采样审计。随后先评价失败场景A/B/C及bestDS2h，复用原D和lastDS2h；再评价一个新诊断场景A/B/C/D及lastDS2h，共1512新增GS。所有场景种子在protocol.json一次封存，独立确认场景此时只登记键。

重放失败场景p1–18，保存p19动作前完整物理状态。原档没有此状态快照，不能声称与不存在的旧快照逐字节比对；必须逐步核对原请求流、布局、动作、Q、积压和资源账，再验证新快照保存/恢复完整指纹。两臂只在p19分别KEEP/R，此后同一冻结last贪心续策。比较19–26八步，额外普通p27用于释放cohort26的截止信用，不加tail，p27不混入八步收益。共36GS。

诊断合计1548GS。只有跨两个场景的方向、同状态干预和具体机制一致才登记一次修复。可用修复训练168GS，同流独立确认原last/修复/2h三条504GS；若涉及Seed17共用机制另最多168GS。合计上限2388，硬上限2500，剩余仅必要失败恢复，不自动重试。不因没有正结果加点或调参。

分别报告C-A、D-B、B-A、D-C与交互D-C-B+A。它们是完整策略对照，后续物理状态自然不同。同状态K/R只解释当前唯一候选与指定续策。独立确认沿两项1%、可靠性不恶化、变化与switch下降且总费不增验收。未满足修复条件时结束并如实报告。

入口为 C:\\tool\\python\\python.exe scripts/exp108_run.py --phase all。report仅汇总，resume只接受可恢复边界，所有失败与尝试量保留。原始图不平滑、不裁剪，按场景断线，并含需求、动作、实际变化和CPU积压。
''',encoding='utf8')
    return p


def verify(p):
    for file,sha in p['dependencies'].items(): assert c.sha(file)==sha,file
    for file,meta in p['inputs'].items(): assert c.sha(file)==meta['sha256'],file


def result(p,name):
    if name=='failure.D': return c.read(SOURCE/'episodes/test.0.last.json')
    if name=='failure.2h': return c.read(SOURCE/'episodes/test.0.2h.json')
    return c.read(ROOT/f'episodes/{name}.json')


@contextmanager
def physical_io(p,engine,job):
    saved={k:getattr(physics,k) for k in ('ROOT','charge','record_gradient','append','Transition')}
    physics.ROOT=ROOT
    physics.charge=lambda run,period,start,tail=0,**kw:engine.charge(p,run,period,start,tail,**kw)
    def append(path,z):
        if Path(path).parent.name=='node_dispatch': z['choices'].clear()
        else: saved['append'](path,z)
    physics.append=append
    model,_=source_model('last','last')
    physics.Transition=partial(VersionedTransition,ds_version=model.t.current_version)
    try: yield
    finally:
        for key,value in saved.items(): setattr(physics,key,value)


def replay(p,engine):
    job='opening'
    saved=ROOT/'states/opening19.pkl'
    if saved.exists():
        state=physics.load_state(saved,p)
    else:
        model,_=source_model('last','last')
        state=physics.initial(p,model,p['cases']['failure'])
        with physical_io(p,engine,job): physics.execute(p,state,'prefix',18)
        physics.save_state(saved,state,p)
    old=c.read(SOURCE/'episodes/test.0.last.json')
    exact_fields=('trace_sha256','active_matrix','old_matrix','candidate_matrix','t_action','q_centered',
                  'requests','reward_raw','penalized_delays','backlog_in','backlog_out','cpu','wired','wireless',
                  'demand_by_service','dispatch_stage_node','s_decisions','conservation_error','capacity_error')
    for i,row in enumerate(state['rows']):
        for field in exact_fields:
            if field not in row: continue # last cohort is correctly still pending
            assert c.r.fp(row[field])==c.r.fp(old['rows'][i][field]),(i+1,field)
    # A short prefix cannot compare future finish times. Compare all recorded finishes up to now.
    for request,reference in zip(state['sim'].requests,old['ledger']):
        assert [request.id,request.arrival.time,request.arrival.service,request.arrival.access]==[reference[k] for k in ('id','arrival','service','access')]
        assert request.finish==(reference['finish'] if reference['finish'] is not None and reference['finish']<=432 else None)
    prepared=state['prepared'];row19=old['rows'][18]
    assert physics.timing.physics.matrix_hex(prepared['candidate'])==row19['candidate_matrix']
    obs=[*prepared['x'],150/167]
    assert np.allclose(state['L'].t.act(obs,0)[1],row19['q_centered'],atol=1e-6)
    identity=physics.identity(state)
    restored=physics.load_state(saved,p)
    assert physics.identity(restored)==identity
    c.write(ROOT/'opening_audit.json',dict(passed=True,period=19,fingerprint=identity,
        original_record_fields_equal=list(exact_fields),historical_complete_snapshot_available=False,
        newly_replayed_full_state_roundtrip=True,Q=state['L'].t.act(obs,0)[1],candidate=row19['candidate_matrix']))


def branch(p,engine,action):
    state=physics.load_state(ROOT/'states/opening19.pkl',p)
    job='pair.'+('R' if action else 'K')
    c.write(ROOT/f'{job}.opening.json',physics.identity(state))
    with physical_io(p,engine,job): physics.execute(p,state,job,27,first_action=action)
    physics.save_state(ROOT/f'states/{job}.end.pkl',state,p)
    if not action:
        old=c.read(SOURCE/'episodes/test.0.last.json')
        for row in state['rows'][:26]:
            reference=old['rows'][row['period']-1]
            for field in ('trace_sha256','active_matrix','candidate_matrix','t_action','q_centered','reward_raw','penalized_delays','cpu','wired','backlog_out'):
                assert c.r.fp(row[field])==c.r.fp(reference[field]),(row['period'],field)


def decision(p):
    contrasts={}
    for scene in ('failure','diagnostic'):
        data={arm:result(p,scene+'.'+arm) for arm in COMBINATIONS}
        assert len({z['trace_hash'] for z in data.values()})==1
        contrasts[scene]={}
        for metric in ('task_e2e','task_penalized','reward_sum','total','switch','changes'):
            a,b,cc,d=[data[arm]['metrics'][metric] for arm in 'ABCD']
            contrasts[scene][metric]=dict(DS_under_bestT=cc-a,DS_under_lastT=d-b,
                T_under_bestDS=b-a,T_under_lastDS=d-cc,interaction=d-cc-b+a)
    arms={}
    for arm in ('K','R'):
        z=c.read(ROOT/f'episodes/pair.{arm}.json')
        rows=[r for r in z['rows'] if 19<=r['period']<=26]
        assert len(rows)==8
        n=sum(r['requests'] for r in rows);penalty=sum(sum(r['penalized_delays']) for r in rows)
        arms[arm]=dict(requests=n,penalized_sum=penalty,penalized_mean=penalty/n,
            severe=sum(r['reward_raw']<=-20 for r in rows),censored=sum(r['censored'] for r in rows),
            cost=sum(r['holding_cost']+r['switch_cost'] for r in rows),
            cpu_work=[sum(v['work_pending'] for v in r['cpu']) for r in rows],
            link_work=[sum(v['work_pending'] for v in r['wired']) for r in rows],
            backlog=[r['backlog_out'] for r in rows],actions=[r['t_action'] for r in rows],
            affected_cohort18_penalty=sum(z['rows'][17]['penalized_delays']))
    assert c.read(ROOT/'pair.K.opening.json')==c.read(ROOT/'pair.R.opening.json')
    assert c.read(ROOT/'episodes/pair.K.json')['trace_hash']==c.read(ROOT/'episodes/pair.R.json')['trace_hash']
    t_consistent=all(contrasts[s]['task_e2e']['T_under_lastDS']>0 and contrasts[s]['task_penalized']['T_under_lastDS']>0 for s in contrasts)
    ds_consistent=all(contrasts[s]['task_e2e']['DS_under_bestT']>0 and contrasts[s]['task_penalized']['DS_under_bestT']>0 for s in contrasts)
    pair_helps=arms['R']['penalized_mean']<arms['K']['penalized_mean'] and arms['R']['severe']<arms['K']['severe']
    out=dict(contrasts=contrasts,pair=arms,T_late_degradation_consistent=t_consistent,
        DS_degradation_consistent=ds_consistent,candidate_repairs_local_failure=pair_helps,
        repair_authorization='pending evidence review; no automatic repair/parameter search')
    c.write(ROOT/'decision.json',out)
    return out


def worker(p,job):
    verify(p)
    engine=prior.Engine(ROOT,p,ROOT)
    if job=='opening': replay(p,engine)
    elif job.startswith('pair.'): branch(p,engine,int(job.endswith('R')))
    elif job=='decision': decision(p)
    else:
        scene,arm=job.split('.')
        if arm=='best2h': ds_name,t_name='best','best';policy='2h'
        elif arm=='2h': ds_name,t_name='last','last';policy='2h'
        else: ds_name,t_name=COMBINATIONS[arm];policy=None
        model,_=source_model(ds_name,t_name)
        engine.long_episode(model,p['cases'][scene],job,False,policy)
    c.write(ROOT/f'done/{job}.json',dict(at=c.now().isoformat(),budget=engine.budget(),protocol=c.r.fp(p)))


def run(p):
    jobs=['failure.A','failure.B','failure.C','failure.best2h','diagnostic.A','diagnostic.B',
          'diagnostic.C','diagnostic.D','diagnostic.2h','opening','pair.K','pair.R','decision']
    (ROOT/'logs').mkdir(parents=True,exist_ok=True)
    with run_lock(ROOT):
        tick=time.perf_counter();status='diagnostic_incomplete'
        try:
            for job in jobs:
                if (ROOT/f'done/{job}.json').exists(): continue
                start=time.perf_counter()
                with (ROOT/f'logs/{job}.log').open('a',encoding='utf8') as log:
                    process=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',job],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'progress.json',dict(status='running',job=job,pid=process.pid,at=c.now().isoformat()))
                    print(c.now().isoformat(),job,'PID',process.pid,flush=True)
                    code=process.wait()
                physics.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-start,exit_code=code))
                if code: raise RuntimeError('Worker failed; no automatic retry: '+job)
                b=prior.Engine(ROOT,p,ROOT).budget()
                elapsed=sum(x['seconds'] for x in physics.rows_read(ROOT/'jobs.jsonl'))
                rate=elapsed/max(1,b['completed']);remaining=max(0,p['planned_diagnostic_gs']-b['completed'])
                eta=dict(seconds_per_GS=rate,low=(c.now()+timedelta(seconds=remaining*rate*.8+60)).isoformat(),high=(c.now()+timedelta(seconds=remaining*rate*1.5+180)).isoformat())
                c.write(ROOT/'eta.json',eta);print('Beijing ETA',eta,flush=True)
            status='diagnostic_complete'
        except Exception:
            c.write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()))
        physics.append(ROOT/'sessions.jsonl',dict(seconds=time.perf_counter()-tick,status=status,at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,pid=None,at=c.now().isoformat()))


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['register','all','resume','worker','report'],default='all')
    parser.add_argument('--job')
    args=parser.parse_args();p=register()
    if args.phase in ('all','resume','worker'): verify(p)
    if args.phase in ('all','resume'): run(p)
    elif args.phase=='worker': worker(p,args.job)
    elif args.phase=='report':
        from scripts.exp108_report import report
        report(p)


if __name__=='__main__': main()
