"""EXP109: shared real data, one bounded ranking-loss comparison, frozen D/S."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
from functools import partial
import json
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp108_run as previous
from edge_joint.ranking_timing import RankingTiming
from edge_joint.versioned_timing import VersionedTiming,VersionedTransition
from edge_joint.adaptive_storage import random_state,restore_random,publish,run_lock

c,physics,prior=previous.c,previous.physics,previous.prior
ROOT=Path('runs/results/EXP109');DOC=Path('research/EXP109')
SOURCE=previous.SOURCE
BASE='a44ef918a70130618c0339869cf5fc9d6ab86313'


def source():
    L,z=previous.source_model('last','last')
    return L,z


def key(*parts):return c.r.stable_seed('EXP109-v1',*parts)


def case(part,i):
    return dict(id=f'EXP109.{part}.{i}',seed=20261113,part=part,index=i,slots=168,
        split='train' if part=='train' else 'holdout',
        **{k:key(part,i,k) for k in ('population','scene','decoder')})


def zero_audit():
    L,z=source();old=deepcopy(L.t.state())
    model=RankingTiming(1,2,3,'B',L.t.scales);model.restore(old)
    assert c.digest(model.state()['online'])==c.digest(old['online'])
    row=c.read(SOURCE/'episodes/test.0.last.json')['rows'][18]
    x=[*row['timing_observation'],150/167]
    q=model.act(x,0)[1];assert np.allclose(q,row['q_centered'],rtol=1e-5,atol=1e-6)
    obs=np.array(x);raw=np.sign(obs)*np.expm1(abs(obs))
    assert np.isclose(raw[15],max(row['timing_audit']['pressure_old']),rtol=1e-5)
    assert np.isclose(raw[19],max(row['timing_audit']['pressure_new']),rtol=1e-5)
    # One discarded original update and one alpha=0 update must be exactly identical.
    normal=VersionedTiming(1,2,3,'B',L.t.scales);normal.restore(old)
    model.rank_pairs=[dict(id='arithmetic_only',obs=x,delta_utility=.02)]
    a=normal.update();b=model.update()
    for field in ('online','target','optimizer'):
        assert c.digest(normal.state()[field])==c.digest(model.state()[field]),field
    assert a['indices']==b['indices'] and a['loss']==b['loss']
    # Verify the margin objective pulls opposite preferences in opposite directions.
    gap=torch.tensor([-.01,.01],requires_grad=True);delta=torch.tensor([.02,-.03])
    loss=torch.relu(delta.abs()-delta.sign()*gap).mean();loss.backward()
    assert gap.grad.tolist()==[-.5,.5]
    model.restore(old);model.rank_pairs=[dict(id='arithmetic_only',obs=x,delta_utility=.02)];model.rank_weight=.1
    h=c.digest(model.online.state_dict());log=model.update()
    assert c.digest(model.online.state_dict())!=h and log['rank_loss']>0
    saved=deepcopy(model.state());restored=RankingTiming(1,2,3,'B',L.t.scales);restored.restore(saved)
    assert c.digest(restored.state())==c.digest(saved)
    r1=normal.utilities(normal.replay.data[:2]);r2=model.utilities(model.replay.data[:2]);assert r1==r2
    return dict(passed=True,engineering_T_updates=3,physical_GS=0,source_sha=c.sha(SOURCE/'models/last.pt'),
        source_hashes=L.hashes(),source_counts=L.counts(),scales=L.t.scales,b=L.t.b,
        source_identity=z['identity'],DS_version=L.t.current_version,source_checkpoint_roundtrip=True,
        alpha_zero_exact_original_update=True,ranking_gradient_sign_correct=True,ranking_optimizer_roundtrip=True,
        source_p19_Q=q,source_p19_observation=x,
        visible=dict(old_max_pressure_index15=raw[15],candidate_max_pressure_index19=raw[19],
            demand_total_index0=raw[0],demand_absolute_change_index1=raw[1],active_requests_index11=raw[11],
            previous_cohort_total_index50=raw[50],previous_cohort_unfinished_index51=raw[51]),
        input_map={'0:12':'demand changes, deployment/command age, changes, footprint costs, active requests',
            '12:16':'old stage pressure quantiles .5/.9/.99/max','16:20':'candidate stage pressure quantiles',
            '20:24':'candidate-minus-old stage pressure quantiles','24:33':'node pressure summaries',
            '33:36':'CPU backlog normalized by capacity','36:39':'link backlog summaries',
            '39:42':'route differences','42:45':'stage CPU backlog','45:48':'replica totals and inflight maximum',
            '48:50':'day phase sine/cosine','50:53':'previous cohort arrived/unfinished/completed delay sum',
            '53':'remaining finite horizon ratio'},
        limitation='Aggregated pressure and queue summaries are visible; stage/node identities and full state are not. No new feature or future observation added.')


def register():
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    if (ROOT/'protocol.json').exists():return c.read(ROOT/'protocol.json')
    old=c.read(SOURCE.parent/'protocol.json');audit=zero_audit();c.write(ROOT/'zero_audit.json',audit)
    cases={'train':[case('train',i) for i in range(3)],'test':[case('test',i) for i in range(2)]}
    used=set()
    def visit(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(v,int):used.add(v)
                visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    for name in ('protocol.json','learning_plan.json','case_registry.json'):
        for f in ROOT.parent.glob('EXP*/'+name):visit(c.read(f))
    keys=[x[k] for group in cases.values() for x in group for k in ('population','scene','decoder')]
    assert len(keys)==len(set(keys)) and not set(keys)&used
    dependencies={f:c.sha(f) for f in old['dependencies'] if Path(f).exists()}
    dependencies.update({f:c.sha(f) for f in ('scripts/exp108_run.py','scripts/exp109_run.py','edge_joint/ranking_timing.py','edge_joint/constrained_timing.py')})
    inputs={str(f):dict(sha256=c.sha(f),bytes=f.stat().st_size) for f in
        (SOURCE/'models/last.pt',SOURCE.parent/'protocol.json',SOURCE/'episodes/test.0.last.json',
         Path('runs/results/EXP108/protocol.json'),Path('runs/results/EXP108/decision.json'))}
    p=dict(experiment='EXP109',base=BASE,branch='exp109-risk-ranking-learning',candidate=old['candidate'],
        DS_execution_identity=old['DS_execution_identity'],sampling_mode='current_version',physical_limit=2200,
        cases=cases,inputs=inputs,dependencies=dependencies,registered=c.now().isoformat(),
        source_scales=audit['scales'],source_DS_version=audit['DS_version'],
        collection=dict(policy='unchanged source last greedy T, epsilon=0; frozen D/S/T; three complete real training episodes',
            factual_transitions=501,physics=504,selection='first qualifying state per chronology; max2 per episode, max4 total; at least16 steps apart; p2..159; old max pressure>1 and candidate max<1',
            minimum='2 selected states from at least2 distinct training episodes; otherwise stop before branches/training',
            risk_changes='demand drift and service composition recorded; no action override and no scene resampling'),
        paired=dict(steps=8,settlement_steps=1,continuation='frozen source last greedy; only opening action differs',
            max_GS=72,tail=0,label='delta=U_R-U_K; U=-sum(cost p..p+7)/C0-(P_previous+sum(P p..p+7))/P0; previous cohort separately disclosed',
            train_data='Both arms get identical factual +8 ordinary transitions per branch; settlement step excluded. No fake terminal or eight-step optimal-Q label.',
            support_gate='at least one delta>1e-9; keep all preselected outcomes, including KEEP-favored'),
        optimization=dict(control_alpha=0.,ranking_alpha=.1,margin='abs(delta)',
            loss='original DDQN Huber + alpha*mean(relu(abs(delta)-sign(delta)*(q_R-q_K)))',
            updates_per_arm=1002,batch=64,lr=.0003,clip=5,gamma=1,lambda_value=1,target_every=64,
            target_boundary_sync=False,shared_sampling='identical source RNG and full Replay content, same TD index sequence',
            schedule='bounded offline updates on common newly collected real data; no online policy changes while collecting; both arms same schedule',
            engineering_updates=3,formal_total=2004),
        evaluation=dict(test_arms=['before','control','ranking','2h'],new_scenes=2,GS=1344,
            regression='ranking on EXP107 test.0 only after all independent tests; original/2h reused EXP108',regression_GS=168,
            no_selection=True,main='request-weighted two-scene completed and penalized means <=1.01 sameDS2h; per-scene reliability not worse; summed changes/switch strictly less,total no higher; report per-scene delay too'),
        planned_GS=2088,retry_allowance=112,
        stopping='coverage/support shortage ends experiment; no sweep. Nonfinite or resource failure ends worker. Finite severe outcomes retained; independent full evaluations not censored by favorable-result stopping.',
        reference='https://arxiv.org/abs/1704.03732; TD plus margin supervision only as structural precedent, not DQfD replication or optimal-action guarantee')
    c.write(ROOT/'protocol.json',p)
    engine=prior.Engine(ROOT,p,ROOT);b=engine.budget();b['engineering_T']=3;c.write(ROOT/'physical_budget.json',b)
    (DOC/'PROTOCOL.md').write_text('''# EXP109 预登记：真实物理对照辅助T动作排序

源为EXP108 a44ef918及EXP107 Seed13完整last。保护原D/S/T、优化器、Replay和数据；新结果独立保存。work060、54维观测、原Reward、归一化尺度、lambda=1、gamma=1、网络及目标同步规则均不变。

三条新训练流各168步。冻结源策略贪心采集，同一真实轨迹只采一次，D/S/T在采集期均不更新。首次满足旧最大阶段压力>1且候选最大压力<1的自然状态可入选；每回合最多2点，间隔至少16步，三回合按顺序最多4点，开口范围p2–159。至少2个回合各提供一点才继续，否则明确覆盖不足停止。不存在替换不利场景或筛除不利分支的步骤。

开口保存完整环境、队列、事件、随机状态和唯一候选。开口列表封存后才运行两分支。只干预首动作，此后使用同一冻结源last贪心策略，各8步，追加1个普通步用于原截止结算，不加tail。比较八步费用和八批次惩罚总量，前一批次受影响信用单列并计入标签差；全部尺度沿用源模型。该标签不是完整168步最优Q，也不替代真实TD奖励。

两臂复制相同源学习状态、相同新事实和配对普通转移。均匀当前D/S版本Replay与完全相同TD索引，每臂1002次更新，保留每64次同步target。控制臂alpha=0；修改臂alpha=0.1，增加mean relu(|delta|-sign(delta)*(qR-qK))，delta为配对U_R-U_K。所有选中标签均保留，只有至少一个R获得正收益且覆盖达标才启动训练。辅助损失只训练，不改变推理动作。更新期为公共离线日程，这不是原EXP107在线日程的精确重现。

两个新测试场景各评价before、control、ranking、2h，模型统一last，不据测试挑模型。最后仅ranking在旧故障场景做回归，旧数据不是独立验收。主要两项时延按两场景请求分子分母汇总，与同D/S 2h比较1%；可靠性逐场景不劣，合计变化/switch下降且总费不增，同时报告逐场景结果。

物理上限2200GS：采集504，配对最多72，独立评价1344，回归168，计划2088；剩余112仅必要失败恢复，不增场景。正式更新2004次，丢弃副本工程更新3次，D/S新增0。缺少自然风险或物理收益支持即停止，不能把未训练宣称为修复。

运行：C:\\tool\\python\\python.exe scripts/exp109_run.py --phase all。恢复使用resume，报告使用report。完整回合及学习批次原子检查点受协议身份保护；物理尝试与实际梯度单独计账。源码在执行前固定，报告展示修改不触发物理重跑。

方法参考：[Hester等，Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732)说明TD与动作间隔监督可以联合使用。本轮标签来自固定续策有限物理干预，并非专家最优动作，不继承该论文的实验效果或保证。alpha=0.1为一次性工程选择，不搜索。
''',encoding='utf8')
    return p


def verify(p):
    for f,sha in p['dependencies'].items():assert c.sha(f)==sha,f
    for f,meta in p['inputs'].items():assert c.sha(f)==meta['sha256'],f


def save_learning(L,p,name,**meta):
    publish(ROOT/f'models/{name}.pt',dict(identity=c.r.fp(p),state=L.state(),seed=L.seed,**meta))


def load_learning(p,name):
    z=torch.load(ROOT/f'models/{name}.pt',map_location='cpu',weights_only=False);assert z['identity']==c.r.fp(p)
    L,_=source();L.t=RankingTiming(1,2,3,'B',z['state']['t']['meta']['scales']);L.restore(z['state'])
    assert c.digest(L.state())==c.digest(z['state'])
    return L,z


@contextmanager
def physical_io(p,engine,s,run,collect=False):
    saved={k:getattr(physics,k) for k in ('ROOT','charge','append','Transition')}
    physics.ROOT=ROOT
    physics.Transition=partial(VersionedTransition,ds_version=p['source_DS_version'])
    def append(path,z):
        if Path(path).parent.name=='node_dispatch':z['choices'].clear()
        else:saved['append'](path,z)
    physics.append=append
    def charge(name,period,start,tail=0,**more):
        if start and (ROOT/'PAUSE_REQUESTED').exists():
            if s['sim'] is not None:physics.save_state(ROOT/f'states/{run}.resume.pkl',s,p)
            raise RuntimeError('Pause requested at complete physical boundary')
        if start and collect and period>1:
            a=s['prepared']['audit'];old=max(a['pressure_old']);new=max(a['pressure_new'])
            risk=old>1 and new<1
            selected=c.read(ROOT/'opening_candidates.json') if (ROOT/'opening_candidates.json').exists() else []
            mine=[v for v in selected if v['run']==run]
            eligible=risk and period<=159 and len(selected)<4 and len(mine)<2 and (not mine or period-mine[-1]['period']>=16)
            physics.append(ROOT/f'coverage/{run}.jsonl',dict(period=period,old_pressure=old,candidate_pressure=new,
                drift=a['drift'],backlog=s['sim'].active_requests,risk=risk,selected=eligible))
            if eligible:
                ident=physics.identity(s);path=ROOT/f'states/{run}.p{period}.pkl'
                physics.save_state(path,s,p);restored=physics.load_state(path,p);assert physics.identity(restored)==ident
                point=dict(id=f'{run}.p{period}',run=run,period=period,path=str(path),fingerprint=ident,
                    obs=[*s['prepared']['x'],(169-period)/167],audit=a,candidate=physics.timing.physics.matrix_hex(s['prepared']['candidate']))
                selected.append(point);c.write(ROOT/'opening_candidates.json',selected)
                del restored
            if (period-1)%8==0:physics.save_state(ROOT/f'states/{run}.resume.pkl',s,p)
        engine.charge(p,name,period,start,tail,**more)
    physics.charge=charge
    try:yield
    finally:
        for k,v in saved.items():setattr(physics,k,v)


def collect(p,engine,i):
    run=f'collect.{i}';resume=ROOT/f'states/{run}.resume.pkl'
    if resume.exists():s=physics.load_state(resume,p)
    else:
        L,_=source();s=physics.initial(p,L,p['cases']['train'][i])
    with physical_io(p,engine,s,run,True):z=physics.execute(p,s,run,168)
    assert z['new_T_updates']==0
    c.write(ROOT/f'collection_done/{run}.json',dict(trace=z['trace_hash'],n=len(s['trans']),hash=c.digest([asdict(t) for t in s['trans']])))


def seal(p):
    points=c.read(ROOT/'opening_candidates.json') if (ROOT/'opening_candidates.json').exists() else []
    enough=len(points)>=2 and len({v['run'] for v in points})>=2
    c.write(ROOT/'opening_manifest.json',dict(sealed=True,points=points,coverage_sufficient=enough,
        decision='proceed' if enough else 'stop_insufficient_natural_risk_coverage',at=c.now().isoformat()))


def paired(p,engine,index,action):
    point=c.read(ROOT/'opening_manifest.json')['points'][index]
    s=physics.load_state(Path(point['path']),p);assert physics.identity(s)==point['fingerprint']
    run=f'pair.{index}.{action}';start=point['period'];trans_before=len(s['trans'])
    with physical_io(p,engine,s,run):z=physics.execute(p,s,run,start+8,first_action=action)
    records=[asdict(t) for t in s['trans'][trans_before:] if start<=t.period<start+8]
    assert len(records)==8 and all(not t['terminated'] for t in records)
    c.write(ROOT/f'pair_transitions/{run}.json',records)
    rows=[r for r in z['rows'] if start<=r['period']<start+8]
    prev=z['rows'][start-2];P=sum(sum(r['penalized_delays']) for r in rows);prevP=sum(prev['penalized_delays'])
    C=sum(r['holding_cost']+r['switch_cost'] for r in rows)
    c.write(ROOT/f'pair_metrics/{run}.json',dict(opening=point['id'],action=action,rows=8,
        request_n=sum(r['requests'] for r in rows),P=P,previous_P=prevP,cost=C,
        utility=-C/p['source_scales']['C0']-(P+prevP)/p['source_scales']['P0'],
        severe=sum(r['reward_raw']<=-20 for r in rows),censored=sum(r['censored'] for r in rows),
        cpu=[sum(x['work_pending'] for x in r['cpu']) for r in rows],backlog=[r['backlog_out'] for r in rows],
        trace=z['trace_hash'],start_fingerprint=point['fingerprint']))


def labels(p):
    pairs=[]
    for i,point in enumerate(c.read(ROOT/'opening_manifest.json')['points']):
        k,r=[c.read(ROOT/f'pair_metrics/pair.{i}.{a}.json') for a in (0,1)]
        assert k['trace']==r['trace'] and k['request_n']==r['request_n']
        pairs.append(dict(id=point['id'],obs=point['obs'],delta_utility=r['utility']-k['utility'],K=k,R=r))
    support=any(x['delta_utility']>1e-9 for x in pairs)
    c.write(ROOT/'labels.json',dict(pairs=pairs,physical_support=support,no_outcome_filter=True))
    L,_=source();original_state=L.t.state()
    L.t=RankingTiming(1,2,3,'B',L.t.scales);L.t.restore(original_state)
    assert L.t.current_version==p['source_DS_version']
    original_n=len(L.t.replay);new=[]
    for i in range(3):
        z=c.read(ROOT/f'episodes/collect.{i}.json')
        for raw in z['raw_components']:
            t=VersionedTransition(**raw);t.collection_step=L.t.decisions+len(new)+1;new.append(t)
    assert len(new)==501
    for i,point in enumerate(pairs):
        for a in (0,1):
            for raw in c.read(ROOT/f'pair_transitions/pair.{i}.{a}.json'):
                raw.update(source='paired_training',pair_id=point['id'],collection_step=L.t.decisions+len(new)+1)
                new.append(VersionedTransition(**raw))
    L.t.add(new);L.t.decisions+=501;L.t.factual_clock+=501
    L.t.rank_pairs=pairs
    save_learning(L,p,'shared',historical_replay=original_n,new_factual=501,new_branch=len(new)-501)
    c.write(ROOT/'shared_data.json',dict(original_replay=original_n,new_factual=501,new_branch=len(new)-501,
        replay_size=len(L.t.replay),eligible_unique=len(L.t.eligible()),identity=c.digest(L.t.state()),
        replay_identity=c.digest([asdict(t) for t in L.t.replay.data]),source_T_updates=L.t.updates))


def train(p,engine,arm):
    path=ROOT/f'models/{arm}.last.pt'
    if path.exists():L,z=load_learning(p,arm+'.last');completed=z['new_updates']
    else:L,z=load_learning(p,'shared');completed=0
    attempted=sum(v['counts'].get('T',0) for v in physics.rows_read(ROOT/'gradient_attempts.jsonl') if v['run']==arm)
    assert attempted==completed,'Uncommitted optimizer work exists; do not silently repeat a gradient block'
    L.t.rank_weight=p['optimization']['control_alpha' if arm=='control' else 'ranking_alpha']
    before_DS=c.digest(c.legacy.ds_state(L));start=p['optimization']['updates_per_arm']
    source_updates=c.read(ROOT/'shared_data.json')['source_T_updates']
    assert L.t.updates==source_updates+completed
    for j in range(completed,start):
        # Attempt count is committed BEFORE the optimizer; failure cannot hide executed work.
        b=engine.budget();assert b['T']<2004,'Formal gradient cap'
        engine.gradients(arm,dict(T=1))
        log=L.t.update();physics.append(ROOT/f'updates/{arm}.jsonl',dict(new_update=j+1,**log))
        if (j+1)%16==0 or j+1==start:
            assert c.digest(c.legacy.ds_state(L))==before_DS
            save_learning(L,p,arm+'.last',new_updates=j+1,arm=arm)
    after,_=load_learning(p,arm+'.last');assert c.digest(after.state())==c.digest(L.state())
    c.write(ROOT/f'{arm}.training_proof.json',dict(completed=True,new_updates=start,counts=L.counts(),hashes=L.hashes(),
        DS_frozen=True,full_restore=True,rank_weight=L.t.rank_weight,final_rank_gaps=L.t.auxiliary_objective()[1]))


def evaluate(p,engine,part,i,arm):
    if arm in ('before','2h'):L,_=source()
    else:L,_=load_learning(p,arm+'.last')
    cc=p['cases']['test'][i] if part=='test' else c.read(SOURCE/'episodes/test.0.last.json')['case']
    engine.long_episode(L,cc,f'{part}.{i}.{arm}',False,'2h' if arm=='2h' else None)


def worker(p,job):
    verify(p);engine=prior.Engine(ROOT,p,ROOT)
    if job.startswith('collect.'):collect(p,engine,int(job.split('.')[1]))
    elif job=='seal':seal(p)
    elif job.startswith('pair.'):
        _,i,a=job.split('.');paired(p,engine,int(i),int(a))
    elif job=='labels':labels(p)
    elif job.startswith('train.'):train(p,engine,job.split('.')[1])
    elif job.startswith(('test.','regression.')):
        part,i,arm=job.split('.');evaluate(p,engine,part,int(i),arm)
    c.write(ROOT/f'done/{job}.json',dict(protocol=c.r.fp(p),at=c.now().isoformat(),budget=engine.budget()))


def run(p):
    engine=prior.Engine(ROOT,p,ROOT)
    def do(job):
        if (ROOT/f'done/{job}.json').exists():
            assert c.read(ROOT/f'done/{job}.json')['protocol']==c.r.fp(p);return
        tick=time.perf_counter()
        with (ROOT/f'logs/{job}.log').open('a',encoding='utf8') as log:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',job],stdout=log,stderr=subprocess.STDOUT)
            c.write(ROOT/'progress.json',dict(job=job,pid=proc.pid,at=c.now().isoformat(),budget=engine.budget()))
            print(c.now().isoformat(),job,'PID',proc.pid,flush=True);code=proc.wait()
        physics.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-tick,exit_code=code))
        if code:raise RuntimeError('Worker failed; no automatic retry: '+job)
        b=engine.budget();sec=sum(r['seconds'] for r in physics.rows_read(ROOT/'jobs.jsonl'))
        rate=sec/max(1,b['completed']);remaining=max(0,p['planned_GS']-b['completed'])
        eta=dict(rate=rate,low=(c.now()+timedelta(seconds=remaining*rate*.8+120)).isoformat(),
            high=(c.now()+timedelta(seconds=remaining*rate*1.5+300)).isoformat())
        c.write(ROOT/'eta.json',eta);print('Beijing ETA',eta,flush=True)
    status='incomplete';tick=time.perf_counter()
    with run_lock(ROOT):
        try:
            for i in range(3):do(f'collect.{i}')
            do('seal')
            points=c.read(ROOT/'opening_manifest.json')
            if not points['coverage_sufficient']:status='stopped_insufficient_coverage'
            else:
                for i in range(len(points['points'])):
                    for a in (0,1):do(f'pair.{i}.{a}')
                do('labels')
                if not c.read(ROOT/'labels.json')['physical_support']:status='stopped_no_physical_support'
                else:
                    for arm in ('control','ranking'):do('train.'+arm)
                    for i in range(2):
                        for arm in p['evaluation']['test_arms']:do(f'test.{i}.{arm}')
                    do('regression.0.ranking');status='complete'
        except Exception:
            c.write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()))
        physics.append(ROOT/'sessions.jsonl',dict(status=status,seconds=time.perf_counter()-tick,at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,pid=None,budget=engine.budget(),at=c.now().isoformat()))
    from scripts.exp109_report import report
    report(p)


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','resume','register','worker','report'],default='all');parser.add_argument('--job')
    args=parser.parse_args();p=register()
    if args.phase in ('all','resume','worker'):verify(p)
    if args.phase in ('all','resume'):run(p)
    elif args.phase=='worker':worker(p,args.job)
    elif args.phase=='report':
        from scripts.exp109_report import report
        report(p)


if __name__=='__main__':main()
