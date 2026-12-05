"""EXP110: sealed observation-only openings, paired physics, two equal T updates."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp109_run as old
from edge_joint.adaptive_storage import run_lock

c, physics, prior = old.c, old.physics, old.prior
ROOT = Path('runs/results/EXP110'); DOC = Path('research/EXP110')
HISTORY = Path('runs/results/EXP109'); SOURCE = old.SOURCE
BRANCH = 'exp110-physical-ranking-validation'
# These reused helpers read/write only this process-local destination. Source remains EXP107.
old.ROOT = ROOT; old.DOC = DOC


def select_points():
    existing = {x['id']: x for x in c.read(HISTORY/'opening_manifest.json')['points']}
    points = []; candidates = []
    for i in range(3):
        z = c.read(HISTORY/f'episodes/collect.{i}.json'); choices = []
        assert z['complete_episode'] and len(z['raw_components']) == 167 and z['new_T_updates'] == 0
        for row in z['rows'][1:159]:
            obs = np.asarray(row['timing_observation'], dtype=np.float64)
            raw = np.sign(obs)*np.expm1(abs(obs)); period = row['period']
            assert 2 <= period <= 159 and len(obs) == 53
            choices.append(dict(id=f'collect.{i}.p{period}', run=f'collect.{i}', episode=i, period=period,
                old_pressure=float(raw[15]), candidate_pressure=float(raw[19]), difference=float(raw[15]-raw[19]),
                obs=[*obs.tolist(), (169-period)/167], candidate=row['candidate_matrix']))
        high = max(choices, key=lambda x: (x['difference'], -x['period']))
        low = min((x for x in choices if abs(x['period']-high['period']) >= 16),
                  key=lambda x: (abs(x['difference']), x['difference'] > 0, x['period']))
        for kind, v in [('large_difference', high), ('near_zero_control', low)]:
            v = deepcopy(v); v['selection'] = kind
            v['path'] = str(ROOT/f"states/{v['id']}.pkl")
            v['existing_snapshot'] = existing.get(v['id'], {}).get('path')
            points.append(v)
        candidates += [{k: v[k] for k in ('id','period','episode','old_pressure','candidate_pressure','difference')} for v in choices]
    return points, candidates


def zero_audit(p):
    L, z = old.source(); original = c.digest(L.state()); qerrors = []; actions = []
    a = old.RankingTiming(1,2,3,'B',L.t.scales); a.restore(L.t.state())
    assert c.digest(a.state()['optimizer']) == c.digest(L.t.state()['optimizer'])
    assert c.digest(a.state()['online']) == c.digest(L.t.state()['online'])
    assert a.current_version == p['source_DS_version'] and a.arm == 'B' and a.lam == 1
    for i in range(3):
        z0 = c.read(HISTORY/f'episodes/collect.{i}.json')
        for row, tr in zip(z0['rows'][1:], z0['raw_components']):
            action, q, _ = a.act(tr['obs'], 0)
            qerrors.append(float(np.max(np.abs(np.asarray(q)-row['q_centered'])))); actions.append(action == row['t_action'])
            assert tr['ds_version'] == a.current_version
            assert np.array_equal(tr['obs'][:53], row['timing_observation'])
        C = sum(r['holding_cost']+r['switch_cost'] for r in z0['rows'])
        P = sum(sum(r['penalized_delays']) for r in z0['rows']); first = z0['rows'][0]
        ts = [old.VersionedTransition(**t) for t in z0['raw_components']]
        assert np.isclose(sum(a.utilities(ts)), -(C-first['holding_cost']-first['switch_cost'])/a.scales['C0']-P/a.scales['P0'], atol=1e-9)
    assert max(qerrors) < 1e-6 and all(actions)
    b = old.RankingTiming(4,5,6,'B',L.t.scales); b.restore(deepcopy(a.state()))
    assert c.digest(a.state()) == c.digest(b.state()) and c.digest(L.state()) == original
    return dict(passed=True,physical_GS=0,engineering_T_updates=0,source_sha=c.sha(SOURCE/'models/last.pt'),
        source_identity=z['identity'],source_hashes=L.hashes(),source_counts=L.counts(),scales=L.t.scales,
        max_Q_error=max(qerrors),action_matches=sum(actions),decisions=len(actions),full_learning_restore=True,
        causal_return_conservation=True,reused_109_zero_audit_sha=c.sha(HISTORY/'zero_audit.json'),
        inherited_engineering_audit='EXP109 discarded-copy alpha=0 exact DDQN update and ranking-gradient test; no new optimizer steps here')


def register():
    ROOT.mkdir(parents=True,exist_ok=True); DOC.mkdir(parents=True,exist_ok=True)
    if (ROOT/'protocol.json').exists(): return c.read(ROOT/'protocol.json')
    original = c.read(HISTORY/'protocol.json'); points, candidates = select_points()
    assert len(points) == 6
    # Old independent test streams were registered but never physically opened.
    for i in range(2):
        assert not list((HISTORY/'episodes').glob(f'test.{i}.*.json'))
    replays = []
    for i in range(3):
        missing = [x for x in points if x['episode']==i and not x['existing_snapshot']]
        # End at the last selected action, so capture occurs before charging/executing it.
        replays.append(max(x['period'] for x in missing) if missing else 0)
    files = [HISTORY/'protocol.json',HISTORY/'zero_audit.json',HISTORY/'opening_manifest.json',SOURCE/'models/last.pt',
             SOURCE.parent/'protocol.json',SOURCE/'episodes/test.0.last.json',SOURCE/'episodes/test.0.2h.json']
    files += [HISTORY/f'episodes/collect.{i}.json' for i in range(3)]
    files += [Path(x['existing_snapshot']) for x in points if x['existing_snapshot']]
    dependencies = {f:c.sha(f) for f in original['dependencies']}
    dependencies.update({f:c.sha(f) for f in ('scripts/exp109_run.py','scripts/exp110_run.py','edge_joint/ranking_timing.py')})
    p = dict(experiment='EXP110',branch=BRANCH,base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        candidate=original['candidate'],DS_execution_identity=original['DS_execution_identity'],sampling_mode='current_version',
        source_DS_version=original['source_DS_version'],source_scales=original['source_scales'],
        cases=deepcopy(original['cases']),physical_limit=2200,planned_GS=sum(replays)+108+1344+168,
        replay_ends=replays,points=points,selection='p2..159; max pressure difference, ties earliest; control min absolute difference at distance>=16, ties nonpositive then earliest; no outcome field',
        registered=c.now().isoformat(),dependencies=dependencies,
        inputs={str(f):dict(sha256=c.sha(f),bytes=f.stat().st_size) for f in files},
        paired=deepcopy(original['paired']),optimization=deepcopy(original['optimization']),evaluation=deepcopy(original['evaluation']),
        recovery='Pause after current complete job. Prefix/branch snapshots are complete physics; evaluations resume at complete-episode boundary. Uncommitted optimizer work blocks silent replay.',
        stop='Only engineering/identity/nonfinite/resource/budget failures. No rarity, positive-R-label or favorable-result gate. All six labels retained.')
    p['paired'].update(max_GS=108,support_gate=None)
    p['optimization']['engineering_updates']=0
    audit=zero_audit(p);c.write(ROOT/'zero_audit.json',audit)
    c.write(ROOT/'selection_candidates.json',candidates)
    c.write(ROOT/'selection_sealed.json',dict(points=points,at=p['registered'],selection=p['selection'],
        inputs={str(HISTORY/f'episodes/collect.{i}.json'):c.sha(HISTORY/f'episodes/collect.{i}.json') for i in range(3)}))
    c.write(ROOT/'protocol.json',p);prior.Engine(ROOT,p,ROOT)
    (DOC/'PROTOCOL.md').write_text(protocol_text(p),encoding='utf8')
    print('Registered EXP110',p['planned_GS'],'GS; six openings',[(x['id'],x['difference']) for x in points],flush=True)
    return p


def protocol_text(p):
    return f'''# EXP110 预登记：自然状态覆盖与动作排序学习

基于EXP109提交 `{p['base']}`，所有历史证据只读。源为EXP107 Seed13完整last，按原协议恢复D/S/T、target、Adam、Replay和随机状态。work060、54维观测、唯一D候选、原Reward、C0/P0、lambda=1、gamma=1、固定b0和每64次更新target规则均不变。D/S新增更新0。

三个旧训练回合每回合选择最大正压力差点及绝对差最小对照；仅使用动作前53维观测的15/19项反变换。范围p2..159，间隔至少16，同值取较早步。候选全表和六个最终点在任何物理执行前封存。三个对照均为p2，这是零差值规则结果，不代表覆盖所有中后期低风险状态。不按后续Reward或配对收益选点。

已有p113完整快照按EXP109原协议校验后复制到EXP110身份；其他状态按原随机流重放，逐步比对请求流、候选、动作、Q、队列、资源与已结算信用。没有完整快照时不使用摘要替代。各点两分支仅首动作不同，其后冻结源T贪心，8步加1普通结算步，均不tail。标签 U_R-U_K 使用8步费用、8批请求惩罚总量及受首动作影响的前一批信用。它是指定后续策略下的有限比较，并非168步最优Q。全部正、负、零收益保留。

两臂继承相同源学习状态、501条EXP109事实经验、96条真实分支转移和相同采样随机流；第9步只结算不入池。Control辅助权重0，Ranking沿用EXP109的0.1；原DDQN Huber加0.1×mean relu(abs(delta)-sign(delta)×(qR-qK))。每臂1002次真实更新，不按结果选检查点或扫描权重。按实际D/S版本均匀采样，所有eligible唯一经验及曝光次数保留。历史经验不冒充新增独立状态。

两个EXP109已登记但未打开的新测试场景，各before/control/ranking/2h，完整168步及8秒真实tail。最后Ranking在原失败场景回归；旧before/2h复用，只作已见回归证据。合并两新场景按请求分子分母评价两项E2E<=同D/S2h的1.01倍，逐场景可靠性不劣，合计变化/switch严格减少且total不增；同时直接比较Ranking与Control。全部负峰和失败保留，无结果筛选门槛。

计划重放{sum(p['replay_ends'])}GS、分支108GS、独立评价1344GS、回归168GS，共{p['planned_GS']}GS，tail72秒。物理尝试硬上限2200；保存/恢复重算也计账，不新增实验。新增正式T更新上限2004，工程更新0。原504GS采集属于EXP109，另列不重复计入本轮。

一键：`C:\\tool\\python\\python.exe scripts/exp110_run.py --phase all`。暂停：`--phase pause`，在当前完整任务结束后停；恢复：`--phase resume`；只重建报告：`--phase report`。运行锁与原子状态不清预算；未经提交的梯度不自动重做。评价按完整回合缓存，异常未完成部分不冒充正式结果，重演必须在尝试预算内。进程正常后无需人工长期监视，监督进程自动顺序执行、汇总和归档，不自动重试或追加实验。
'''


ROW_FIELDS=('trace_sha256','old_matrix','candidate_matrix','active_matrix','t_action','q_centered','timing_observation',
    'backlog_in','backlog_out','cpu','wired','wireless','demand_by_service','dispatch_stage_node','s_decisions',
    'holding_cost','switch_cost','released_P','released_N','released_cohorts','reward_raw','penalized_delays','conservation_error','capacity_error')


def capture(p,s,point,origin):
    assert s['next_period']==point['period']
    obs=[*s['prepared']['x'],(169-point['period'])/167]
    assert np.array_equal(obs,point['obs'])
    assert physics.timing.physics.matrix_hex(s['prepared']['candidate'])==point['candidate']
    path=Path(point['path']);physics.save_state(path,s,p)
    restored=physics.load_state(path,p);ident=physics.identity(s)
    assert physics.identity(restored)==ident
    c.write(ROOT/f"restored_points/{point['id']}.json",dict(**point,fingerprint=ident,origin=origin,sha256=c.sha(path),full_restore=True))


def replay(p,engine,i):
    original=c.read(HISTORY/f'episodes/collect.{i}.json')
    my=[x for x in p['points'] if x['episode']==i]
    for x in my:
        if x['existing_snapshot']:
            s=physics.load_state(Path(x['existing_snapshot']),c.read(HISTORY/'protocol.json'))
            capture(p,s,x,'verified EXP109 full snapshot, old identity checked before rebind')
    missing=[x for x in my if not x['existing_snapshot']]
    if not missing:return
    run=f'replay.{i}';resume=ROOT/f'states/{run}.resume.pkl'
    if resume.exists():s=physics.load_state(resume,p)
    else:
        L,_=old.source();s=physics.initial(p,L,p['cases']['train'][i])
    with old.physical_io(p,engine,s,run):
        charge=physics.charge
        def capture_charge(name,period,start,tail=0,**more):
            if start:
                for x in missing:
                    if x['period']==period:capture(p,s,x,'deterministic original-flow prefix replay')
            return charge(name,period,start,tail,**more)
        physics.charge=capture_charge
        # A completed restored prefix does not advance a second time.
        if s['next_period']<=p['replay_ends'][i]:physics.execute(p,s,run,p['replay_ends'][i])
    differences=[];checked=0
    for row,ref in zip(s['rows'],original['rows']):
        for field in ROW_FIELDS:
            if field in row:
                checked+=1
                if c.r.fp(row[field])!=c.r.fp(ref[field]):differences.append([row['period'],field])
    assert not differences,differences[:20]
    trace=[[r.id,r.arrival.time,r.arrival.service,r.arrival.access] for r in s['sim'].requests]
    expected=[[r[k] for k in ('id','arrival','service','access')] for r in original['ledger'][:len(trace)]]
    assert trace==expected
    for x in missing:assert (ROOT/f"restored_points/{x['id']}.json").exists()
    c.write(ROOT/f'replay_audit/{run}.json',dict(rows=len(s['rows']),fields_exact=checked,requests=len(trace),
        request_flow_exact=True,differences=differences,source=c.sha(HISTORY/f'episodes/collect.{i}.json')))


def seal_restored(p):
    points=[c.read(ROOT/f"restored_points/{x['id']}.json") for x in p['points']]
    assert [{k:x[k] for k in ('id','period','obs','candidate')} for x in points]==[{k:x[k] for k in ('id','period','obs','candidate')} for x in p['points']]
    c.write(ROOT/'opening_manifest.json',dict(sealed=True,points=points,selection_sha=c.sha(ROOT/'selection_sealed.json'),at=c.now().isoformat()))


def labels(p):
    pairs=[]
    for i,point in enumerate(p['points']):
        k,r=[c.read(ROOT/f'pair_metrics/pair.{i}.{a}.json') for a in (0,1)]
        assert k['trace']==r['trace'] and k['request_n']==r['request_n'] and k['start_fingerprint']==r['start_fingerprint']
        pairs.append(dict(id=point['id'],obs=point['obs'],delta_utility=r['utility']-k['utility'],K=k,R=r))
    c.write(ROOT/'labels.json',dict(pairs=pairs,no_outcome_filter=True,selection_sha=c.sha(ROOT/'selection_sealed.json')))
    L,_=old.source();initial=L.t.state();L.t=old.RankingTiming(1,2,3,'B',L.t.scales);L.t.restore(initial)
    original_n=len(L.t.replay);new=[]
    for i in range(3):
        for raw in c.read(HISTORY/f'episodes/collect.{i}.json')['raw_components']:
            t=old.VersionedTransition(**raw);t.collection_step=L.t.decisions+len(new)+1;new.append(t)
    assert len(new)==501
    for i,point in enumerate(pairs):
        for a in (0,1):
            for raw in c.read(ROOT/f'pair_transitions/pair.{i}.{a}.json'):
                raw.update(source='paired_training',pair_id=point['id'],collection_step=L.t.decisions+len(new)+1)
                new.append(old.VersionedTransition(**raw))
    assert len(new)==597 and all(t.ds_version==p['source_DS_version'] for t in new)
    L.t.add(new);L.t.decisions+=501;L.t.factual_clock+=501;L.t.rank_pairs=pairs
    old.save_learning(L,p,'shared',historical_replay=original_n,new_factual=501,new_branch=96)
    c.write(ROOT/'shared_data.json',dict(original_replay=original_n,reused_EXP109_factual=501,new_factual=501,new_branch=96,
        replay_size=len(L.t.replay),eligible_unique=len(L.t.eligible()),identity=c.digest(L.t.state()),
        replay_identity=c.digest([asdict(t) for t in L.t.replay.data]),source_T_updates=L.t.updates,
        interpretation='501 existing EXP109 facts, 96 branch transitions from 6 openings; no new independent episode'))


def worker(p,job):
    old.verify(p);engine=prior.Engine(ROOT,p,ROOT)
    if job.startswith('replay.'):replay(p,engine,int(job.split('.')[1]))
    elif job=='seal':seal_restored(p)
    elif job.startswith('pair.'):
        _,i,a=job.split('.');old.paired(p,engine,int(i),int(a))
    elif job=='labels':labels(p)
    elif job.startswith('train.'):old.train(p,engine,job.split('.')[1])
    elif job.startswith(('test.','regression.')):
        part,i,arm=job.split('.');old.evaluate(p,engine,part,int(i),arm)
    else:raise ValueError(job)
    c.write(ROOT/f'done/{job}.json',dict(protocol=c.r.fp(p),at=c.now().isoformat(),budget=engine.budget()))


def run(p,resume=False):
    engine=prior.Engine(ROOT,p,ROOT);status='incomplete';tick=time.perf_counter()
    jobs=[f'replay.{i}' for i in range(3)]+['seal']+[f'pair.{i}.{a}' for i in range(6) for a in (0,1)]
    jobs+=['labels','train.control','train.ranking']+[f'test.{i}.{a}' for i in range(2) for a in p['evaluation']['test_arms']]+['regression.0.ranking']
    with run_lock(ROOT):
        if resume:(ROOT/'PAUSE_AFTER_JOB').unlink(missing_ok=True)
        try:
            print('EXP110 Beijing',c.now().isoformat(),'remaining planned GS',p['planned_GS']-engine.budget()['completed'],
                  'hard allowance',2200-engine.budget()['attempted'],'sequential jobs',len(jobs),flush=True)
            for job in jobs:
                done=ROOT/f'done/{job}.json'
                if done.exists():
                    assert c.read(done)['protocol']==c.r.fp(p);continue
                if (ROOT/'PAUSE_AFTER_JOB').exists():status='paused';break
                start=time.perf_counter()
                with (ROOT/f'logs/{job}.log').open('a',encoding='utf8') as log:
                    proc=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',job],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'progress.json',dict(status='running',job=job,pid=proc.pid,at=c.now().isoformat(),budget=engine.budget()))
                    print(c.now().isoformat(),job,'PID',proc.pid,flush=True);code=proc.wait()
                physics.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-start,exit_code=code))
                if code:raise RuntimeError('Worker failed; no automatic retry: '+job)
                b=engine.budget();sec=sum(x['seconds'] for x in physics.rows_read(ROOT/'jobs.jsonl'))
                rate=sec/max(1,b['completed']);remaining=max(0,p['planned_GS']-b['completed'])
                eta=dict(seconds_per_GS=rate,remaining_GS=remaining,
                    low=(c.now()+timedelta(seconds=remaining*rate*.8+120)).isoformat(),
                    high=(c.now()+timedelta(seconds=remaining*rate*1.5+300)).isoformat())
                c.write(ROOT/'eta.json',eta);print('Beijing ETA',eta,flush=True)
            else:status='complete'
        except Exception:
            c.write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()));traceback.print_exc()
        physics.append(ROOT/'sessions.jsonl',dict(status=status,seconds=time.perf_counter()-tick,at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,pid=None,budget=engine.budget(),at=c.now().isoformat()))
    from scripts.exp110_report import report
    report(p)


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','resume','register','worker','report','pause'],default='all');parser.add_argument('--job')
    a=parser.parse_args()
    if a.phase=='pause':
        assert (ROOT/'protocol.json').exists();(ROOT/'PAUSE_AFTER_JOB').write_text(c.now().isoformat(),encoding='utf8');return
    p=register()
    if a.phase in ('all','resume','worker'):old.verify(p)
    if a.phase in ('all','resume'):run(p,a.phase=='resume')
    elif a.phase=='worker':worker(p,a.job)
    elif a.phase=='report':
        from scripts.exp110_report import report
        report(p)


if __name__=='__main__':main()
