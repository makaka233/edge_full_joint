"""EXP107 staged two-seed training. Preparation never starts formal training."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time,subprocess,traceback,os
from datetime import timedelta
from copy import deepcopy
import numpy as np
import torch
from scripts import exp107_engine as e
from edge_joint.versioned_timing import zero_checks
from edge_joint.adaptive_storage import run_lock,random_state,restore_random
from edge_joint.inventory_joint import restore_replay

c=e.c;ROOT=e.ROOT;DOC=Path('research/EXP107');SEEDS=(20261113,20261117)


def make_case(seed,part,i,slots=168):
    return dict(id=f'EXP107.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=slots,
        split='train' if part in ('DS','T','altDS','altT','smokeDS','smokeT') else 'fixed' if part=='validation' else 'holdout',
        **{k:e.key(seed,part,i,k) for k in ('population','scene','decoder')})


def case(p,seed,part,i=0):return next(x for x in p['cases'] if x['seed']==seed and x['part']==part and x['index']==i)


def register():
    f=ROOT/'protocol.json'
    if f.exists():return c.read(f)
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    cases=[]
    for seed in SEEDS:
        for part,n,h in [('DS',630,8),('T',8,168),('altDS',42,8),('altT',2,168),('validation',1,168),('test',3,168)]:
            cases.extend(make_case(seed,part,i,h) for i in range(n))
    cases.extend([make_case(SEEDS[0],'smokeDS',0,8),make_case(SEEDS[0],'smokeT',0)])
    keys=[z[k] for z in cases for k in ('population','scene','decoder')];assert len(set(keys))==len(keys)
    prior=set();prior_files={}
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(x,int):prior.add(x)
                visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for name in ('protocol.json','learning_plan.json','case_registry.json'):
        for path in ROOT.parent.glob('EXP*/'+name):
            if path.parent==ROOT:continue
            z=c.read(path);visit(z);prior_files[str(path)]=c.sha(path)
    assert not set(keys)&prior,'Random key collision; do not silently redraw cases'
    inputs={}
    for seed in SEEDS:
        path=Path(f'runs/results/EXP093/seed{seed}/resume_latest.pt')
        h=c.sha(path);assert h==c.read(path.parent/'proof.json')['files']['resume_latest']
        inputs[str(path)]=dict(sha256=h,bytes=path.stat().st_size,purpose='final frozen reference only')
    path=Path('runs/results/EXP100/models/fixed_lambda.last.pt')
    h=c.sha(path);assert h==c.read('runs/results/EXP100/local_manifest.json')[str(path)]['sha256']
    inputs[str(path)]=dict(sha256=h,bytes=path.stat().st_size,purpose='final frozen reference only')
    for path in map(Path,['runs/results/EXP100/protocol.json','runs/results/EXP105_FROM_ZERO/protocol.json',
                         'runs/results/EXP106/protocol.json','runs/results/EXP106/decision.json']):
        inputs[str(path)]=dict(sha256=c.sha(path),bytes=path.stat().st_size,purpose='source contract')
    deps=c.r.dependencies()
    for path in ['scripts/exp107_run.py','scripts/exp107_engine.py','edge_joint/versioned_timing.py',
                 'scripts/exp105_staged.py','scripts/exp105_common.py','scripts/exp106_physics.py',
                 'scripts/exp104_run.py','scripts/exp100_run.py','scripts/exp093_learning.py']:
        deps[path]=c.sha(path)
    p=dict(experiment='EXP107',base_commit='7ddf0311afdf2287d172ef7262c945dd197b1555',
        branch='exp107-staged-two-seed-training',seeds=list(SEEDS),candidate=c.read('runs/results/EXP104/protocol.json')['candidate'],
        cases=cases,dependencies=deps,inputs=inputs,prior_registry_hashes=prior_files,
        sampling_mode='current_version',
        version='D and S online tensor hashes + frozen execution config/source identity; scene is separate; target audited but not used by inference',
        uniform_control='original uniform sampler retained and exact-index zero-GS checked; EXP106 physical control retained; no third training arm',
        DS_execution_identity=c.r.fp({k:v for k,v in deps.items() if k not in ('scripts/exp107_run.py','scripts/exp107_engine.py','edge_joint/versioned_timing.py')}),
        phases=dict(DS_8step_episodes=630,T_168step_episodes=8,alternation_cycles=2,DS_episodes_per_cycle=21,T_episodes_per_cycle=1),
        DS_validation=[0,315,630],T_validation=[0,4,8],
        physical_limit=23520,planned_main_gs=23184,smoke_gs=80,planned_all_gs=23264,retry_allowance=256,
        planned_training_per_seed=7056,planned_evaluation_per_seed=4536,
        expected_updates_per_seed=dict(D=672,baseline=672,S=43008,T=3214),
        engineering_updates=dict(D=1,baseline=1,S=64,T=16),planned_tail_seconds=11352,
        validation='one fixed168 per seed; DS0/315/630 fixed2h; T0/4/8 autonomous; both alternating DS and T ends',
        tests='three fresh cases per seed x initial/last/lastDS2h/lastDS24h/lastDSKEEP; main last only',
        mature_references='case0 ONLY: own-seed EXP093 DS2h and EXP093 Seed13 DS + EXP100 Seed13 fixed_lambda T; not three-scene equivalence',
        selection='best autonomous validation original Reward, ties later; separate DS.best; test always last',
        DS_admission='DS630 Reward and both task means improve over DS0; censor/drop/terminal/severe no worse',
        scales='each seed own5040 DS training GS only; EXP100 C0/P0 rule; frozen thereafter; lambda1 gamma1 fixed b0=-2/167',
        training_safety='nonfinite OR 3 consecutive settled severe slots (Reward<=-20) or large censor slots (>=10 and >=1%), with growing backlog; isolated exploration failures retained',
        validation_safety='after DS630: any severe, large censor/drop/terminal (>=10 AND >=1%), nonfinite, or either task mean >1.10 DS630; stop next training, no retuning',
        seed2_gate='seed1 complete, true D/S/T updates and base DS learning verified, no preregistered safety stop; final1% failure is NOT a new gate',
        acceptance='three-case request-weighted completed and penalty means <=1.01 same-final-DS2h; per-case reliability no worse; sum changes/switch strictly lower,total not higher',
        from_zero='no mature file read by training; original resource priors retained; independent new T, optimizers/replays empty; D/S seed13/17 original initialization',
        recovery='DS true8 episode atomic checkpoints; T complete physical state at8 boundaries and pause; no automatic retries; failed attempts counted',
        protocol='staged and alternating, NOT simultaneous D/S/T updates within168; ordinary fluctuations not an early-stop rule',
        authority='user Dec1: prepare and smoke only now; all/resume formal launch reserved for user',
        registered=c.now().isoformat(),python=sys.version,torch=torch.__version__,threads=1)
    c.write(f,p);c.write(ROOT/'zero_checks.json',zero_checks())
    text=f'''# EXP107 预登记协议

基准：{p['base_commit']}。分支：{p['branch']}。本轮当前仅执行集成与80步可丢弃烟测，正式训练等待用户启动。

采用EXP093真实独立8步D/S回合、EXP100连续168步T回合及EXP106真实结算。保留work060、32节点、28阶段、3500用户、24秒代表窗口和真实8秒终点tail。D/S原Reward不变；T为−C/C0−P/P0，lambda=1、gamma=1，中心化和目标同步不变。S保持阶段奖励。

## 固定执行矩阵

两个种子20261113、20261117依次执行，每种子D/S630×8、T8×168、两次(D/S21×8+T168)，共7056训练GS。固定验证D/S0/315/630、T0/4/8及每次交替D/S末与T末，共10条168步评价。三个新独立测试场景各运行initial、last、同模型2h、24h、KEEP，共15条。每种子test0另比较本种子EXP093成熟D/S2h与EXP093 Seed13+EXP100成熟T两条；成熟参照只覆盖该场景，不冒充三场景证明。

两种子正式23184GS，烟测80GS，计划23264，硬上限23520。剩余256仅用于经身份核对的必要恢复，禁止自动重跑。预计每种子D/价值基线672、S43008、T3214次更新，实计预热及有效版本经验数。烟测另记D/基线1、S64、T16。计划tail11352秒单列，不能把GS解释为连续真实天数。

## Replay与恢复

每条T经验记录真实D/S online参数与执行配置指纹，场景ID独立。相同版本不同场景共同抽样，不将旧版本重标。当前版本不足时按既有有放回机制抽样，如实记录唯一有效经验、场景、批次唯一项及累计曝光。保留原均匀模式和零GS索引对照，本轮不增加第三全量训练臂。

D/S与T阶段切换保留全部优化器、target、Replay及随机状态。D/S只支持真实8步回合边界恢复；T保存完整环境、资源队列、请求、外部ctx、下一候选、信用和学习状态。未提交的失败前缀计入实际量，不自动清账重跑。

## 验证与停止

DS630原Reward、两项任务均值均优于DS0，可靠性不差后进入T。训练普通波动、孤立探索负峰保留；非有限数，或连续3个严重槽/大量截尾槽且积压增长时停止。大量截尾定义>=10且>=1%。成熟阶段固定验证出现严重槽、大量censor/drop/terminal、非有限数、两项均值任一超过DS630的1.10倍时停止后续训练。10%仅是安全线，最终验收仍为1%。首种子真实学习和全部阶段无安全停止后才执行第二种子，不要求首种子最终成本/1%先通过。

三场景汇总重新累加真实请求分子分母；稳定性逐场景比较；合计部署变化和switch严格减少，总费不增加。best仅固定验证原Reward最大、并列取晚；主测试统一last。无法完成的场景标缺失，不删除失败结果。

## 曲线与入口

每个独立8步或168步回合单独连线，重置处断线；标记DS/T、真实累计训练GS、场景，并提供需求强度、热门服务、部署变化、任务E2E及费用源数据。原Reward和固定评价分开，不平滑、不裁剪负峰。不预先承诺收敛。

在项目根目录：`C:\\tool\\python\\python.exe scripts/exp107_run.py --phase prepare`仅核验与烟测；`--phase all`由用户启动正式两种子训练；`--phase pause`请求安全暂停；`--phase resume`核验身份后续跑；`--phase report`只生成报告。完整恢复支持范围见上文。最终自动生成报告与轻量GitHub备份，不上传模型或大账本。
'''
    (DOC/'PROTOCOL.md').write_text(text,encoding='utf8');return p


def verify(p):
    for f,h in p['dependencies'].items():assert c.sha(f)==h,'Execution code changed: '+f
    for f,z in p['inputs'].items():assert c.sha(f)==z['sha256'],'Source changed: '+f


def smoke(p):
    root=ROOT/'smoke';eng=e.Engine(root,p)
    if (root/'result.json').exists():return c.read(root/'result.json')
    assert not (root/'started.json').exists(),'Incomplete smoke exists: no automatic repetition'
    c.write(root/'started.json',dict(at=c.now().isoformat(),protocol=c.r.fp(p)))
    tick=time.perf_counter();L=e.random_learners(SEEDS[0]);initial=L.hashes();eng.save(L,'initial')
    a=eng.ds_episode(L,case(p,SEEDS[0],'smokeDS'),'DS.base.000',True)
    c.seal_scales(L,c.scales_from_training(root));eng.save(L,'after_DS')
    restored,_=eng.load('after_DS');assert c.digest(restored.state())==c.digest(L.state())
    b=eng.long_episode(restored,case(p,SEEDS[0],'smokeT'),'T.partial',True,stop_after=72,engineering=True)
    L=eng.resumed_learners;assert b['new_T_updates']==16 and not b['complete_episode'] and b['physical_next_period']==73
    eng.save(L,'discarded');again,_=eng.load('discarded');assert c.digest(again.state())==c.digest(L.state())
    rng=random_state();s=e.physical.load_state(root/'states/current.pkl',p)
    assert e.physical.identity(s)==s['fingerprint'] and s['next_period']==73
    s['L'].s.actions=s['initial_S_actions'];restore_random(rng)
    assert c.digest(s['L'].state())==c.digest(L.state()),'Complete physics resume learning state differs'
    x=deepcopy(L.t.sampling);y=deepcopy(again.t.sampling)
    assert np.array_equal(x.integers(len(L.t.replay),size=64),y.integers(len(again.t.replay),size=64))
    other=e.random_learners(SEEDS[1]);assert all(other.hashes()[k]!=initial[k] for k in ('D','S_online','T'))
    rebuilt=e.random_learners(SEEDS[0]);assert rebuilt.hashes()==initial
    result=dict(complete=True,physical_gs=80,counts=L.counts(),new_gradients=dict(D=1,baseline=1,S=64,T=16),
        discarded=True,from_random=True,initial_hashes=initial,final_hashes=L.hashes(),
        DS_seconds=a['seconds'],T_seconds=b['seconds'],wall_seconds=time.perf_counter()-tick,
        models_optimizer_replay_rng_roundtrip=True,full_physics_fingerprint_roundtrip=True,next_batch_exact=True,
        T_prefix_not_terminal=True,actual_T_unique_experiences=len(L.t.replay),formal_started=False)
    c.write(root/'result.json',result);return result


def mature(p,seed,use_t=False):
    """Frozen reference only. Never used by the formal training initialization."""
    from edge_joint.continuous_timing import ContinuousTiming
    if use_t:seed=SEEDS[0]
    path=Path(f'runs/results/EXP093/seed{seed}/resume_latest.pt')
    assert c.sha(path)==p['inputs'][str(path)]['sha256']
    d=torch.load(path,map_location='cpu',weights_only=False);L=e.random_learners(seed)
    L.d.load_state_dict(d['d']);L.s.load_state_dict(d['s']);L.s.actions=d['s_actions']
    L.dopt.load_state_dict(d['d_optimizer']);L.gate.load_state_dict(d['gate']);L.gopt.load_state_dict(d['gate_optimizer'])
    restore_replay(L.sreplay,d['replay']);L.offset=torch.tensor(d['d_credit_offset'])
    L.steps=d['episode']*d['config']['periods'];L.d_updates=d['d_updates'];L.value_updates=d['d_updates']
    if use_t:
        from scripts import exp100_run as old
        t=torch.load('runs/results/EXP100/models/fixed_lambda.last.pt',map_location='cpu',weights_only=False)
        assert t['identity']==old.identity(c.read('runs/results/EXP100/protocol.json'),'fixed_lambda')
        L.t=ContinuousTiming(0,0,0,'B',t['agent']['meta']['scales']);L.t.restore(t['agent'])
        assert old.ahash(L.t)==t['hash']
        # Original EXP100 evaluation loading contract. Target is not used for S inference.
        L.s.target.load_state_dict(L.s.online.state_dict())
    return L


def train_seed(p,seed):
    root=ROOT/f'seed{seed}';eng=e.Engine(root,p);tick=time.perf_counter();start=eng.budget()['completed']
    if (root/'completion.json').exists():return
    if (root/'models/last.pt').exists():L,meta=eng.load('last')
    else:
        L=e.random_learners(seed);meta=dict(done=[],origin='random');eng.save(L,'initial',**meta);eng.save(L,'last',**meta)
        c.write(root/'initialization.json',dict(hashes=L.hashes(),counts=L.counts(),optimizer_states=0,trained_checkpoint_loaded=False))
    done=set(meta['done']);best=meta.get('best');dsbest=meta.get('DS_best')
    def commit(name):
        done.add(name);eng.save(L,'last',done=sorted(done),origin='random',best=best,DS_best=dsbest)
        b=eng.budget();rate=(time.perf_counter()-tick)/max(1,b['completed']-start);left=max(0,p['planned_all_gs']-b['completed'])
        eta=dict(seconds_per_gs=rate,remaining_gs=left,low=(c.now()+timedelta(seconds=left*rate*.8+120)).isoformat(),
                 high=(c.now()+timedelta(seconds=left*rate*1.8+600)).isoformat())
        c.write(ROOT/'progress.json',dict(status='running',seed=seed,last_committed=name,counts=L.counts(),budget=b,eta=eta,at=c.now().isoformat()))
        c.write(root/'transaction.json',dict(job=name,committed=True,at=c.now().isoformat()))
        if name.startswith(('val.','T.','test.','reference.')) or L.d_updates%21==0:print(c.now().isoformat(),seed,name,'Beijing ETA',eta['low'],eta['high'],flush=True)
    pending=root/'models/pending.pt'
    if pending.exists():
        P,pm=eng.load('pending');name=pm['job']
        if name not in done:
            assert pm['result_sha256']==c.sha(root/f'episodes/{name}.json')
            L=P;commit(name)
    def begin(name,train=False):
        previous=c.read(root/'transaction.json') if (root/'transaction.json').exists() else {}
        if train and previous.get('job')==name and not previous.get('committed'):
            current=root/'states/current.json'
            assert name.startswith('T.') and current.exists() and c.read(current)['job']==name,'Incomplete short episode: preserve attempt; no silent retry'
        c.write(root/'transaction.json',dict(job=name,committed=False,at=c.now().isoformat()))
    def train(name,cs,ds):
        nonlocal L
        if name in done:return
        assert not eng.cached(name),'Complete result lacks committed learning state'
        begin(name,True)
        if ds:eng.ds_episode(L,cs,name)
        else:eng.long_episode(L,cs,name,True);L=eng.resumed_learners
        commit(name)
    def validate(name,policy='2h',safe=None):
        nonlocal best,dsbest
        if name in done:return
        begin(name);z=eng.long_episode(L,case(p,seed,'validation'),name,False,policy);score=z['metrics']['reward_sum']
        record=dict(run=name,reward=score)
        if policy is None and (best is None or score>=best['reward']):best=record;eng.save(L,'best',validation=record)
        if policy=='2h' and (dsbest is None or score>=dsbest['reward']):dsbest=record;eng.save(L,'DS.best',validation=record)
        commit(name)
        if safe:
            checks=e.validation_stop(z['metrics'],safe);c.write(root/f'safety.{name}.json',checks)
            if any(checks.values()):raise e.SafetyStop('Fixed evaluation safety stop '+name)
    validate('val.DS.0')
    for i in range(630):
        train(f'DS.base.{i:03d}',case(p,seed,'DS',i),True)
        if i+1 in p['DS_validation']:validate(f'val.DS.{i+1}')
    initial=c.read(root/'episodes/val.DS.0.json')['metrics'];ref=c.read(root/'episodes/val.DS.630.json')['metrics']
    admitted=ref['reward_sum']>initial['reward_sum'] and all(ref[k]<initial[k] for k in ('task_e2e','task_penalized')) and all(ref[k]<=initial[k] for k in ('censored','dropped','terminal','severe'))
    c.write(root/'DS_admission.json',dict(passed=admitted,initial=initial,final=ref))
    if not admitted:raise e.SafetyStop('DS base learning quality not established')
    if 'scales' not in done:
        scales=c.scales_from_training(root);assert scales['source_steps']==5040
        c.seal_scales(L,scales);c.write(root/'sealed_scales.json',scales);commit('scales')
    validate('val.T.0',None) # Random T initialization is an observation, not an extra quality gate.
    for i in range(8):
        train(f'T.base.{i}',case(p,seed,'T',i),False)
        if i+1 in (4,8):validate(f'val.T.{i+1}',None,ref)
    for cycle in range(2):
        for i in range(21):train(f'DS.alt.{cycle}.{i:02d}',case(p,seed,'altDS',cycle*21+i),True)
        validate(f'val.altDS.{cycle}','2h',ref)
        train(f'T.alt.{cycle}',case(p,seed,'altT',cycle),False)
        validate(f'val.altT.{cycle}',None,ref)
    for i in range(3):
        for label,policy in [('initial',None),('last',None),('2h','2h'),('24h','24h'),('keep','keep')]:
            name=f'test.{i}.{label}'
            if name in done:continue
            begin(name);rng=random_state();evaluated=L
            try:
                if label=='initial':evaluated,_=eng.load('initial');c.seal_scales(evaluated,L.t.scales)
                eng.long_episode(evaluated,case(p,seed,'test',i),name,False,policy)
            finally:restore_random(rng)
            commit(name)
        hashes=[c.read(root/f'episodes/test.{i}.{k}.json')['trace_hash'] for k in ('initial','last','2h','24h','keep')]
        assert len(set(hashes))==1,'Test external streams differ'
    for label,use_t in [('DS093',False),('DST100',True)]:
        name='reference.'+label
        if name in done:continue
        begin(name);rng=random_state()
        try:z=eng.long_episode(mature(p,seed,use_t),case(p,seed,'test',0),name,False,None if use_t else '2h')
        finally:restore_random(rng)
        assert z['trace_hash']==c.read(root/'episodes/test.0.2h.json')['trace_hash'];commit(name)
    assert {k:L.counts()[k] for k in p['expected_updates_per_seed']}==p['expected_updates_per_seed']
    c.write(root/'completion.json',dict(complete=True,counts=L.counts(),training_gs=7056,best=best,DS_best=dsbest,protocol=c.r.fp(p)))


def run(p,resume=False):
    verify(p)
    assert (ROOT/'smoke/result.json').exists() and c.read(ROOT/'smoke/result.json')['complete'],'Run --phase prepare first'
    if (ROOT/'stopped.json').exists():
        assert resume and c.read(ROOT/'stopped.json')['status']=='paused','Safety/error stop is not automatically restarted'
    if resume:(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
    with run_lock(ROOT):
        tick=time.perf_counter();status='incomplete';(ROOT/'logs').mkdir(exist_ok=True)
        try:
            for seed in SEEDS:
                if (ROOT/f'seed{seed}/completion.json').exists():continue
                with (ROOT/f'logs/seed{seed}.log').open('a',encoding='utf8') as log:
                    t=time.perf_counter();child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'process.json',dict(supervisor=os.getpid(),worker=child.pid,seed=seed,at=c.now().isoformat()))
                    print(c.now().isoformat(),'formal seed',seed,'PID',child.pid,flush=True);code=child.wait()
                e.physical.append(ROOT/'jobs.jsonl',dict(seed=seed,seconds=time.perf_counter()-t,exit_code=code))
                if code:raise RuntimeError('Worker stopped; no automatic retry')
            status='completed'
        except Exception:
            stop=c.read(ROOT/'stopped.json') if (ROOT/'stopped.json').exists() else {}
            status=stop.get('status','error');c.write(ROOT/'supervisor_error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()))
        e.physical.append(ROOT/'sessions.jsonl',dict(seconds=time.perf_counter()-tick,status=status,at=c.now().isoformat()))
        verify(p);c.write(ROOT/'completion_receipt.json',dict(status=status,budget=e.Engine(ROOT/'accounting',p).budget(),at=c.now().isoformat(),sources_unchanged=True))
        from scripts.exp107_report import report,backup
        report(p);backup(p)


def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',default='prepare',choices=['register','prepare','all','resume','pause','worker','report','backup']);ap.add_argument('--seed',type=int,choices=SEEDS);a=ap.parse_args()
    if a.phase=='pause':c.write(ROOT/'PAUSE_REQUESTED',dict(at=c.now().isoformat()));print('Pause requested; no artificial terminal.');return
    p=register()
    if a.phase in ('register','prepare','all','resume','worker'):verify(p)
    if a.phase=='prepare':
        with run_lock(ROOT):
            c.write(ROOT/'zero_checks.json',zero_checks());z=smoke(p)
            c.write(ROOT/'preparation.json',dict(complete=True,formal_started=False,at=c.now().isoformat(),smoke=z,
                message='Waiting for explicit user launch; no formal training started'))
        from scripts.exp107_report import report
        report(p);print('Preparation complete; formal training NOT started.',flush=True)
    elif a.phase in ('all','resume'):run(p,a.phase=='resume')
    elif a.phase=='worker':
        try:train_seed(p,a.seed)
        except Exception as ex:
            status='paused' if isinstance(ex,e.Paused) else 'safety_stop' if isinstance(ex,e.SafetyStop) else 'error'
            c.write(ROOT/'stopped.json',dict(status=status,seed=a.seed,error=str(ex),trace=traceback.format_exc(),at=c.now().isoformat()));raise
    elif a.phase in ('report','backup'):
        from scripts.exp107_report import report,backup
        report(p)
        if a.phase=='backup':backup(p)


if __name__=='__main__':main()
