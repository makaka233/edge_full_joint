"""Bounded Seed17 replication and untouched Seed13 extra evaluation."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from copy import deepcopy
import subprocess,time,traceback
from datetime import timedelta
import numpy as np
import torch
from scripts import exp110_run as reuse
from edge_joint.adaptive_storage import random_state,restore_random,run_lock
c,physics,prior,old=reuse.c,reuse.physics,reuse.prior,reuse.old
ROOT=Path('runs/results/EXP111');DOC=Path('research/EXP111')
SOURCE=Path('runs/results/EXP107/seed20261117');BASE13=Path('runs/results/EXP110')
reuse.ROOT=ROOT;reuse.DOC=DOC;reuse.HISTORY=ROOT;reuse.SOURCE=SOURCE
old.ROOT=ROOT;old.DOC=DOC;old.SOURCE=SOURCE


def source(seed=20261117):
    root=Path(f'runs/results/EXP107/seed{seed}');rng=random_state()
    try:
        L,z=prior.Engine(root,c.read(root.parent/'protocol.json'),root.parent).load('last')
        assert L.seed==seed and L.t.arm=='B' and L.t.lam==1 and L.t.online.encoder[0].in_features==54
        return L,z
    finally:restore_random(rng)
old.source=source


def case(seed,part,i):
    return dict(id=f'EXP111.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=168,
        split='train' if part=='train' else 'holdout',
        **{k:c.r.stable_seed('EXP111-v1',seed,part,i,k) for k in ('population','scene','decoder')})


def register():
    ROOT.mkdir(exist_ok=True,parents=True);DOC.mkdir(exist_ok=True,parents=True)
    if (ROOT/'protocol.json').exists():return c.read(ROOT/'protocol.json')
    src=c.read(BASE13/'protocol.json');L,z=source();oldp=c.read(SOURCE.parent/'protocol.json')
    assert L.t.current_version==__import__('edge_joint.constrained_timing',fromlist=['fingerprint']).fingerprint(prior.version(L,oldp))
    state=deepcopy(L.state());restored,_=source();restored.restore(state);assert c.digest(restored.state())==c.digest(state)
    rows=c.read(SOURCE/'episodes/test.0.last.json')['rows'];errors=[]
    for r in rows[1:]:
        act,q,_=restored.t.act([*r['timing_observation'],(169-r['period'])/167],0)
        assert act==r['t_action'];errors.append(float(np.max(np.abs(np.asarray(q)-r['q_centered']))))
    assert max(errors)<1e-6
    cases=dict(train=[case(20261117,'train',i) for i in range(3)],test=[case(20261117,'test',i) for i in range(2)],
        extra=[case(20261113,'test',i) for i in range(2)])
    used=set()
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(x,int):used.add(x)
                visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for name in ('protocol.json','learning_plan.json','case_registry.json'):
        for f in ROOT.parent.glob('EXP*/'+name):visit(c.read(f))
    keys=[x[k] for group in cases.values() for x in group for k in ('population','scene','decoder')]
    assert len(keys)==len(set(keys)) and not set(keys)&used
    files=[SOURCE/'models/last.pt',SOURCE.parent/'protocol.json',SOURCE/'episodes/test.0.last.json',BASE13/'protocol.json',
        BASE13/'models/control.last.pt',BASE13/'models/ranking.last.pt',Path('runs/results/EXP107/seed20261113/models/last.pt')]
    deps={f:c.sha(f) for f in src['dependencies']};deps['scripts/exp111_run.py']=c.sha('scripts/exp111_run.py')
    p=dict(experiment='EXP111',branch='exp111-ranking-cross-seed',base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        candidate=src['candidate'],DS_execution_identity=src['DS_execution_identity'],sampling_mode='current_version',
        source_DS_version=L.t.current_version,source_scales=L.t.scales,cases=cases,physical_limit=3600,planned_GS=3441,
        optimization=src['optimization'],evaluation=src['evaluation'],paired=src['paired'],dependencies=deps,
        inputs={str(f):dict(sha256=c.sha(f),bytes=f.stat().st_size) for f in files},registered=c.now().isoformat(),
        selection=src['selection'],budget=dict(collection=504,replay_max=477,paired=108,seed17_test=1344,seed13_test=1008,tail_seconds=136),
        stopping='No outcome-dependent selection or extension. All finite failures retained; identity/nonfinite/budget failures stop. No automatic retry.',
        promotion='Each seed aggregate completed and penalized <=1.01 sameDS2h, per-scene reliability not worse, changes/switch lower,total no higher; Ranking must offer cost/performance improvement over Control in both seeds. No tradeoff cherry-picking.')
    c.write(ROOT/'zero_audit.json',dict(source_sha=c.sha(SOURCE/'models/last.pt'),source_identity=z['identity'],hashes=L.hashes(),counts=L.counts(),
        DS_version=L.t.current_version,full_restore=True,max_Q_error=max(errors),actions_matched=167,new_gradients=0))
    for arm in ('control','ranking'):
        ck=torch.load(BASE13/f'models/{arm}.last.pt',map_location='cpu',weights_only=False)
        assert ck['identity']==c.r.fp(src) and ck['arm']==arm and ck['new_updates']==1002
        ll,_=source(20261113);ll.t=old.RankingTiming(1,2,3,'B',ck['state']['t']['meta']['scales']);ll.restore(ck['state'])
        assert c.digest(ll.state())==c.digest(ck['state'])
    c.write(ROOT/'protocol.json',p);prior.Engine(ROOT,p,ROOT)
    (DOC/'PROTOCOL.md').write_text('''# EXP111 预登记：跨种子复现与最终晋级

Seed17从EXP107完整last恢复，D/S冻结，原T贪心采集三个新168步训练回合。沿用EXP110动作前53维观测中15/19项反变换的压力差；每回合p2..159选择最大差值点（并列较早），及相隔至少16步的绝对差最小点（并列优先非正再较早）。规则在采集前登记，六个实际点在任何分支前封存，不使用物理结果筛选。按原随机流恢复必要前缀，完整队列/上下文/RNG/唯一候选校验。

六点K/R各8步加1普通结算步；仅第一动作不同，其后同冻结源T。全部正负及近零标签保留。Control与Ranking相同完整源学习状态、501事实经验、96分支转移和同采样索引，各1002次更新。唯一差异为EXP110辅助项权重0/0.1，不修改Reward、C0/P0、lambda=1、gamma=1、b0、网络、target规则及版本化Replay。Seed13直接读取EXP110两臂完整状态，不重新训练。

Seed17两新场景各before/control/ranking/2h；Seed13另两新场景各control/ranking/2h。Seed13 before仅引用EXP110既有同流三者结果，不将历史before与新流当成受控比较。旧失败回归只引用既有记录，不新增故障筛选。每种子分别按请求分子分母汇总，完成及惩罚E2E<=同D/S2h的1.01倍；逐场景严重/censor/drop/terminal不增加且完成率不降；合计变化/switch严格少、total不增。与Control直接比较，不以跨种子合并掩盖失败。晋级还要求两个种子均有Ranking对Control的独立性能—费用收益，不仅通过绝对门槛。未复现则结束、不再搜索。

物理计划最坏3441GS：采集504、前缀最多477、分支108、Seed17评价1344、Seed13评价1008。硬上限3600，余量仅必要工程重试，不增加场景。正常tail136秒；新增T梯度2004，D/S/工程更新0。暂停在完整任务边界；同协议恢复不清预算，未提交梯度不得静默重复。所有原始点保留、回合断线。

运行 C:\\tool\\python\\python.exe scripts/exp111_run.py --phase all；暂停pause、恢复resume、只报告report。自动顺序执行及最终归档，不需人工长期监视。EXP107从零分阶段成果、EXP110/111成熟模型后期T改进、从零全程Ranking尚未验证，三者严格分开。
''',encoding='utf8')
    return p


def collect(p,engine,i):
    run=f'collect.{i}';path=ROOT/f'states/{run}.resume.pkl'
    if path.exists():s=physics.load_state(path,p)
    else:
        L,_=source();s=physics.initial(p,L,p['cases']['train'][i])
    with old.physical_io(p,engine,s,run):physics.execute(p,s,run,168)


def selection(p):
    c.write(ROOT/'opening_manifest.json',dict(points=[]))
    points,candidates=reuse.select_points()
    c.write(ROOT/'selection_sealed.json',dict(points=points,at=c.now().isoformat(),rule=p['selection']))
    c.write(ROOT/'selection_candidates.json',candidates)
    c.write(ROOT/'execution_plan.json',dict(points=points,replay_ends=[max(x['period'] for x in points if x['episode']==i) for i in range(3)]))


def evaluate13(p,engine,i,arm):
    engine.seed=20261113
    L,_=source(20261113)
    ds_before=c.digest(c.legacy.ds_state(L))
    if arm!='2h':
        z=torch.load(BASE13/f'models/{arm}.last.pt',map_location='cpu',weights_only=False)
        assert z['identity']==c.r.fp(c.read(BASE13/'protocol.json'))
        L.t=old.RankingTiming(1,2,3,'B',z['state']['t']['meta']['scales']);L.restore(z['state'])
        assert c.digest(L.state())==c.digest(z['state'])
    assert c.digest(c.legacy.ds_state(L))==ds_before,'Seed13 evaluation must use the same unchanged EXP107 D/S'
    engine.long_episode(L,p['cases']['extra'][i],f'extra.{i}.{arm}',False,'2h' if arm=='2h' else None)


def worker(p,job):
    old.verify(p);engine=prior.Engine(ROOT,p,ROOT)
    engine.seed=20261117
    if job.startswith('collect.'):collect(p,engine,int(job.split('.')[1]))
    elif job=='selection':selection(p)
    elif job.startswith('replay.'):
        # Keep protocol identity immutable: helpers receive a read-only mapping of execution metadata via lookup.
        reuse.replay(p,engine,int(job.split('.')[1]))
    elif job=='seal':reuse.seal_restored(p)
    elif job.startswith('pair.'):
        _,i,a=job.split('.');old.paired(p,engine,int(i),int(a))
    elif job=='labels':
        reuse.labels(p)
        data=c.read(ROOT/'shared_data.json');data.pop('reused_EXP109_factual',None)
        data.update(new_EXP111_factual=501,interpretation='501 new Seed17 facts and 96 branch transitions from 6 sealed openings; no reused EXP109 facts')
        c.write(ROOT/'shared_data.json',data)
    elif job.startswith('train.'):old.train(p,engine,job.split('.')[1])
    elif job.startswith('test.'):
        _,i,a=job.split('.');old.evaluate(p,engine,'test',int(i),a)
    elif job.startswith('extra.'):
        _,i,a=job.split('.');evaluate13(p,engine,int(i),a)
    else:raise ValueError(job)
    c.write(ROOT/f'done/{job}.json',dict(protocol=c.r.fp(p),at=c.now().isoformat(),budget=engine.budget()))


class ExecutionProtocol(dict):
    def __getitem__(self,k):
        if k in ('points','replay_ends'):return c.read(ROOT/'execution_plan.json')[k]
        return super().__getitem__(k)


def run(p,resume=False):
    engine=prior.Engine(ROOT,p,ROOT);status='incomplete';tick=time.perf_counter()
    jobs=[f'collect.{i}' for i in range(3)]+['selection']+[f'replay.{i}' for i in range(3)]+['seal']
    jobs += [f'pair.{i}.{a}' for i in range(6) for a in (0,1)]+['labels','train.control','train.ranking']
    jobs += [f'test.{i}.{a}' for i in range(2) for a in ('before','control','ranking','2h')]
    jobs += [f'extra.{i}.{a}' for i in range(2) for a in ('control','ranking','2h')]
    with run_lock(ROOT):
        if resume:(ROOT/'PAUSE_AFTER_JOB').unlink(missing_ok=True)
        try:
            print('EXP111',c.now().isoformat(),'cap3600GS, maximum planned3441GS, T2004',flush=True)
            for job in jobs:
                done=ROOT/f'done/{job}.json'
                if done.exists():assert c.read(done)['protocol']==c.r.fp(p);continue
                if (ROOT/'PAUSE_AFTER_JOB').exists():status='paused';break
                start=time.perf_counter()
                with (ROOT/f'logs/{job}.log').open('a',encoding='utf8') as log:
                    proc=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',job],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'progress.json',dict(status='running',job=job,pid=proc.pid,at=c.now().isoformat(),budget=engine.budget()))
                    print(c.now().isoformat(),job,proc.pid,flush=True);code=proc.wait()
                physics.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-start,exit_code=code))
                if code:raise RuntimeError('Worker failed; no automatic retry: '+job)
                b=engine.budget();seconds=sum(x['seconds'] for x in physics.rows_read(ROOT/'jobs.jsonl'));rate=seconds/max(1,b['completed'])
                planned=3441
                if (ROOT/'execution_plan.json').exists():planned=504+sum(c.read(ROOT/'execution_plan.json')['replay_ends'])+108+2352
                remaining=max(0,planned-b['completed']);eta=dict(rate=rate,remaining=remaining,low=(c.now()+timedelta(seconds=.8*remaining*rate+120)).isoformat(),high=(c.now()+timedelta(seconds=1.5*remaining*rate+300)).isoformat())
                c.write(ROOT/'eta.json',eta);print('Beijing ETA',eta,flush=True)
            else:status='complete'
        except Exception:
            c.write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()));traceback.print_exc()
        physics.append(ROOT/'sessions.jsonl',dict(status=status,seconds=time.perf_counter()-tick,at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,pid=None,budget=engine.budget(),at=c.now().isoformat()))
    from scripts.exp111_report import report
    report(p)


def main():
    torch.set_num_threads(1);parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','resume','worker','register','report','pause'],default='all');parser.add_argument('--job');a=parser.parse_args()
    if a.phase=='pause':(ROOT/'PAUSE_AFTER_JOB').write_text(c.now().isoformat(),encoding='utf8');return
    p=ExecutionProtocol(register())
    if a.phase in ('all','resume','worker'):old.verify(p)
    if a.phase in ('all','resume'):run(p,a.phase=='resume')
    elif a.phase=='worker':worker(p,a.job)
    elif a.phase=='report':
        from scripts.exp111_report import report
        report(p)


if __name__=='__main__':main()
