"""EXP106 bounded targeted failure reproduction and conditional single-factor repair."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,subprocess,time,traceback
from datetime import timedelta
import torch
import numpy as np
from scripts import exp106_physics as x
from scripts.exp106_replay import VersionRNG,arithmetic_check
from edge_joint.adaptive_storage import publish,run_lock
c=x.c;ROOT=x.ROOT;DOC=Path('research/EXP106');OLD=Path('runs/results/EXP105')
BRANCH='exp106-timing-failure-repair'


def load_source():
    z=torch.load(OLD/'models/DS2.pt',map_location='cpu',weights_only=False)
    assert z['identity']==c.r.fp(c.read(OLD/'protocol.json')) and z['DS_done']==21
    L=c.joint.Learners(z['seed'],z['state']['t']['meta']['scales']);L.restore(z['state'])
    assert c.digest(L.state())==c.digest(z['state'])
    return L,z


def register():
    if (ROOT/'protocol.json').exists():return c.read(ROOT/'protocol.json')
    for folder in ('models','states','fingerprints','node_dispatch','prefix','episodes','compact','logs','updates','figures','done'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    DOC.mkdir(parents=True,exist_ok=True)
    old=c.read(OLD/'protocol.json');L,z=load_source()
    original=next(q for q in old['cases'] if q['part']=='T_train' and q['index']==1)
    fresh=dict(id='EXP106.independent.0',seed=20261113,part='test',index=0,slots=168,split='holdout',
               **{k:c.r.stable_seed('EXP106-v1','test',0,k) for k in ('population','scene','decoder')})
    prior=set()
    def visit(v):
        if isinstance(v,dict):
            for k,a in v.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(a,int):prior.add(a)
                visit(a)
        elif isinstance(v,list):
            for a in v:visit(a)
    for directory in ROOT.parent.glob('EXP*'):
        if directory==ROOT:continue
        for name in ('protocol.json','case_registry.json','learning_plan.json'):
            f=directory/name
            if f.exists():visit(c.read(f))
    keys=[fresh[k] for k in ('population','scene','decoder')];assert len(set(keys))==3 and not set(keys)&prior
    inputs=dict(old['inputs'])
    for f in (OLD/'models/DS2.pt',OLD/'models/start.pt',OLD/'models/mature.pt',OLD/'protocol.json',
              OLD/'prefix/train.T2.jsonl',OLD/'updates/train.T2.jsonl',OLD/'episodes/train.T1.json'):
        inputs[str(f)]=dict(sha256=c.sha(f),bytes=f.stat().st_size)
    for f,v in inputs.items():assert c.sha(f)==v['sha256'],f
    mature=torch.load('runs/results/EXP100/models/fixed_lambda.last.pt',map_location='cpu',weights_only=False)
    assert L.t.state()['replay'][:1336]==mature['agent']['replay']
    t1=c.read(OLD/'episodes/train.T1.json');assert L.t.state()['replay'][1336:]==t1['raw_components']
    versions={}
    for name in ('mature','start','DS2'):
        a=torch.load(OLD/f'models/{name}.pt',map_location='cpu',weights_only=False)
        assert a['identity']==c.r.fp(old)
        versions[name]={k:a['state']['hashes'][k] for k in ('D','S_online','S_target')}
    assert len(set(c.r.fp(v) for v in versions.values()))==3
    deps=c.r.dependencies()
    for f in ('scripts/exp106_run.py','scripts/exp106_physics.py','scripts/exp106_replay.py','scripts/exp105_common.py',
              'scripts/exp104_run.py','scripts/exp102_run.py','scripts/exp100_run.py','scripts/exp093_run.py',
              'scripts/exp093_learning.py','scripts/exp088_run.py','scripts/exp090_run.py'):
        deps[f]=c.sha(f)
    p=dict(experiment='EXP106',branch=BRANCH,base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        started=c.now().isoformat(),candidate=old['candidate'],scales=old['scales'],inputs=inputs,dependencies=deps,
        original_case=original,fresh_case=fresh,source_counts=L.counts(),source_hashes=L.hashes(),versions=versions,
        planned_gs=959,physical_limit=1000,planned_tail_seconds=40,
        budget_plan={'original_prefix':47,'restore_repeat_p41_47':7,'paired_p45_52':16,'two_controls_p1_48':96,
                     'original_suffix_p48_168':121,'repair_training':168,'independent_three_arms':504},
        T_update_plan={'original_complete':334,'restore_repeat':0,'repair':334},D_updates=0,S_updates=0,
        opening=dict(period=45,continuation='KEEP',end=52,tail=False,old_cohort=44,scored_new_cohorts=list(range(45,52))),
        repair='Only uniform Replay sampling restricted to verified current D/S version; keep all records, optimizer, target schedule and updates; sample with replacement, no new warmup',
        gate={'R_better':'new cohorts45..51 penalized mean <=0.90*K; censor/severe no worse; normalized local cost+penalty utility better; original greedy K at45',
              'frozen_normal':'same cohorts1..46 frozen penalty<=1.01*2h and censor/severe no worse; online penalty>1.01*frozen or new failures',
              'old_exposure_required':'>50% actual sampled transitions belong to older verified D/S versions',
              'logic':'exact reconstruction AND old exposure AND (R_better OR frozen_normal)',
              'interpretation':'sufficient to test one sampling factor, NOT proof replay is root cause'},
        acceptance='fresh repair vs same DS2 fixed2h: both task means<=1.01, completion rate not lower, censor/drop/terminal/severe not higher, actual changes/switch less,total no higher; no severe/censor; original failure must also be removed',
        restoration='real cloudpickle environment/simulator/closures/context/requests/RNG/optimizer/replay and pending cohort; no JSON queue reconstruction',
        stopping='nonfinite, identity/flow/restore failure or1000 attempts; original known severe retained for targeted diagnosis; no automatic retry or added cases',
        limitations='one seed, one fresh case; 8-step paired prefix is conditional intervention, not optimal Q or full-episode effect; normal prefix backlog is not terminal failure')
    c.write(ROOT/'protocol.json',p)
    c.write(ROOT/'restoration_audit.json',dict(full_source_state_identical=True,counts=L.counts(),hashes=L.hashes(),
        source_sha256=c.sha(OLD/'models/DS2.pt'),historical_complete_failed_snapshot_exists=False,
        source_replay_verified={'EXP100_mature':1336,'EXP105_T1_A_DS':167,'current_DS2':0},versions=versions,
        sampler_arithmetic=arithmetic_check(),old_output_read_only=True))
    publish(ROOT/'models/initial.pt',dict(identity=c.r.fp(p),seed=L.seed,state=L.state(),variant='original'))
    DOC.joinpath('PROTOCOL.md').write_text('''# EXP106 预登记协议

恢复EXP105完整DS2，保持work060、D/S及T目标/网络/优化器/探索/更新规则。旧实验只读。
第一条正式重放p1–47；独立子进程从完整p40快照再走p41–47，验证恢复后事件、请求、候选、Q、梯度和物理队列指纹。不存在旧p45队列快照，因此不声称与不存在的历史完整快照逐字节比较。
p45同一完整状态、同一候选分别K/R，之后KEEP至p52。普通窗口不加尾部；按原绝对截止统计45–51，旧cohort44单列，52未成熟评分不使用。
同T2需求另跑固定2h及冻结T至48，不称完整回合验收。
只有protocol.json预登记门槛支持时，继续原Replay训练至168，并从同一DS2状态训练一次版本限定Replay对照；其唯一变化为只均匀抽取当前D/S精确版本采集的经验，保留旧池、权重、优化器和更新数，有放回抽样，不新增预热。依赖版本和采样索引全部保存。
新独立场景预登记，原方式last、修复last、相同DS固定2h各168步。最终两项1%时延、逐项可靠性和费用规则不变；要求原失效消除且独立评价支持才能推荐长训。
计划959物理步，硬上限1000；剩余41仅供必要失败恢复，不补实验。完整运行尾部40秒。D/S更新0，T原方式334+修复334=668；重复恢复41–47不经过更新边界，梯度0。前缀和配对普通窗口不尾部、不伪终止。零物理算术测试不更新模型。
不满足证据门槛即结束，不实施猜测性修复。单种子单新评价场景不证明收敛或普遍泛化。全部具体随机键、哈希、选择规则和依赖见结构化protocol.json。
''',encoding='utf8')
    return p


def verify(p):
    revisions=c.read(ROOT/'execution_revision.json') if (ROOT/'execution_revision.json').exists() else {}
    dependencies={**p['dependencies'],**revisions.get('hashes',{})}
    for f,h in dependencies.items():assert c.sha(f)==h,('Changed execution dependency',f)
    for f,v in p['inputs'].items():assert c.sha(f)==v['sha256'],('Changed source',f)


def model(p,name='initial'):
    z=torch.load(ROOT/f'models/{name}.pt',map_location='cpu',weights_only=False);assert z['identity']==c.r.fp(p)
    L=c.joint.Learners(z['seed'],p['scales']);L.restore(z['state']);return L


def save_model(p,L,name,variant):
    source=torch.load(ROOT/'models/initial.pt',map_location='cpu',weights_only=False)
    L.s.actions=source['state']['s_actions']
    publish(ROOT/f'models/{name}.pt',dict(identity=c.r.fp(p),seed=L.seed,state=L.state(),variant=variant))


def subset(z,a,b,scales):
    rows=[r for r in z['rows'] if a<=r['period']<=b]
    P=sum(sum(r['penalized_delays']) for r in rows);N=sum(r['requests'] for r in rows)
    C=sum(r['holding_cost']+r['switch_cost'] for r in rows)
    return dict(N=N,P=P,penalty=P/N,cost=C,utility=-C/scales['C0']-P/scales['P0'],
                censored=sum(r['censored'] for r in rows),severe=sum(r['reward_raw']<=-20 for r in rows),
                backlog=[r['backlog_out'] for r in rows])


def decision(p):
    z={n:c.read(ROOT/f'episodes/{n}.json') for n in ('original','repeat','pair.K','pair.R','control.2h','control.frozen')}
    for k in ('original','repeat'):
        old=x.rows_read(OLD/'updates/train.T2.jsonl');new=x.rows_read(ROOT/f'updates/{k}.jsonl')
        if k=='repeat':old=[a for a in old if a['period']>40]
        assert new==old,('Historical update mismatch',k)
    for period in range(42,48):
        assert c.read(ROOT/f'fingerprints/original.p{period}.json')==c.read(ROOT/f'fingerprints/repeat.p{period}.json')
    assert z['original']['trace_hash']==z['repeat']['trace_hash']
    assert z['pair.K']['trace_hash']==z['pair.R']['trace_hash']
    assert z['control.2h']['trace_hash']==z['control.frozen']['trace_hash']
    old_samples=sum(i<1503 for u in x.rows_read(ROOT/'updates/original.jsonl') for i in u['indices'])
    total=64*len(x.rows_read(ROOT/'updates/original.jsonl'));exposure=old_samples/total
    k=subset(z['pair.K'],45,51,p['scales']);r=subset(z['pair.R'],45,51,p['scales'])
    oldK=subset(z['pair.K'],44,44,p['scales']);oldR=subset(z['pair.R'],44,44,p['scales'])
    online=subset(z['original'],1,46,p['scales']);fixed=subset(z['control.2h'],1,46,p['scales']);frozen=subset(z['control.frozen'],1,46,p['scales'])
    greedy=c.read(ROOT/'opening45.json')['Q'];isK=int(np.argmax(greedy))==0
    repair_by_R=isK and r['penalty']<=.90*k['penalty'] and r['utility']>k['utility'] and all(r[q]<=k[q] for q in ('censored','severe'))
    frozen_normal=frozen['penalty']<=1.01*fixed['penalty'] and all(frozen[q]<=fixed[q] for q in ('censored','severe'))
    online_worse=online['penalty']>1.01*frozen['penalty'] or any(online[q]>frozen[q] for q in ('censored','severe'))
    permit=exposure>.5 and (repair_by_R or frozen_normal and online_worse)
    out=dict(exact_historical_rows_and_gradients=True,complete_state_restore_and_repeat_match=True,
        historical_complete_queue_unavailable=True,pair_new_cohorts={'K':k,'R':r},affected_old_cohort44={'K':oldK,'R':oldR},
        same_cohorts1_46={'online':online,'fixed2h':fixed,'frozenT':frozen},old_DS_sample_fraction=exposure,
        old_DS_sample_draws=old_samples,total_sample_draws=total,Q45=greedy,
        conditions=dict(R_better=bool(repair_by_R),frozen_normal=bool(frozen_normal),online_worse=bool(online_worse)),
        permit_single_repair=bool(permit),note='Evidence supports testing sampling factor only; not proof of unique cause')
    c.write(ROOT/'decision.json',out);return out


def worker(p,job):
    verify(p)
    if job=='original':s=x.initial(p,model(p),p['original_case']);x.execute(p,s,job,47,train=True,capture=True)
    elif job=='repeat':s=x.load_state(ROOT/'states/restore40.pkl',p);x.execute(p,s,job,47,train=True,capture=True)
    elif job.startswith('pair.'):
        s=x.load_state(ROOT/'states/opening45.pkl',p);x.execute(p,s,job,52,policy='keep',first_action=int(job.endswith('R')))
    elif job.startswith('control.'):
        s=x.initial(p,model(p),p['original_case']);x.execute(p,s,job,48,policy='2h' if job.endswith('2h') else None)
    elif job=='decision':decision(p)
    elif job=='original_full':
        assert c.read(ROOT/'decision.json')['permit_single_repair']
        s=x.load_state(ROOT/'states/original.resume.pkl',p);x.execute(p,s,'original',168,train=True)
        save_model(p,s['L'],'original.last','original')
    elif job=='repair':
        assert c.read(ROOT/'decision.json')['permit_single_repair']
        L=model(p);L.t.sampling=VersionRNG(L.t.sampling);s=x.initial(p,L,p['original_case'])
        x.execute(p,s,'repair',168,train=True);save_model(p,L,'repair.last','current_DS_version')
    elif job.startswith('test.'):
        name=job.split('.')[1];L=model(p,'initial' if name=='2h' else name+'.last')
        before=c.digest(L.state());s=x.initial(p,L,p['fresh_case']);x.execute(p,s,job,168,policy='2h' if name=='2h' else None)
        assert c.digest(L.state())==before,'Evaluation changed full learning state'
    else:raise ValueError(job)
    c.write(ROOT/f'done/{job}.json',dict(at=c.now().isoformat(),budget=x.budget(),protocol=c.r.fp(p)))


def run(p):
    from scripts.exp106_report import report
    jobs=['original','repeat','pair.K','pair.R','control.2h','control.frozen','decision','original_full','repair','test.original','test.repair','test.2h']
    with run_lock(ROOT):
        status='incomplete';tick=time.perf_counter()
        try:
            for job in jobs:
                if job=='original_full' and not c.read(ROOT/'decision.json')['permit_single_repair']:
                    status='completed_no_supported_repair';break
                if (ROOT/f'done/{job}.json').exists():continue
                with (ROOT/f'logs/{job}.log').open('a',encoding='utf8') as log:
                    t=time.perf_counter();child=subprocess.Popen([sys.executable,'-u',__file__,'--phase','worker','--job',job],stdout=log,stderr=subprocess.STDOUT)
                    c.write(ROOT/'progress.json',dict(status='running',job=job,pid=child.pid,at=c.now().isoformat()))
                    print(c.now().isoformat(),job,'PID',child.pid,flush=True);child.wait()
                x.append(ROOT/'jobs.jsonl',dict(job=job,seconds=time.perf_counter()-t,exit_code=child.returncode))
                if child.returncode:raise RuntimeError('Worker failed; no automatic retry: '+job)
                b=x.budget();spent=sum(v['seconds'] for v in x.rows_read(ROOT/'jobs.jsonl'))
                rate=spent/max(1,b['completed']);remaining=max(0,p['planned_gs']-b['completed'])
                eta=dict(seconds_per_step=rate,remaining_plan=remaining,low=(c.now()+timedelta(seconds=remaining*rate*.8+60)).isoformat(),
                         high=(c.now()+timedelta(seconds=remaining*rate*1.8+180)).isoformat())
                c.write(ROOT/'eta.json',eta);print('Beijing ETA',eta['low'],eta['high'],flush=True)
            else:status='completed_repair_and_independent_test'
        except Exception:c.write(ROOT/'error.json',dict(trace=traceback.format_exc(),at=c.now().isoformat()))
        x.append(ROOT/'sessions.jsonl',dict(seconds=time.perf_counter()-tick,status=status,at=c.now().isoformat()))
        c.write(ROOT/'progress.json',dict(status=status,pid=None,at=c.now().isoformat()))
        verify(p);c.write(ROOT/'completion_receipt.json',dict(status=status,budget=x.budget(),old_sources_unchanged=True,at=c.now().isoformat()))
        report(p)


def main():
    torch.set_num_threads(1);a=argparse.ArgumentParser();a.add_argument('--phase',default='all',choices=['register','all','worker','report']);a.add_argument('--job');args=a.parse_args()
    p=register()
    if args.phase=='all':run(p)
    elif args.phase=='worker':worker(p,args.job)
    elif args.phase=='report':
        from scripts.exp106_report import report
        report(p)

if __name__=='__main__':main()
