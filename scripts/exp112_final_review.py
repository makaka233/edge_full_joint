"""Independent EXP112 final audit and frozen evaluation. Never calls training."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,time,math,hashlib,argparse,subprocess
from collections import Counter,defaultdict
from copy import deepcopy
from datetime import timedelta
import numpy as np
import torch
from scripts import exp112_engine as e,exp112_run as source
from edge_joint.adaptive_storage import run_lock
from scripts.exp107_report import offset

c=e.c;SRC=Path('runs/results/EXP112');ROOT=Path('runs/results/EXP112_FINAL');DOC=Path('research/EXP112_FINAL')
BASE='e29386fd797c98d820b7315500a4a417db27e9e7';SEEDS=(20261113,20261117)

def read(f):return c.read(f)
def write(f,z):c.write(f,z)
def digest_bytes(v):return hashlib.sha256(json.dumps(v,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def bucket(u):return min(3,max(0,(u-2500)//500))

def check_metrics(z):
    rows=z['rows'];m=z['metrics'];ledger=z['ledger']
    assert len({q['id'] for q in ledger})==len(ledger)==m['requests']
    done=[q['finish']-q['arrival'] for q in ledger if q['finish'] is not None]
    penalty=[x for r in rows for x in r['penalized_delays']]
    assert len(penalty)==len(ledger) and sum(r['true_completed'] for r in rows)==len(done)
    vals=dict(completed=len(done),task_completed_sum=sum(done),penalized_sum=sum(penalty),
        task_e2e=np.mean(done),task_penalized=np.mean(penalty),p99=np.quantile(penalty,.99),
        completed_p99=np.quantile(done,.99),reward_sum=sum(r['reward_raw'] for r in rows),
        censored=sum(r['censored'] for r in rows),dropped=sum(r['drops'] for r in rows),
        terminal=sum(q['finish'] is None for q in ledger),severe=sum(r['reward_raw']<=-20 for r in rows),
        total=sum(r['holding_cost']+r['switch_cost'] for r in rows))
    for k,v in vals.items():assert math.isclose(v,m[k],rel_tol=1e-9,abs_tol=1e-6),(z['run'],k,v,m[k])
    assert sum(r['requests'] for r in rows)==len(ledger)
    return digest_bytes([[q[k] for k in ('id','user','arrival','service','access')] for q in ledger])

def population_analysis(z):
    groups=[dict(periods=0,requests=0,completed=0,completed_sum=0.,penalty_sum=0.,censored=0,dropped=0,
        terminal=0,severe=0,changes=0,R=0,KEEP=0,cpu=[],link=[],backlog=[],done=[],penalty=[],cost=0.) for _ in range(4)]
    done_by=defaultdict(list);terminal=Counter()
    for q in z['ledger']:
        i=min(167,int(q['arrival']//24))
        if q['finish'] is not None:done_by[i].append(q['finish']-q['arrival'])
        else:terminal[i]+=1
    descriptive=[]
    for i,r in enumerate(z['rows']):
        life=r['lifecycle'];u=life['active_users'];g=groups[bucket(u)];done=done_by[i];pen=r['penalized_delays']
        cpu=np.mean([x['utilization'] for x in r['cpu']]);link=np.mean([x['utilization'] for x in r['wired']])
        change=int(i>0 and r['active_matrix']!=r['old_matrix']);a=r.get('timing_audit') or {}
        g['periods']+=1;g['requests']+=r['requests'];g['completed']+=len(done);g['completed_sum']+=sum(done);g['penalty_sum']+=sum(pen)
        for k,v in [('censored',r['censored']),('dropped',r['drops']),('terminal',terminal[i]),('severe',int(r['reward_raw']<=-20)),
                    ('changes',change),('R',int(r.get('t_action')==1 and i>0)),('KEEP',int(r.get('t_action')==0)),('cost',r['holding_cost']+r['switch_cost'])]:g[k]+=v
        g['done'].extend(done);g['penalty'].extend(pen);g['cpu'].append(float(cpu));g['link'].append(float(link));g['backlog'].append(r['backlog_out'])
        descriptive.append(dict(period=i+1,users=u,regions=life['region_users'],joined=life['joined'],left=life['left'],
            requests=r['requests'],rate=r['requests']/24,expected_rate=r['demand_rate'],reward=r['reward_raw'],
            completed_sum=sum(done),completed=len(done),penalty_sum=sum(pen),completed_ms=1000*np.mean(done) if done else None,
            penalty_ms=1000*np.mean(pen),p99_ms=1000*np.quantile(pen,.99),censored=r['censored'],backlog=r['backlog_out'],
            cpu_mean=float(cpu),cpu_max=max(x['utilization'] for x in r['cpu']),link_mean=float(link),
            cpu_pending=sum(x['work_pending'] for x in r['cpu']),link_pending=sum(x['work_pending'] for x in r['wired']),
            action=r.get('t_action'),change=change,replicas=r['active_replicas'],
            pressure_old=max(a.get('pressure_old',[0.])),pressure_candidate=max(a.get('pressure_new',[0.])),
            candidate_changes=a.get('changed_bits',0),holding=r['holding_cost'],switch=r['switch_cost']))
    for i,g in enumerate(groups):
        g['interval']=['[2500,3000)','[3000,3500)','[3500,4000)','[4000,4500]'][i]
        g['completed_ms']=1000*g['completed_sum']/g['completed'] if g['completed'] else None
        g['penalty_ms']=1000*g['penalty_sum']/g['requests'] if g['requests'] else None
        g['completed_p99_ms']=1000*float(np.quantile(g.pop('done'),.99)) if g['completed'] else None
        g['penalty_p99_ms']=1000*float(np.quantile(g.pop('penalty'),.99)) if g['requests'] else None
        for k in ('cpu','link','backlog'):
            arr=g.pop(k);g[k+'_mean']=float(np.mean(arr)) if arr else None;g[k+'_max']=max(arr) if arr else None
    return dict(bins=groups,rows=descriptive,metrics=z['metrics'],case=z['case'],flow=check_metrics(z))

def audit():
    ROOT.mkdir(exist_ok=True);DOC.mkdir(exist_ok=True);p=source.register();source.verify(p)
    subprocess.check_call(['git','merge-base','--is-ancestor',BASE,'HEAD'])
    manifest=read(SRC/'local_manifest.json');evidence={};seed_results={};original_budget=read(SRC/'physical_budget.json')
    assert read(SRC/'completion_receipt.json')['status']=='completed'
    for seed in SEEDS:
        root=SRC/f'seed{seed}';eng=e.Engine(root,p)
        init,im=eng.load('initial');rebuilt=e.random_learners(seed)
        assert init.hashes()==rebuilt.hashes()==read(root/'initialization.json')['hashes']
        assert all(init.counts()[k]==0 for k in ('D','baseline','S','T','S_replay','T_replay'))
        assert all(not o.state for o in (init.dopt,init.gopt,init.s.optimizer,init.t.optimizer))
        models={}
        for label in ('initial','last','best'):
            path=root/f'models/{label}.pt';h=c.sha(path);assert manifest[str(path)]['sha256']==h
            L,meta=eng.load(label);assert c.digest(L.state())==c.digest(meta['state'])
            models[label]=dict(sha256=h,hashes=L.hashes(),counts=L.counts(),best=meta.get('validation'),
                replay_versions=dict(Counter(t.ds_version for t in L.t.replay.data)),current_version=L.t.current_version,
                optimizer_entries=[len(o.state) for o in (L.dopt,L.gopt,L.s.optimizer,L.t.optimizer)])
        assert {k:models['last']['counts'][k] for k in p['expected_updates_per_seed']}==p['expected_updates_per_seed']
        assert models['last']['counts']['T_decisions']==1670
        done=read(root/'completion.json');assert done['complete'] and done['training_gs']==7056
        curves=[];vals=[];tests={};training_gs=0
        files=sorted((root/'compact').glob('*.json'),key=lambda f:(offset(f.stem),f.stem))
        for f in files:
            z=read(f);full=root/'episodes'/f.name;h=c.sha(full)
            assert manifest[str(full)]['sha256']==h,str(full)
            evidence[str(full)]=h
            assert z['protocol']==c.r.fp(p)
            if z['run'].startswith(('DS.','T.')):
                training_gs+=len(z['rows']);curves.append(dict(run=z['run'],start=offset(z['run']),stage=z['stage'],
                    metrics=z['metrics'],rows=[dict(gs=offset(z['run'])+x['period'],reward=x['reward_raw'],
                        completed_ms=1000*x['true_completed_sum']/x['true_completed'] if x['true_completed'] else None,
                        penalty_ms=1000*x['penalized_delay_sum']/x['requests'],users=x['lifecycle']['active_users'],
                        regions=x['lifecycle']['region_users'],action=x.get('t_action'),backlog=x['backlog_out'],
                        censored=x['censored']) for x in z['rows']]))
            elif z['run'].startswith('val.'):
                fullz=read(full);check_metrics(fullz)
                vals.append(dict(run=z['run'],gs=offset(z['run']),metrics=z['metrics'],flow=z['user_trace_hash']))
            elif z['run'].startswith('test.'):
                fullz=read(full);analysis=population_analysis(fullz)
                tests[z['run']]=analysis
                write(ROOT/f'analysis/seed{seed}.{z["run"]}.json',analysis)
        assert training_gs==7056 and len(vals)==10 and len(tests)==20
        assert len({v['flow'] for v in vals})==1
        for i in range(4):
            same=[tests[f'test.{i}.{label}'] for label in ('initial','last','2h','24h','keep')]
            assert len({x['flow'] for x in same})==1 and all(x['case']==same[0]['case'] for x in same)
        ds={x['run']:x['metrics'] for x in vals}
        learned=all(ds['val.DS.630'][k]<ds['val.DS.0'][k] for k in ('task_e2e','task_penalized')) and ds['val.DS.630']['reward_sum']>ds['val.DS.0']['reward_sum']
        latest=[ds[f'val.altT.{i}'] for i in (0,1)]
        stable=all(m['severe']==m['censored']==m['terminal']==0 for m in latest)
        a=c.summarize_evaluation([dict(metrics=tests[f'test.{i}.last']['metrics']) for i in range(4)])
        b=c.summarize_evaluation([dict(metrics=tests[f'test.{i}.initial']['metrics']) for i in range(4)])
        improved=a['reward_sum']>b['reward_sum'] and all(a[k]<b[k] for k in ('task_e2e','task_penalized'))
        seed_results[str(seed)]=dict(models=models,DS_learning=bool(learned),late_validation_stable=stable,
            test_learning=bool(improved),criterion_A=bool(learned and stable and improved),validation=vals,
            initial_aggregate=b,last_aggregate=a,completed_training_gs=training_gs)
        write(ROOT/f'analysis/seed{seed}.training.json',curves)
        print('Audited seed',seed,'A=',seed_results[str(seed)]['criterion_A'],flush=True)
    attempts=[json.loads(x) for x in (SRC/'attempts.jsonl').read_text().splitlines()];grads=[json.loads(x) for x in (SRC/'gradient_attempts.jsonl').read_text().splitlines()]
    assert len([x for x in attempts if x['start']])==original_budget['attempted']
    assert len([x for x in attempts if not x['start']])==original_budget['completed']
    # Each formal physical step has exactly one start and one completion, including resumed T prefixes.
    formal=[x for x in attempts if x['root'] in (str(SRC/f'seed{s}') for s in SEEDS)]
    keys=Counter((x['root'],x['run'],x['period'],x['start']) for x in formal)
    assert all(v==1 for v in keys.values()) and len(formal)==2*24192
    for k in ('D','baseline','S','T'):
        assert sum(g['counts'].get(k,0) for g in grads if not g['engineering'])==original_budget[k]
    assert sum(x['tail'] for x in attempts if not x['start'])==original_budget['tail_completed']
    for name in ('evaluation_repair/recovery.json','checkpoint_repair/recovery.json','training_safety_revision/authorization.json','training_stop_audit/audit.json'):
        evidence[str(SRC/name)]=c.sha(SRC/name)
    # Original severe prefix remains present in the completed training episode.
    failure=read(SRC/'seed20261117/episodes/T.base.1.json')
    assert all(failure['rows'][i-1]['reward_raw']<=-20 for i in (67,68,69))
    assert original_budget==read(SRC/'physical_budget.json')
    result=dict(passed=True,at=c.now().isoformat(),source_protocol=c.r.fp(p),source_budget=original_budget,
        per_seed=seed_results,evidence_sha256=evidence,formal_gs=24192,no_duplicate_formal_steps=True,
        gradients_reconciled=True,all_test_metrics_recomputed=True,all_historical_five_arm_flows_identical=True,
        historical_failure_preserved=True,source_unchanged=True,additional_gs=0)
    write(ROOT/'audit.json',result);return result

def register():
    if (ROOT/'protocol.json').exists():return read(ROOT/'protocol.json')
    a=read(ROOT/'audit.json');assert a['passed'];p=source.register();source.verify(p)
    used=set()
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ('population','scene','decoder','decoder_key','plan_seed') and isinstance(v,int):used.add(v)
                walk(v)
        elif isinstance(x,list):
            for v in x:walk(v)
    for folder in Path('runs/results').glob('EXP*'):
        if folder==ROOT:continue
        for name in ('protocol.json','learning_plan.json','case_registry.json'):
            f=folder/name
            if f.exists():walk(read(f))
    cases=[];allkeys=[]
    for seed in SEEDS:
        for i,mode in enumerate(('grow','fluctuate')):
            key=lambda k:c.r.stable_seed('EXP112-FINAL-ACCEPTANCE-v1',seed,i,k)
            keys={k:key(k) for k in ('population','scene','decoder')};plan_seed=key('plan')
            allkeys.extend([*keys.values(),plan_seed])
            case=dict(id=f'EXP112_FINAL.{seed}.{i}',seed=seed,part='final_acceptance',index=i,slots=168,split='holdout',
                lifecycle=dict(plan_seed=plan_seed,mode=mode,offset=0),**keys)
            cases.append(case)
    assert len(set(allkeys))==len(allkeys) and not set(allkeys)&used
    deps={f:c.sha(f) for f in p['dependencies']}
    deps[__file__ if not Path(__file__).is_absolute() else 'scripts/exp112_final_review.py']=c.sha(__file__)
    q=dict(experiment='EXP112_FINAL',source_commit=BASE,source_protocol=c.r.fp(p),cases=cases,candidate=p['candidate'],
        DS_execution_identity=p['DS_execution_identity'],sampling_mode=p['sampling_mode'],dependencies=deps,
        models={str(s):a['per_seed'][str(s)]['models']['last']['sha256'] for s in SEEDS},
        planned_gs=1344,physical_limit=1680,new_gradients=0,policies=['last','2h'],
        bins=['[2500,3000)','[3000,3500)','[3500,4000)','[4000,4500]'],
        acceptance='Each seed AND each new case: both E2E<=1.01 baseline; reliability no worse; changes/switch strictly fewer; total<=baseline.',
        performance_failure='Retain finite failures; only engineering/identity/nonfinite/conservation failures stop.',
        recovery='No automatic physical retry; only complete hash-verified evaluation reused. Failed prefixes remain charged.',
        scope='Frozen last only; no training, no model selection, no original EXP112 budget changes.',registered=c.now().isoformat())
    write(ROOT/'protocol.json',q)
    # Seal actual user plans BEFORE any physical execution, using the unchanged generator.
    old=e.ROOT;e.ROOT=ROOT
    try:
        for case in cases:
            env=e.world(case,q['candidate']);assert env.w.user_plan.seed==case['lifecycle']['plan_seed']
    finally:e.ROOT=old
    write(ROOT/'plan_manifest.json',{f.as_posix():c.sha(f) for f in (ROOT/'plans/v2').glob('*.json')})
    (DOC/'PROTOCOL.md').write_text('# EXP112最终验收预登记\n\n原训练只读。零GS审计通过后，两个种子各使用grow和fluctuate新计划，按Seed13场景A/B、Seed17场景A/B顺序，每场景先last再2h，均168步+8秒tail。\n\n新增1344GS；尝试上限1680GS，新增梯度0。所有随机键、模型与源码哈希在protocol.json，生成的活动计划在plan_manifest.json封存。不得换场景或模型。\n\n逐种子逐场景按两项1%时延、逐项可靠性、实际变化/切换成本严格减少及total不增加验收。原EXP112预算不变。人口分箱左闭右开，末箱包含4500；零覆盖标为无数据。有限性能失败保留；工程错误停止。\n',encoding='utf8')
    return q

def evaluate():
    q=register();assert read(ROOT/'audit.json')['passed']
    for f,h in q['dependencies'].items():assert c.sha(f)==h,f
    for f,h in read(ROOT/'plan_manifest.json').items():assert c.sha(f)==h
    original_budget=c.sha(SRC/'physical_budget.json');p=source.register();source.verify(p);e.ROOT=ROOT
    start=time.perf_counter();startgs=e.Engine(ROOT/'accounting',q,ROOT).budget()['completed']
    with run_lock(ROOT):
        for case in q['cases']:
            seed=case['seed'];path=SRC/f'seed{seed}/models/last.pt';assert c.sha(path)==q['models'][str(seed)]
            source_eng=e.Engine(SRC/f'seed{seed}',p,SRC);L,meta=source_eng.load('last');state=c.digest(L.state())
            eng=e.Engine(ROOT/f'seed{seed}',q,ROOT)
            for label in q['policies']:
                name=f'new.{case["index"]}.{label}';f=eng.root/f'episodes/{name}.json'
                if f.exists():
                    z=read(f);assert z['complete_episode'] and z['protocol']==c.r.fp(q)
                else:
                    started=eng.root/f'{name}.started.json';assert not started.exists(),'Incomplete trajectory: no automatic retry'
                    write(started,dict(case=case,model=c.sha(path),protocol=c.r.fp(q),at=c.now().isoformat()))
                    z=eng.long_episode(L,case,name,False,None if label=='last' else '2h')
                assert c.digest(L.state())==state and z['new_T_updates']==0
                analysis=population_analysis(z);write(ROOT/f'analysis/seed{seed}.{name}.json',analysis)
                b=eng.budget();rate=(time.perf_counter()-start)/max(1,b['completed']-startgs);left=1344-b['completed']
                write(ROOT/'progress.json',dict(status='running',seed=seed,run=name,budget=b,seconds_per_gs=rate,
                    eta_low=(c.now()+timedelta(seconds=left*rate*.8)).isoformat(),eta_high=(c.now()+timedelta(seconds=left*rate*1.5+120)).isoformat(),at=c.now().isoformat()))
                print(seed,name,'E2E',z['metrics']['task_e2e'],'completed',b['completed'],'ETA',left*rate,'seconds',flush=True)
            aa=read(ROOT/f'analysis/seed{seed}.new.{case["index"]}.last.json');bb=read(ROOT/f'analysis/seed{seed}.new.{case["index"]}.2h.json')
            assert aa['flow']==bb['flow'] and aa['case']==bb['case']
            assert c.sha(path)==q['models'][str(seed)]
        assert c.sha(SRC/'physical_budget.json')==original_budget
        b=e.Engine(ROOT/'accounting',q,ROOT).budget();assert b['completed']==1344 and all(b[k]==0 for k in ('D','baseline','S','T'))
        write(ROOT/'completion.json',dict(complete=True,budget=b,seconds=time.perf_counter()-start,original_budget_unchanged=True,at=c.now().isoformat()))
    print('Frozen evaluation complete.',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['audit','register','evaluate','report','all'],default='all');args=ap.parse_args()
    if args.phase in ('audit','all'):audit()
    if args.phase in ('register','all'):register()
    if args.phase in ('evaluate','all'):evaluate()
    if args.phase in ('report','all'):
        from scripts.exp112_final_report import report
        report()
