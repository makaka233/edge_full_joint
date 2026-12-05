"""Two-seed from-zero staged training. Not launched by the EXP105 bounded experiment."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from copy import deepcopy
import json
import subprocess
import time
from datetime import timedelta
import torch
from scripts import exp105_common as c
from edge_joint.continuous_timing import ContinuousTiming
from edge_joint.adaptive_storage import run_lock

ROOT=Path('runs/results/EXP105_FROM_ZERO');SEEDS=(20261113,20261117)


def key(*parts):return c.r.stable_seed('EXP105-FROM-ZERO-v1',*parts)


def make_case(seed,part,i,slots=168):
    return dict(id=f'EXP105_FROM_ZERO.{seed}.{part}.{i}',seed=seed,part=part,index=i,slots=slots,
        split='train' if part in ('DS','T','altDS','altT','smokeDS','smokeT') else 'fixed' if part=='validation' else 'holdout',
        **{k:key(seed,part,i,k) for k in ('population','scene','decoder')})


def placeholder_scales():
    return dict(C0=1.,P0=1.,A0=1.,bA=-1/167,mean_cost_C0=1/167,mean_P_P0=1/167,b0=-2/167,unsealed=True)


def random_learners(seed,scales=None):
    L=c.joint.Learners(seed,scales or placeholder_scales())
    L.t=ContinuousTiming(key(seed,'network'),key(seed,'sampling'),key(seed,'behavior'),'B',scales or placeholder_scales())
    assert (L.d_updates,L.s.updates,L.t.updates)==(0,0,0)
    assert all(not o.state for o in (L.dopt,L.gopt,L.s.optimizer,L.t.optimizer))
    assert len(L.sreplay)==len(L.t.replay)==0
    assert c.r.old.weights_digest(L.s.online.state_dict())==c.r.old.weights_digest(L.s.target.state_dict())
    return L


def smoke(plan,parent_root):
    """Discarded real 8-step D/S + 72-step nonterminal T interaction, charged to EXP105."""
    root=Path(parent_root)/'entry_smoke';engine=c.Engine(root,plan,parent_root)
    if (root/'result.json').exists():return c.read(root/'result.json')
    L=random_learners(SEEDS[0]);h=L.hashes();engine.save(L,'initial',origin='random',smoke=True)
    a=next(x for x in plan['cases'] if x['part']=='entry_smokeDS')
    z=engine.ds_episode(L,a,'DS.base.000',True)
    scales=c.scales_from_training(root);c.seal_scales(L,scales)
    engine.save(L,'after_DS',origin='random',smoke=True)
    restored,_=engine.load('after_DS');assert c.digest(restored.state())==c.digest(L.state())
    t=next(x for x in plan['cases'] if x['part']=='entry_smokeT')
    b=engine.long_episode(restored,t,'T.partial',True,stop_after=72,engineering=True)
    assert b['new_T_updates']==16 and b['terminated'] is False and b['tail_seconds']==0
    engine.save(restored,'discarded',origin='random',smoke=True,physical_resume_supported=False)
    rr,_=engine.load('discarded');assert c.digest(rr.state())==c.digest(restored.state())
    other=random_learners(SEEDS[1]);assert other.hashes()['D']!=h['D'] and other.hashes()['T']!=h['T']
    result=dict(complete=True,physical_gs=80,D_updates=1,baseline_updates=1,S_updates=64,T_updates=16,
        actual_initial_hashes=h,final_hashes=restored.hashes(),from_random=True,trained_checkpoint_loaded=False,
        full_state_roundtrip=True,second_seed_initialization_checked=True,second_seed_training_executed=False,
        discarded=True,T_physical_prefix_nonterminal=True,arbitrary_prefix_resume_supported=False,
        DS_seconds=z['seconds'],T_seconds=b['seconds'],scales_from_own_smoke_training=scales)
    c.write(root/'result.json',result);return result


def register():
    f=ROOT/'protocol.json'
    if f.exists():return c.read(f)
    base=c.read('runs/results/EXP104/protocol.json')
    cases=[]
    for seed in SEEDS:
        for part,n,slots in [('DS',630,8),('T',8,168),('altDS',42,8),('altT',2,168),('validation',1,168),('test',3,168)]:
            cases += [make_case(seed,part,i,slots) for i in range(n)]
    keys=[z[k] for z in cases for k in ('population','scene','decoder')];assert len(set(keys))==len(keys)
    prior=set()
    def visit(v):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('population','scene','decoder','decoder_key') and isinstance(x,int):prior.add(x)
                visit(x)
        elif isinstance(v,list):
            for x in v:visit(x)
    for exp in range(93,106):
        for name in ('protocol.json','learning_plan.json'):
            path=Path(f'runs/results/EXP{exp}')/name
            if path.exists():visit(c.read(path))
    assert not set(keys)&prior
    deps=c.r.dependencies()
    for path in ['scripts/exp105_staged.py','scripts/exp105_common.py','scripts/exp104_run.py','scripts/exp100_run.py','scripts/exp093_learning.py']:
        deps[path]=c.sha(path)
    plan=dict(experiment='EXP105_FROM_ZERO',seeds=list(SEEDS),candidate=base['candidate'],cases=cases,
        phases=dict(DS_8step_episodes=630,T_168step_episodes=8,alternation_cycles=2,DS_episodes_per_cycle=21,T_episodes_per_cycle=1),
        DS_validation=[0,210,420,630],T_validation=[0,4,8],
        physical_limit=23520,planned_main_gs=22848,retry_allowance=672,
        planned_training_per_seed=7056,planned_evaluation_per_seed=4368,
        expected_updates_per_seed=dict(D=672,baseline=672,S=43008,T=3214),
        validation='one fixed168 per seed; DS0/210/420/630 fixed2h, T0/4/8 autonomous, each alternate DS-end fixed2h and T-end autonomous',
        final_tests='3 fresh cases per seed x random initial / last / lastDS2h / lastDS24h / lastDSKEEP; last only',
        selection='best autonomous validation raw Reward; tie later; main test always last; separate DS.best',
        DS_admission='DS630 validation Reward improves over DS0 and both task means improve, reliability no worse; otherwise report stopped seed, no best substitution',
        scales='seal C0/P0 from each seed own630 DS training episodes using original EXP100 rule; never validation/test; keep fixed thereafter',
        safety='after mature DS phase: severe>0 or >=10 and >=1% censor/drop/terminal, nonfinite, or fixed evaluation >1.10 same seed DS630 reference; final test reports all, no retuning',
        protocol='stagewise alternating; NOT synchronous three-agent updating within168',
        dependencies=deps,started=c.now().isoformat())
    c.write(f,plan);return plan


def case(p,seed,part,i=0):return next(x for x in p['cases'] if x['seed']==seed and x['part']==part and x['index']==i)


def train_seed(p,seed):
    root=ROOT/f'seed{seed}';engine=c.Engine(root,p,ROOT)
    session_tick=time.perf_counter();session_steps=engine.budget()['completed']
    if (root/'models/last.pt').exists():L,meta=engine.load('last')
    else:
        L=random_learners(seed);meta=dict(done=[],origin='random')
        engine.save(L,'initial',**meta);engine.save(L,'last',**meta)
        c.write(root/'initialization.json',dict(hashes=L.hashes(),counts=L.counts(),optimizer_states=0,trained_checkpoint_loaded=False))
    done=set(meta['done']);best=meta.get('best');dsbest=meta.get('DS_best')
    def commit(name):
        done.add(name);engine.save(L,'last',done=sorted(done),origin='random',best=best,DS_best=dsbest)
        budget=engine.budget();advanced=budget['completed']-session_steps;eta={}
        if advanced:
            rate=(time.perf_counter()-session_tick)/advanced;left=max(0,p['planned_main_gs']-budget['completed'])
            eta=dict(seconds_per_gs=rate,remaining_planned_gs=left,
                Beijing_finish_low=(c.now()+timedelta(seconds=left*rate*.85+60)).isoformat(),
                Beijing_finish_high=(c.now()+timedelta(seconds=left*rate*1.8+600)).isoformat())
        c.write(ROOT/'progress.json',dict(seed=seed,last_committed=name,counts=L.counts(),budget=budget,eta=eta,at=c.now().isoformat()))
        if name.startswith(('val.','T.')):print('Saved',name,'Beijing ETA',eta,flush=True)
    def validate(name,policy='2h',safe_ref=None):
        nonlocal best,dsbest
        z=engine.long_episode(L,case(p,seed,'validation'),name,False,policy)
        score=z['metrics']['reward_sum']
        if policy is None:
            if best is None or score>=best['reward']:
                best=dict(run=name,reward=score);engine.save(L,'best',done=sorted(done),origin='random',validation=best)
        elif dsbest is None or score>=dsbest['reward']:
            dsbest=dict(run=name,reward=score);engine.save(L,'DS.best',done=sorted(done),origin='random',validation=dsbest)
        if safe_ref:
            check=c.safety_metrics(z['metrics'],safe_ref)
            c.write(root/f'safety.{name}.json',check)
            if check['stop']:raise c.SafetyStop('Fixed validation safety stop '+name)
        return z
    if 'val.DS.0' not in done:validate('val.DS.0');commit('val.DS.0')
    for i in range(630):
        name=f'DS.base.{i:03d}'
        if name not in done:
            if engine.cached(name):raise RuntimeError('Uncommitted DS result; preserve attempt, manual recovery required')
            engine.ds_episode(L,case(p,seed,'DS',i),name);commit(name)
        if i+1 in p['DS_validation']:
            name=f'val.DS.{i+1}'
            if name not in done:validate(name);commit(name)
    initial=c.read(root/'episodes/val.DS.0.json')['metrics'];m=c.read(root/'episodes/val.DS.630.json')['metrics']
    admission=m['reward_sum']>initial['reward_sum'] and all(m[k]<initial[k] for k in ('task_e2e','task_penalized')) and all(m[k]<=initial[k] for k in ('censored','dropped','terminal','severe'))
    c.write(root/'DS_admission.json',dict(passed=admission,initial=initial,final=m))
    if not admission:raise c.SafetyStop('DS base learning quality not established; no selection of best instead of last')
    if 'scales' not in done:
        scales=c.scales_from_training(root);assert scales['source_steps']==5040
        c.seal_scales(L,scales);c.write(root/'sealed_scales.json',scales);commit('scales')
    if 'val.T.0' not in done:validate('val.T.0',None);commit('val.T.0')
    for i in range(8):
        name=f'T.base.{i}'
        if name not in done:
            if engine.cached(name):raise RuntimeError('Uncommitted T result; cannot repeat or skip gradients')
            z=engine.long_episode(L,case(p,seed,'T',i),name,True);commit(name)
            if c.safety_metrics(z['metrics'])['stop']:raise c.SafetyStop('Training safety stop '+name)
        if i+1 in (4,8):
            name=f'val.T.{i+1}'
            if name not in done:validate(name,None,m);commit(name)
    for cycle in range(2):
        for i in range(21):
            name=f'DS.alt.{cycle}.{i:02d}'
            if name not in done:
                if engine.cached(name):raise RuntimeError('Uncommitted alternating DS result')
                z=engine.ds_episode(L,case(p,seed,'altDS',cycle*21+i),name);commit(name)
                if c.safety_metrics(z['metrics'])['stop']:raise c.SafetyStop('Alternating DS safety stop')
        name=f'val.altDS.{cycle}'
        if name not in done:validate(name,'2h',m);commit(name)
        name=f'T.alt.{cycle}'
        if name not in done:
            if engine.cached(name):raise RuntimeError('Uncommitted alternating T result')
            z=engine.long_episode(L,case(p,seed,'altT',cycle),name,True);commit(name)
            if c.safety_metrics(z['metrics'])['stop']:raise c.SafetyStop('Alternating T safety stop')
        name=f'val.altT.{cycle}'
        if name not in done:validate(name,None,m);commit(name)
    for i in range(3):
        for label,policy in [('initial',None),('last',None),('2h','2h'),('24h','24h'),('keep','keep')]:
            name=f'test.{i}.{label}'
            if name in done:continue
            evaluated=L
            training_rng=c.random_state()
            if label=='initial':
                evaluated,_=engine.load('initial');c.seal_scales(evaluated,L.t.scales)
            try:engine.long_episode(evaluated,case(p,seed,'test',i),name,False,policy)
            finally:c.restore_random(training_rng)
            commit(name)
    c.write(root/'completion.json',dict(complete=True,counts=L.counts(),best=best,DS_best=dsbest,protocol=c.r.fp(p)))


def report(p):
    # Reuse the same request-level numerator summaries and plot all true observations.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    lines=['# 两种子从零分阶段与交替训练','', '这是分阶段冻结与交替更新，不是在同一168步回合内同步更新D/S/T。主测试使用last，best仅按固定验证原Reward选择。','']
    for seed in SEEDS:
        root=ROOT/f'seed{seed}';files=sorted((root/'compact').glob('*.json'))
        def step(name):
            a=name.split('.')
            if name.startswith('DS.base.'):return int(a[2])*8
            if name.startswith('T.base.'):return 5040+int(a[2])*168
            if name.startswith('DS.alt.'):return 6384+int(a[2])*336+int(a[3])*8
            if name.startswith('T.alt.'):return 6384+int(a[2])*336+168
            if name.startswith('val.DS.'):return int(a[2])*8
            if name.startswith('val.T.'):return 5040+int(a[2])*168
            if name.startswith('val.altDS.'):return 6384+int(a[2])*336+168
            if name.startswith('val.altT.'):return 6384+int(a[2])*336+336
            return 0
        train=[c.read(f) for f in sorted(files,key=lambda f:step(f.stem)) if f.stem.startswith(('DS.','T.'))]
        vals=[c.read(f) for f in sorted(files,key=lambda f:step(f.stem)) if f.stem.startswith('val.')]
        if train:
            rows=[r for z in train for r in z['rows']]
            fig,ax=plt.subplots(2,1,figsize=(12,7),sharex=True)
            ax[0].plot([r['reward_raw'] for r in rows],lw=.6);ax[0].set_ylabel('原始Reward')
            ax[1].plot([r['e2e_penalized']*1000 for r in rows],lw=.6);ax[1].set_ylabel('到达批次惩罚E2E / ms');ax[1].set_xlabel('训练环境步（每步24秒代表窗口）')
            fig.tight_layout();fig.savefig(root/'training_raw.png');plt.close(fig)
        if vals:
            fig,axes=plt.subplots(2,1,figsize=(12,7))
            for label,selector in [('固定2h',lambda x:x['policy']=='2h'),('自主T',lambda x:x['policy'] is None)]:
                group=[z for z in vals if selector(z)]
                for ax,k,mul in zip(axes,['reward_sum','task_e2e'],[1,1000]):
                    ax.plot([step(z['run']) for z in group],[z['metrics'][k]*mul for z in group],marker='o',label=label)
                    ax.legend();ax.grid(alpha=.2);ax.set_xlabel('累计训练环境步')
            axes[0].set_ylabel('固定评价Reward');axes[1].set_ylabel('请求加权完成E2E / ms')
            fig.tight_layout();fig.savefig(root/'fixed_evaluation.png');plt.close(fig)
        lines+= [f'## Seed {seed}', '',f'已保存训练回合{len(train)}，固定评价{len(vals)}。完整状态见models/last.pt；缺失阶段不能视为完成。','']
        lines+=['|固定评价|Reward总和|完成E2E ms|惩罚E2E ms|P99 ms|总费|','|---|---:|---:|---:|---:|---:|']
        for z in vals:
            m=z['metrics'];lines.append(f"|{z.get('run')}|{m['reward_sum']:.6f}|{m['task_e2e']*1000:.4f}|{m['task_penalized']*1000:.4f}|{m['p99']*1000:.4f}|{m['total']:.6f}|")
        tests={label:[c.read(root/f'episodes/test.{i}.{label}.json') for i in range(3) if (root/f'episodes/test.{i}.{label}.json').exists()] for label in ('initial','last','2h','24h','keep')}
        if all(len(v)==3 for v in tests.values()):
            totals={k:c.summarize_evaluation(v) for k,v in tests.items()};verdict=c.acceptance(totals['last'],totals['2h'])
            verdict['checks']['reliability']=all(c.acceptance(tests['last'][i]['metrics'],tests['2h'][i]['metrics'])['checks']['reliability'] for i in range(3))
            verdict['passed']=all(verdict['checks'].values());c.write(root/'test_outcome.json',dict(totals=totals,verdict=verdict,per_case={k:[z['metrics'] for z in v] for k,v in tests.items()}))
            lines+=['',f"last相对同模型2h验收：{verdict['passed']}；合并完成均值变化{verdict['delay_pct']:+.4f}%，总费变化{verdict['total_pct']:+.4f}%。各场景失败及尾部指标保留在test_outcome.json。"]
    out=Path('research/EXP105_FROM_ZERO');out.mkdir(parents=True,exist_ok=True);(out/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',default='plan',choices=['plan','all','report']);a=ap.parse_args()
    p=register()
    for path,h in p['dependencies'].items():assert c.sha(path)==h,path
    if a.phase=='plan':print(json.dumps({k:p[k] for k in ('seeds','phases','planned_main_gs','physical_limit','expected_updates_per_seed')},ensure_ascii=False));return
    if a.phase=='report':report(p);return
    print('Two-seed planned physical steps',p['planned_main_gs'],'hard limit',p['physical_limit'],'No mature model is imported.',flush=True)
    with run_lock(ROOT):
        for seed in SEEDS:
            try:train_seed(p,seed)
            except Exception as e:
                c.write(ROOT/f'stopped.{seed}.json',dict(error=str(e),at=c.now().isoformat()));report(p);raise
            report(p)


if __name__=='__main__':main()
