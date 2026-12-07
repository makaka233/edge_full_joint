"""EXP116 engineering only. No implicit long training or performance retries."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,subprocess,time,traceback
from copy import deepcopy
from datetime import timedelta
import torch
from comparison.scenarios import environment as e
from comparison.scenarios.learning import Learners,Runner,SCHEMES,save,load,m,Paused,calibrate_timing_smoke

DOC=Path('research/EXP116')

def prepare():
    path=e.ROOT/'protocol.json'
    if path.exists():return e.read(path)
    e.ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    p115=e.read('runs/results/EXP115/protocol.json');frozen=e.read('runs/results/EXP114/protocol.json')
    for f,h in frozen['dependencies'].items():assert e.sha(f)==h,f
    assert e.sha('runs/results/EXP114/resource_tables.json')==frozen['tables_sha']
    deps={f:e.sha(f) for f in p115['dependencies']}
    for f in ('runs/results/EXP114/resource_tables.json','runs/results/EXP115/protocol.json'):
        deps[f]=e.sha(f)
    sources={f.as_posix():e.sha(f) for f in Path('comparison/scenarios').glob('*') if f.suffix in ('.py','.json')}
    sources[Path(__file__).as_posix() if not Path(__file__).is_absolute() else Path(__file__).relative_to(Path.cwd()).as_posix()]=e.sha(__file__)
    models={}
    for arm in ('multi','mono'):
        for seed in (20261113,20261117):
            f=Path(f'runs/results/EXP115/{arm}/seed{seed}/models/last.pt')
            models[f.as_posix()]=e.sha(f)
    smoke=[dict(name='periodic.train',GS=8),dict(name='periodic.eval',GS=8),
        dict(name='deterministic.train',GS=8),dict(name='deterministic.T',GS=168),dict(name='deterministic.eval',GS=8),
        dict(name='static.train',GS=168),dict(name='static.eval.S8m2',GS=168),
        dict(name='original_and_adapted_baseline_multi_mono',GS=16),
        dict(name='aggregate_S6_S7_invariance',GS=16),dict(name='eight_extreme_parameter_checks',GS=32)]
    p=dict(experiment='EXP116',registered=m.now().isoformat(),base_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        branch='exp116-eight-scenario-framework',frozen_commit='4dfa0f09ba6f3ae36051d461569cc5615d089cd6',
        remote_checked_head='a8927602861fb3f58a47387d6c1a2ff368f39bdf',candidate=p115['candidate'],
        physical_limit=640,planned_physical_GS=sum(x['GS'] for x in smoke),engineering_reserve_GS=40,
        matrix=smoke,schemes=SCHEMES,levels=e.levels(),dependencies=deps,initial_sources=sources,
        protected_models=models,execution_identity=e.fp(deps),
        cases=[e.case('smoke',i,168 if i in (1,2,3) else 8) for i in range(5)]+[e.case('verification',0,4)],
        exact_smoke='periodic8+8; deterministic8+168+8; static168+168(S8m2); baseline16; mono invariance16; extremes32=600',
        static_credit='one Gaussian initial D action; full168 discounted observed return gamma.99 at true terminal; existing baseline; S online; no T',
        finite_performance_failure='retain all; only nonfinite/conservation/identity errors stop',
        recovery='explicit resume from complete state; pending uncommitted attempts prohibit replay; no automatic retry',
        formal_long_training_authorized=False,model_smoke_states_discarded=True,
        timing='2h macro,24s physical perGS,8s true terminal tail,168GS=14macrodays',
        S3_baseline='fixed3500 is a declared population control; resources identical but not a fluctuating lifecycle plan',
        S4='same UIDs/intervals/personal groups; sigma alters access and resulting regional preference only')
    assert p['planned_physical_GS']==600
    e.write(path,p);e.write(e.ROOT/'budget.json',dict(attempted=0,completed=0))
    return p

def verify(p):
    for f,h in p['dependencies'].items():assert e.sha(f)==h,'Historical source changed: '+f
    assert p['physical_limit']==640 and not p['formal_long_training_authorized']

def seal(p):
    files=[*Path('comparison/scenarios').glob('*.py'),Path('comparison/scenarios/levels.json'),Path(__file__)]
    sources={f.resolve().relative_to(Path.cwd()).as_posix():e.sha(f) for f in files}
    f=e.ROOT/'execution_seal.json'
    if f.exists():assert e.read(f)['sources']==sources,'EXP116 source changed after sealing; explicit audited revision required'
    else:e.write(f,dict(protocol=e.sha(e.ROOT/'protocol.json'),sources=sources,at=m.now().isoformat()))

def smoke(p,resume=False):
    from comparison.scenarios.learning import sc
    from unittest.mock import patch
    assert e.read(e.ROOT/'preflight.json')['passed'];assert len(e.read(e.ROOT/'static.json'))==18
    seal(p);root=e.ROOT/'smoke';root.mkdir(exist_ok=True);done=e.read(root/'done.json') if (root/'done.json').exists() else {}
    current=root/'transaction.json'
    unfinished=e.read(current).get('job') if current.exists() and not e.read(current)['committed'] else None
    if unfinished:
        resumable={'deterministic.T':('deterministic','deterministic.T'),
                   'deterministic.eval':('deterministic','deterministic.eval'),
                   'static.train':('static','static.train'), 'static.eval':('static','static.eval.S8m2')}
        assert resume and unfinished in resumable, 'Uncommitted short job requires engineering audit; no silent replay'
        scheme,name=resumable[unfinished]
        assert (root/scheme/f'states/{name}.pkl').exists(), 'No committed physical prefix to resume'
    if resume and (e.ROOT/'PAUSE_REQUESTED').exists():
        old=e.read(e.ROOT/'PAUSE_REQUESTED');e.write(root/f'pause.{m.now().strftime("%Y%m%d%H%M%S")}.json',old);(e.ROOT/'PAUSE_REQUESTED').unlink()
    tick=time.perf_counter()
    historical=e.read('runs/results/EXP115/smoke/result.json')
    sec=max(historical['DS_seconds']/8,historical['mono_seconds']/8,historical['T_seconds']/80)
    e.write(e.ROOT/'estimate.json',dict(source='EXP115 real smoke, same physical engine; static queue behavior uncertain',seconds_per_GS=sec,
        at=m.now().isoformat(),earliest=(m.now()+timedelta(seconds=600*sec*.7)).isoformat(),latest=(m.now()+timedelta(seconds=600*sec*2)).isoformat()))
    print('Beijing estimated finish',e.read(e.ROOT/'estimate.json'),flush=True)
    def job(name,run):
        if name in done:return
        e.write(current,dict(job=name,committed=False,at=m.now().isoformat(),budget=e.read(e.ROOT/'budget.json')))
        result=run();done[name]=dict(at=m.now().isoformat(),budget=e.read(e.ROOT/'budget.json'))
        e.write(root/'done.json',done);e.write(current,dict(job=name,committed=True));return result
    def ds_train(scheme):
        R=Runner(p,root/scheme);L=Learners(scheme,20261113);initial=L.hashes();save(L,R.root/'models/initial.pt',R.identity)
        z=R.ds(L,e.case(),f'{scheme}.train');assert L.hashes()['D']!=initial['D']
        if scheme=='deterministic':assert 'S' not in z['updates']
        else:assert L.hashes()['S_online']!=initial['S_online']
        LL,zz=load(R.root/'models/last.pt',R.identity);assert m.digest(LL.state())==m.digest(L.state())
    for s in ('periodic','deterministic'):job(s+'.train',lambda s=s:ds_train(s))
    def ttrain():
        R=Runner(p,root/'deterministic');L,_=load(R.root/'models/last.pt',R.identity)
        if not (R.root/'states/deterministic.T.pkl').exists():
            calibrate_timing_smoke(L,R.root/'episodes/deterministic.train.json',R.identity)
        before=L.hashes();cs=e.case('smoke',1,168)
        if not (R.root/'states/deterministic.T.pkl').exists():
            z=R.continuous(L,cs,'deterministic.T',stop_after=72)
            if z.get('paused'):raise Paused('deterministic.T saved at safe boundary')
        # Resume from disk, preserve the exact physical snapshot and all RNG.
        z=R.continuous(L,cs,'deterministic.T',resume=True);L=R.resumed
        if z.get('paused'):raise Paused('deterministic.T saved at safe boundary')
        assert L.t.updates>0 and L.hashes()['T']!=before['T'] and L.hashes()['D']==before['D']
        z=e.read(R.root/'episodes/deterministic.T.json');assert {r['t_action'] for r in z['rows'][1:]}=={0,1}
    job('deterministic.T',ttrain)
    def static_train():
        R=Runner(p,root/'static');L=Learners('static',20261113);save(L,R.root/'models/initial.pt',R.identity)
        cs=e.case('smoke',2,168)
        if not (R.root/'states/static.train.pkl').exists():
            z=R.continuous(L,cs,'static.train',stop_after=8)
            if z.get('paused'):raise Paused('static.train saved at safe boundary')
        z=R.continuous(L,cs,'static.train',resume=True);L=R.resumed
        if z.get('paused'):raise Paused('static.train saved at safe boundary')
        assert L.d_updates==1 and L.s.updates==1344
    job('static.train',static_train)
    for s in ('periodic','deterministic','static'):
        def evaluate(s=s):
            R=Runner(p,root/s);L,_=load(R.root/'models/last.pt',R.identity);before=m.digest(L.state())
            if s=='static':
                z=R.evaluate(L,e.case('verification',3,168),'static.eval.S8m2',family='S8',level=2.,resume=(R.root/'states/static.eval.S8m2.pkl').exists())
                if z.get('paused'):raise Paused('static.eval saved at safe boundary')
            else:
                name=s+'.eval'
                z=R.evaluate(L,e.case('verification',4,8),name,resume=(R.root/f'states/{name}.pkl').exists())
                if z.get('paused'):raise Paused(f'{name} saved at safe boundary')
                if s=='deterministic':
                    assert z['timing_decisions']['calls']==7 and z['before']==z['after']
            assert m.digest(R.resumed.state())==before
        job(s+'.eval',evaluate)
    cs=e.case('verification',0,4)
    def baseline():
        for scheme,org in [('adaptive','multi'),('aggregate','mono')]:
            R=Runner(p,root/'baseline'/scheme);L=Learners(scheme,20261113)
            a=R.ds(L,cs,'adapted',False)
            original=e.world
            def oldworld(cs,candidate,organization,*args):
                oldroot,oldarm=m.ROOT,m.ARM;m.ROOT=e.ROOT/'legacy_reference';m.ARM=organization
                try:env=m._world(cs,candidate)
                finally:m.ROOT,m.ARM=oldroot,oldarm
                env.scenario_identity=dict(original_EXP115=True);return env
            with patch.object(sc,'world',oldworld):b=R.ds(L,cs,'legacy',False)
            assert a['external_step_hashes']==b['external_step_hashes'] and a['metrics']==b['metrics'] and a['physical_snapshot']==b['physical_snapshot']
            assert [r['active_matrix'] for r in a['rows']]==[r['active_matrix'] for r in b['rows']]
    job('baseline.equivalence',baseline)
    def invariance():
        R=Runner(p,root/'baseline'/'aggregate');L=Learners('aggregate',20261113);b=e.read(R.root/'episodes/adapted.json')
        for f,v in [('S6',0),('S6',2),('S7',.5),('S7',2)]:
            z=R.ds(L,cs,f'{f}.{v}',False,f,v)
            assert z['external_step_hashes']==b['external_step_hashes'] and z['metrics']==b['metrics'] and z['physical_snapshot']==b['physical_snapshot'],(f,v)
    job('aggregate.invariance',invariance)
    def extremes():
        R=Runner(p,root/'extremes');L=Learners('periodic',20261113)
        for f,v in [('S1',.25),('S2',.6),('S3',2500),('S3',4500),('S4',.8),('S5-A',.4),('S5-B',.05),('S8',2)]:
            if f.startswith('S5'):
                r=next(r for r in e.read(e.ROOT/'static.json') if r['family']==f and r['level']==v and r['organization']=='multi')
                if r['status']!='feasible':
                    e.write(R.root/f'compact/{f}.{v}.unavailable.json',dict(status=r['status'],no_invented_latency=True));continue
            R.ds(L,cs,f'{f}.{v}',False,f,v)
    job('extreme.parameters',extremes)
    e.write(root/'receipt.json',dict(complete=True,budget=e.read(e.ROOT/'budget.json'),seconds_this_invocation=time.perf_counter()-tick,
        engineering_not_learning_acceptance=True,formal_training_started=False,checkpoints_resumed=['deterministic.T@72','static.train@8']))

def main():
    a=argparse.ArgumentParser();a.add_argument('--phase',required=True,choices=['prepare','preflight','static','smoke','report','pause','resume','execute','coadapt-audit','coadapt-register','coadapt-run','coadapt-verify-register','coadapt-verify-recover','coadapt-verify-run']);a.add_argument('--manifest');a.add_argument('--job');args=a.parse_args()
    torch.set_num_threads(1)
    if args.phase.startswith('coadapt-verify-'):
        from comparison.scenarios.jobs import VERIFY_ROOT, recover_coadapt_verify, register_coadapt_verify, run_coadapt_verify
        e.ROOT=VERIFY_ROOT
        if args.phase=='coadapt-verify-register':register_coadapt_verify()
        elif args.phase=='coadapt-verify-recover':recover_coadapt_verify()
        elif args.job:run_coadapt_verify(args.job)
        else:a.error('--job is required for coadapt-verify-run')
        return
    if args.phase.startswith('coadapt-'):
        from comparison.scenarios.jobs import COADAPT_ROOT, coadapt_audit, register_coadapt, run_coadapt
        e.ROOT=COADAPT_ROOT
        {'coadapt-audit':coadapt_audit,'coadapt-register':register_coadapt,'coadapt-run':run_coadapt}[args.phase]()
        return
    if args.phase=='prepare':prepare();return
    p=e.read(e.ROOT/'protocol.json');verify(p)
    if args.phase=='preflight':
        from comparison.scenarios.checks import preflight
        preflight(p)
    elif args.phase=='static':
        from comparison.scenarios.checks import static
        static(p)
    elif args.phase=='smoke':smoke(p)
    elif args.phase=='pause':e.write(e.ROOT/'PAUSE_REQUESTED',dict(at=m.now().isoformat()))
    elif args.phase=='resume' and not args.manifest:smoke(p,resume=True)
    elif args.phase in ('execute','resume'):
        from comparison.scenarios.jobs import execute
        assert args.manifest,'Explicit registered manifest required; no default long training'
        execute(p,Path(args.manifest),resume=args.phase=='resume')
    else:
        from comparison.scenarios.report import report
        report(p)

if __name__=='__main__':
    try:main()
    except Paused as ex:
        e.write(e.ROOT/'paused.json',dict(at=m.now().isoformat(),reason=str(ex),budget=e.read(e.ROOT/'budget.json')))
        print(str(ex),flush=True)
    except Exception:
        text=traceback.format_exc();print(text,flush=True)
        e.ROOT.mkdir(parents=True,exist_ok=True)
        f=e.ROOT/f'failure.{m.now().strftime("%Y%m%d%H%M%S")}.json'
        e.write(f,dict(at=m.now().isoformat(),traceback=text,automatic_retry=False,budget=e.read(e.ROOT/'budget.json') if (e.ROOT/'budget.json').exists() else None))
        raise
