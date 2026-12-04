"""Prepare, audit, optimize once, and run at most 336 static evaluation GS."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from datetime import timedelta
import numpy as np
from edge_joint import runtime as core
from edge_joint.runtime_io import file_lock
from comparison.evaluate import REPO,implementation
from comparison.scenarios.environment import DEFAULTS,WorldFactory,register_points,feasibility,runtime_identity
from .fitness import Inputs
from .constraints import Constraints
from .sampling import training_cases,distribution

ROOT=REPO/'runs/results/comparison_evaluation/static_placement'
REPORT=REPO/'research/STATIC_PLACEMENT'


def sources():
    result=implementation()
    for directory in ('comparison/scenarios','comparison/static_placement'):
        for f in (REPO/directory).rglob('*'):
            if f.is_file() and f.suffix in ('.py','.json'):result[f.relative_to(REPO).as_posix()]=core.sha(f)
    return result


def prepare():
    assert (ROOT/'protected_before.json').exists()
    target=ROOT/'protocol.json'
    if target.exists():return core.read(target)
    base=core.read(REPO/'runs/results/comparison_evaluation/eight_scenarios/protocol.json')
    budget=core.read(Path(__file__).with_name('budget.json'))
    p=dict(name='SAA-RP/GASS static deployment: heterogeneous RAM/SSD adaptation',
        registered=core.now().isoformat(),base_commit='a2d5dbcc8535e2278bf8403bc6596b72dfe5a43d',
        paper='https://doi.org/10.1109/TSC.2020.3013600',budget=budget,
        candidate=base['candidate'],models=base['models'],cases=base['cases'],seeds=budget['physical_seeds'],
        factors=DEFAULTS,physical_hard_limit=336,gradients=0,
        offline_cases={str(seed):training_cases(seed,budget) for seed in budget['physical_seeds']},
        optimization_seeds={str(seed):core.stable_seed('static-GASS-v1',seed) for seed in budget['physical_seeds']},
        baseline_results={str(seed):f'runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.proposed.{seed}' for seed in budget['physical_seeds']},
        source_models_readonly=True,no_D_T_inference=True,full_periods=168,tail_seconds=8)
    for seed in p['seeds']:
        assert core.sha(REPO/p['models'][str(seed)]['path'])==p['models'][str(seed)]['sha256']
        for case in p['offline_cases'][str(seed)]:
            assert case['split']=='train'
            assert all(case[k]!=test[k] for test in p['cases'].values() for k in ('population','scene','traffic'))
            assert all(case['lifecycle']['plan_seed']!=test['lifecycle']['plan_seed'] for test in p['cases'].values())
    core.write(target,p);return p


def preflight():
    from .test_method import run as exact
    from .control import initial,guards
    from comparison.readonly_evaluation import load_frozen
    from comparison.scenarios import state_io
    from edge_joint import physical_checkpoint as physical,timing_physics as tp
    from edge_d._engine.edge_rl.model import Arrival
    from edge_d._engine.edge_rl.physics import Request
    import torch
    p=prepare();torch.set_num_threads(1);out=dict(tiny=exact(p['budget']),interfaces=[],models=[],physical_gs=0)
    # One distinct nonbaseline representative per axis plus baseline. All levels
    # already have protected 70-case configuration/feasibility evidence.
    environments=register_points()[2];selected=['baseline','S1.0p25','S2.0p6','S3.4500','S4.0p8','S5_RAM.0p4','S5_SSD.0p05','S6.2p0','S7.2p0','S8.2p0']
    for key in selected:
        envpoint=next(x for x in environments if x['key']==key)
        env=WorldFactory(ROOT/f'zero/interfaces/{key}',envpoint['factors'])(p['offline_cases']['20261113'][0],p['candidate'])
        feasible=feasibility(env);data=Inputs.from_environment(env);c=Constraints(data.spec,data.capacity)
        from .fitness import response_table
        if feasible['feasible']:
            witness=np.asarray(feasible['witness'],bool);assert c.legal(witness)
            values=response_table(data,witness);assert values.shape==(32,10)
        out['interfaces'].append(dict(key=key,feasible=feasible['feasible'],runtime_sha256=core.fp(runtime_identity(env)),
                                     inputs_sha256=core.fp(data.serializable()),physical_gs=0))
    for seed in p['seeds']:
        folder=ROOT/f'zero/seed{seed}';folder.mkdir(parents=True,exist_ok=True)
        L,source=load_frozen(p,seed,folder);before=core.digest_state(L.state())
        e=WorldFactory(folder,DEFAULTS)(p['cases'][str(seed)],p['candidate']);f=feasibility(e)
        s=initial(e,L,p['cases'][str(seed)],f['witness']);audit=s['L'].s.audit
        sim=tp.ForkableMeasuredSimulator(e,s['matrix'],None,1,L.s.version,False,observe_placement=True)
        s['sim']=sim;rng=np.random.default_rng(73)
        with guards(L,audit):
            chooser=s['L'].s.scheduler(rng,0.)
            for service,chain in enumerate(e.c.services):
                for stage_index,stage in enumerate(chain):
                    request=Request(len(audit.records),Arrival(0.,0,0,service),index=stage_index,source=0)
                    obs,mask=sim.observation(request);audit.current=(sim,request);audit.next_stage[request.id]=stage_index
                    assert mask[chooser(obs,mask)];audit.current=None
        assert len(audit.records)==audit.network_calls==28 and sim.events==0 and sim.now==0
        state_io.save(folder/'zero.pkl',s,p,L);restored=state_io.load(folder/'zero.pkl',p,L)
        assert physical.identity(restored)==physical.identity(s) and core.digest_state(L.state())==before
        out['models'].append(dict(seed=seed,passed=True,model_sha256=core.sha(source),learning_sha256=before,
                                 physical_gs=0,S_choices=28,D_calls=0,T_calls=0,full_restore=True))
    out['passed']=True;out['sources']=sources();core.write(ROOT/'preflight.json',out)
    print('Zero-GS checks passed',flush=True)


def solve(seed,environment):
    from .method import saa
    p=prepare();point=next(v for v in register_points()[2] if v['key']==environment)
    folder=ROOT/f'solutions/{environment}/seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    with file_lock(folder/'solve.lock'):
        if (folder/'solution.json').exists():
            z=core.read(folder/'solution.json');assert z['solver_sources']==sources();print('Verified cached solution',seed);return
        cases=p['offline_cases'][str(seed)]
        # Only independent training cases enter this offline optimizer.
        e=WorldFactory(folder/'geometry',point['factors'])(cases[0],p['candidate'])
        data=Inputs.from_environment(e);feasible=feasibility(e);core.write(folder/'feasibility.json',feasible)
        if not feasible['feasible']:
            core.write(folder/'infeasible.json',dict(status='no legal edge coverage',physical_gs=0));return
        core.write(folder/'inputs.json',data.serializable())
        weights,records=distribution(folder/'sampling',cases,p['candidate'],point['factors'])
        core.write(folder/'samples.json',dict(distribution=weights.tolist(),cases=records,physical_gs=0,
                                            no_test_world_or_requests_used=True))
        result=saa(data,Constraints(data.spec,data.capacity),weights,np.asarray(feasible['witness'],bool),p['budget'],p['optimization_seeds'][str(seed)])
        result.update(environment=environment,model_seed=seed,solver_sources=sources(),budget=p['budget'],
                      input_sha256=core.sha(folder/'inputs.json'),sample_sha256=core.sha(folder/'samples.json'),
                      model_parameters_used=False,physical_gs=0)
        core.write(folder/'solution.json',result)
        print('Offline solve finished',seed,'seconds',result['seconds'],'replicas',result['final_audit']['replicas'],flush=True)


def sealed():
    p=prepare();target=ROOT/'execution.json'
    assert core.read(ROOT/'preflight.json')['passed']
    assert core.read(ROOT/'preflight.json')['sources']==sources(),'Run zero-GS checks on current source before physical execution'
    p['solutions']={str(seed):core.sha(ROOT/f'solutions/baseline/seed{seed}/solution.json') for seed in p['seeds']}
    p['sources']=sources()
    for seed in p['seeds']:assert core.read(ROOT/f'solutions/baseline/seed{seed}/solution.json')['solver_sources']==p['sources']
    if target.exists():assert core.read(target)==p,'No silent protocol/source changes after execution registration'
    else:core.write(target,p)
    return p


def batch(phase,end=None,environment='baseline'):
    p=prepare();processes=[]
    for seed in p['seeds']:
        log=ROOT/f'{phase}.{seed}.{end or environment}.log';f=log.open('a',encoding='utf8')
        cmd=[sys.executable,'-B','-m','comparison.static_placement.evaluate','--phase',phase,'--seed',str(seed),'--environment',environment]
        if end:cmd+=['--end',str(end)]
        processes.append((seed,subprocess.Popen(cmd,cwd=REPO,stdout=f,stderr=subprocess.STDOUT),f))
    codes=[]
    for seed,proc,f in processes:codes.append((seed,proc.wait()));f.close()
    if any(code for _,code in codes):raise RuntimeError(f'Independent worker failed; no retry: {codes}')


def protection():
    before=core.read(ROOT/'protected_before.json');changed=[]
    for name,r in before['files'].items():
        f=REPO/name
        if not f.is_file() or f.stat().st_size!=r['bytes'] or core.sha(f)!=r['sha256']:changed.append(name)
    out=dict(files_checked=len(before['files']),changed=changed)
    core.write(ROOT/'protection_after.json',out);assert not changed,changed
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','preflight','solve','run','resume','pause','report','worker','protect'],required=True)
    parser.add_argument('--seed',type=int);parser.add_argument('--end',type=int,default=168)
    parser.add_argument('--environment',default='baseline');args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=='prepare':prepare()
    elif args.phase=='preflight':preflight()
    elif args.phase=='solve':
        if args.seed:solve(args.seed,args.environment)
        else:batch('solve',environment=args.environment)
    elif args.phase=='pause':(ROOT/'PAUSE_REQUESTED').write_text('User requested safe pause',encoding='utf8')
    elif args.phase=='worker':
        from .control import run
        p=sealed();assert args.seed in p['seeds'] and args.end in (8,168)
        run(ROOT,p,args.seed,args.end)
    elif args.phase in ('run','resume'):
        with file_lock(ROOT/'suite.lock'):
            assert not list((ROOT/'jobs').glob('*/failure.json')),'Audit failure before resume; never auto-retry'
            if args.phase=='resume':(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
            if (ROOT/'PAUSE_REQUESTED').exists():return
            p=sealed();start=core.now();core.write(ROOT/'launch.json',dict(started=start.isoformat(),physical_limit=336,workers=2,gradients=0))
            print('Registered 336 GS; independent workers=2; Beijing start',start.isoformat(),flush=True)
            # An explicit separate-process restore follows the eight-GS safety checkpoint.
            batch('worker',end=8)
            if (ROOT/'PAUSE_REQUESTED').exists():return
            for seed in p['seeds']:assert core.read(ROOT/f'jobs/seed{seed}/first8_passed.json')['passed']
            elapsed=(core.now()-start).total_seconds();estimate=[(core.now()+timedelta(seconds=elapsed/16*320*f)).isoformat() for f in (1.,1.8)]
            core.write(ROOT/'forecast.json',dict(measured_16GS_wall_seconds=elapsed,remaining_gs=320,estimated_finish_beijing=estimate,
                                               basis='Two actual first8 jobs including load/checkpoint; may increase under accumulating backlog'))
            print('First16 GS verified. Estimated finish Beijing',estimate,flush=True)
            batch('worker',end=168)
            from .report import generate
            if not (ROOT/'PAUSE_REQUESTED').exists():protection()
            generate(ROOT,REPORT)
    elif args.phase=='protect':protection()
    elif args.phase=='report':
        from .report import generate
        generate(ROOT,REPORT)


if __name__=='__main__':main()
