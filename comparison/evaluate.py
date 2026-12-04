"""Read-only comparison CLI. No training flag and no optimizer path."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / 'runs/results/comparison_evaluation'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def implementation():
    paths = list((REPO/'comparison/deterministic_scheduling').glob('*.py'))
    paths += [REPO/'comparison/evaluate.py', REPO/'comparison/readonly_evaluation.py']
    paths += [p for d in ('edge_d','edge_joint','edge_s') for p in (REPO/d).rglob('*.py')]
    paths += list((REPO/'configs/frozen').glob('*.json'))
    paths += [REPO/'configs/world.json',REPO/'configs/experiment.json',
              REPO/'comparison/monolithic_service/environment.py']
    return {p.relative_to(REPO).as_posix():sha(p) for p in sorted(paths)}


def prepare(root, periods, seeds, methods, limit):
    from datetime import datetime, timezone, timedelta
    assert root.is_relative_to(DEFAULT), 'All new results must stay in comparison_evaluation'
    assert periods in (8, 168)
    planned = periods*len(seeds)*len(methods)
    assert planned <= limit
    if root == DEFAULT:
        assert periods == 8 and limit == 64 and planned == 32
        assert (root/'protected_before.json').exists(), 'Seal protected files first'
    else:
        assert periods == 168, 'Separate future full-evaluation protocol required'
    if (root/'protocol.json').exists():
        p = read(root/'protocol.json')
        assert (p['periods'],p['seeds'],p['methods'],p['hard_limit']) == (periods,seeds,methods,limit)
        return p
    original = read(REPO/'runs/results/EXP115/protocol.json')
    models = {str(seed): {'path':f'runs/results/EXP115/multi/seed{seed}/models/last.pt'} for seed in seeds}
    baselines = {}
    for seed in seeds:
        models[str(seed)]['sha256'] = sha(REPO/models[str(seed)]['path'])
        path = REPO/f'runs/results/ENGINEERING_CLEANUP/pair/after/multi/seed{seed}/episodes/pair.after.multi.{seed}.json'
        baselines[str(seed)] = dict(path=path.relative_to(REPO).as_posix(), sha256=sha(path))
    p = dict(name='read-only deterministic scheduling implementation validation',
        registered=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        base_commit='93ce8d11e7a907ab031db7dd63fc8dfaf8fe7742',
        candidate=original['candidate'], seeds=seeds, methods=methods,
        periods=periods, planned_gs=planned, hard_limit=limit, models=models,
        cases={str(seed):next(c for c in original['cases'] if c['seed']==seed and c['part']=='test' and c['index']==0) for seed in seeds},
        source_protocol_sha256=sha(REPO/'runs/results/EXP115/protocol.json'),
        baseline_evidence=baselines, implementation=implementation(),
        training=False, gradients=0, sampling='frozen last; greedy T and learned S; no model selection',
        method=dict(paper='https://www.mdpi.com/2504-446X/8/11/696', section='4.4 equations 32-33',
                    transfer='sum_on_fixed_route((present_link_work + input_mbit)/link_capacity)',
                    availability='(present_CPU_work + already_assigned_inflight_CPU_work)/CPU_capacity',
                    compute='stage_work/CPU_capacity', result_return=0,
                    score='max(transfer, virtual_availability)+compute', ties='ascending node ID',
                    limitation='work-clearance surrogate under shared CPU, not exclusive-container EAT or exact KKT prediction'),
        prefix='8 ordinary windows, first 7 cohorts scored; final cohort retained unscored, no extra tail',
        tolerance=dict(atol=1e-10, rtol=0), order='both proposed baselines verified before deterministic jobs',
        failure='nonfinite/identity/physical errors stop; finite poor performance recorded; no automatic retries')
    write(root/'protocol.json',p)
    return p


def verify_code(p):
    changed = [f for f,h in p['implementation'].items() if not (REPO/f).is_file() or sha(REPO/f)!=h]
    assert not changed, f'Execution source changed after registration: {changed}'


def preflight(root):
    import unittest
    import cloudpickle
    import numpy as np
    import torch
    from copy import deepcopy
    from edge_joint import physical_checkpoint as physical, runtime as core
    from edge_d._engine.edge_rl.physics import Request
    from edge_d._engine.edge_rl.model import Arrival
    from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
    from .readonly_evaluation import load_frozen, SchedulingAudit, ReadOnlyLearners, module_flags
    from .deterministic_scheduling.test_method import MethodTests
    from .deterministic_scheduling.method import CurrentWork, choose_node
    torch.set_num_threads(1)
    p=read(root/'protocol.json');verify_code(p)
    tests=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(MethodTests))
    assert tests.wasSuccessful()
    evidence=[]
    for seed in p['seeds']:
        L,source=load_frozen(p,seed,root/'preflight'/str(seed))
        before=core.digest_state(L.state()); flags=module_flags(L)
        audit=SchedulingAudit('proposed'); proxy=ReadOnlyLearners(L,audit)
        state=physical.initial(p,proxy,p['cases'][str(seed)]);env=state['e'];matrix=state['prepared']['candidate']
        assert matrix.shape==(28,32) and matrix.any(1).all() and np.all(matrix.T@env.spec<=env.capacity+1e-8)
        assert len(env.w.directed)==104 and len(env.w.nodes)==32 and len(env.w.c.services)==10
        from edge_joint.timing_physics import ForkableMeasuredSimulator
        sim=ForkableMeasuredSimulator(env,matrix,None,0,L.s.version,False,observe_placement=True)
        selected=[]; rng=np.random.default_rng(17); shadow=deepcopy(rng)
        exact=OriginalS.scheduler(L.s,shadow,0.)
        wrapped=proxy.s.scheduler(rng,0.)
        for service,chain in enumerate(sim.c.services):
            for stage_index,stage in enumerate(chain):
                # This is only a feature/mask query, not arrival/event execution.
                request=Request(len(selected),Arrival(time=0.,user=0,access=0,service=service),index=stage_index,source=0)
                audit.next_stage[request.id]=stage_index
                obs,mask=sim.observation(request);audit.current=(sim,request)
                expected=exact(obs,mask);actual=wrapped(obs,mask)
                audit.current=None
                assert expected==actual
                w=CurrentWork(tuple(r.capacity for r in sim.cpu),(0.,)*32,(0.,)*32,
                    tuple(r.capacity for r in sim.wired),(0.,)*104,
                    tuple(tuple(int(i) for i in route) for route in sim.w.routes[0]),
                    float(env.w.stages[stage,0]),float(env.w.stages[stage,1]))
                chosen=choose_node(w,mask); assert mask[chosen]
                selected.append(dict(stage=stage,proposed=actual,deterministic=chosen))
        assert sim.now==0 and sim.events==0 and not sim.requests
        assert rng.bit_generator.state==shadow.bit_generator.state
        assert before==core.digest_state(L.state()) and flags==module_flags(L)
        restored=cloudpickle.loads(cloudpickle.dumps(proxy))
        assert before==core.digest_state(restored.state())
        # Also exercise the production complete-physical-state save/load path,
        # before any arrival/time advancement (zero GS).
        state['sim']=sim
        path=root/f'preflight/{seed}/empty_physical.pkl'
        physical.save_state(path,state,p)
        loaded=physical.load_state(path,p)
        assert physical.identity(loaded)==physical.identity(state)
        assert loaded['sim'].now==0 and loaded['sim'].events==0
        evidence.append(dict(seed=seed,stages=len(selected),choices=selected,
            source_sha256=sha(source),learning_state_before=before,learning_state_after=core.digest_state(L.state()),
            counts=L.counts(),nodes=32,directed_links=104,physical_gs=0,
            learned_inference_exact=True,legal_deployment=True,complete_checkpoint_restored=True,
            readonly_facade_roundtrip=True,empty_physical_roundtrip=True,
            resource_config_sha256=sha(core.FROZEN/'resources.json')))
    write(root/'zero_gs.json',dict(passed=True,unit_tests=tests.testsRun,physical_gs=0,seeds=evidence,
                                 implementation=p['implementation']))
    print('Zero-GS preflight passed')


def verify_baseline(root, seed):
    import numpy as np
    p=read(root/'protocol.json');info=p['baseline_evidence'][str(seed)]
    assert sha(REPO/info['path'])==info['sha256']
    old=read(REPO/info['path'])
    new=read(root/f'jobs/proposed.{seed}/summary.json')
    assert old['case']==new['case']
    # Original engineering pair ran 9 windows. Compare the identical prefix;
    # reward only for cohorts finalized by the NEW prefix, not future scores.
    for current,expected in zip(new['prefix_behavior'][:8],old['rows'][:8]):
        for key,value in current.items():
            if key=='q_centered' and value is not None:
                np.testing.assert_allclose(value,expected[key],atol=1e-10,rtol=0)
            else: assert value==expected[key],(seed,current['period'],key)
    for current,expected in zip(new['rows'][:7],old['rows'][:7]):
        for key in ('requests','reward_raw','e2e_completed','e2e_penalized','completed','censored','holding_cost','switch_cost'):
            np.testing.assert_allclose(current[key],expected[key],atol=1e-10,rtol=0)
    # Exact external request tuple, including full arrival timestamps.
    trace=read(root/f'jobs/proposed.{seed}/request_identity.json')
    previous=[(r['id'],r['arrival'],r['service'],r['access']) for r in old['ledger'] if r['arrival']<8*24]
    actual=[(r[0],r[2],r[3],r[4]) for r in trace if r[2]<8*24]
    assert actual==previous
    check=dict(seed=seed,passed=True,windows=8,scored_cohorts=7,atol=1e-10,rtol=0,
               prior_evidence=info,arrival_identity=True,actions_layouts_dispatch_equal=True,
               reward_E2E_cost_equal=True)
    write(root/f'baseline.{seed}.json',check)
    return check


def run(root):
    from datetime import timedelta
    from edge_joint import runtime as core
    p=read(root/'protocol.json');verify_code(p)
    z=read(root/'zero_gs.json');assert z['passed'] and z['implementation']==p['implementation']
    # Throughput from real prior same-engine, same-model prefixes, not a guess.
    rates=[read(REPO/x['path'])['seconds']/9 for x in p['baseline_evidence'].values()]
    lo=min(rates)*p['planned_gs'];hi=max(rates)*p['planned_gs']*2+120
    print('Beijing',core.now().isoformat(),'planned GS',p['planned_gs'],
          'physical-only estimate seconds',round(lo),round(hi),
          'estimated end', (core.now()+timedelta(seconds=lo)).isoformat(),
          (core.now()+timedelta(seconds=hi)).isoformat(),flush=True)
    for method in ('proposed','deterministic'):
        if method not in p['methods']:continue
        if method=='deterministic' and 'proposed' in p['methods']:
            for seed in p['seeds']:verify_baseline(root,seed)
        for seed in p['seeds']:
            job=root/f'jobs/{method}.{seed}'
            if (job/'receipt.json').exists():
                receipt=read(job/'receipt.json')
                assert receipt['status']=='complete' and receipt['protocol']==core.fp(p)
                assert receipt['summary_sha256']==sha(job/'summary.json')
                continue
            assert not (job/'failure.json').exists(), 'Engineering failure requires explicit audit; no retries'
            attempts=sum(sum(json.loads(line)['start'] for line in f.read_text().splitlines()) for f in (root/'jobs').glob('*/attempts.jsonl'))
            assert attempts+p['periods']<=p['hard_limit']
            job.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-B','-m','comparison.evaluate','--phase','worker','--root',str(root),'--seed',str(seed),'--method',method]
            with (job/'console.log').open('a',encoding='utf8') as log:
                subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Finished',method,seed,read(job/'summary.json')['seconds'],'seconds',flush=True)
    if 'proposed' in p['methods']:
        for seed in p['seeds']:verify_baseline(root,seed)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=['prepare','preflight','run','worker','recover-publication','report','verify-protection'],required=True)
    ap.add_argument('--root',type=Path,default=DEFAULT)
    ap.add_argument('--periods',type=int,choices=[8,168],default=8)
    ap.add_argument('--limit',type=int,default=64)
    ap.add_argument('--seeds',type=int,nargs='+',default=[20261113,20261117])
    ap.add_argument('--methods',nargs='+',choices=['proposed','deterministic'],default=['proposed','deterministic'])
    ap.add_argument('--seed',type=int);ap.add_argument('--method',choices=['proposed','deterministic'])
    args=ap.parse_args();root=args.root.resolve()
    assert root.is_relative_to(DEFAULT)
    if args.phase=='prepare':prepare(root,args.periods,args.seeds,args.methods,args.limit)
    elif args.phase=='preflight':preflight(root)
    elif args.phase=='run':run(root)
    elif args.phase in ('worker','recover-publication'):
        from .readonly_evaluation import execute_worker
        execute_worker(root,args.seed,args.method,recover_publication=args.phase=='recover-publication')
    elif args.phase=='report':
        from .evaluation_report import report
        report(root)
    else:
        protected=read(DEFAULT/'protected_before.json');changed=[]
        for f,v in protected['files'].items():
            path=REPO/f
            if not path.is_file() or path.stat().st_size!=v['bytes'] or sha(path)!=v['sha256']:changed.append(f)
        write(root/'protected_after.json',dict(checked=len(protected['files']),changed=changed,
                                              before_sha256=sha(DEFAULT/'protected_before.json')))
        assert not changed, changed
        print('Protection verified',len(protected['files']),'files unchanged')


if __name__=='__main__':main()
