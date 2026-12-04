"""Bounded engineering acceptance; never launches formal training."""
from pathlib import Path
import argparse
import copy
import dataclasses
import hashlib
import importlib.abc
import importlib.util
import json
import sys
import time
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'runs/results/ENGINEERING_CLEANUP'


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def register():
    path=OUT/'protocol.json'
    p=dict(purpose='engineering equivalence, not a learning experiment',base='8a00af7285533d33826b3cba3da1b70122990601',
           physical_cap=240,planned_GS=180,smoke_GS=112,
           paired_GS=68,paired=dict(seeds=[20261113,20261117],multi=9,mono=8,variants=['before','after']),
           comparison=dict(model='EXP115 final last; parameters frozen',case='EXP115 test scenario 0 fixed exogenous keys',
                           multi='9 ordinary windows, first8 cohorts settled; no artificial tail or terminal',mono='8 true terminal windows and original8s tail'),
           tolerance=dict(discrete_and_trace_hashes='exact',numeric_atol=1e-10,numeric_rtol=1e-10),
           stops='Nonfinite, conservation, identity and engineering errors stop. Finite performance failure retained.',
           failures_charged=True,formal_training=False)
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==p
    else:dump(path,p)
    return p


class BaselineFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        mapping={'edge_joint.matched_service':'edge_joint/matched_service.py','edge_d.resource_catalog':'edge_d/resource_catalog.py'}
        if fullname in mapping:
            return importlib.util.spec_from_file_location(fullname,OUT/'before'/mapping[fullname])
        archived={r['path'] for r in json.loads((OUT/'archive_manifest.json').read_text())} if (OUT/'archive_manifest.json').exists() else set()
        if fullname.startswith('scripts.exp') or fullname.replace('.','/')+'.py' in archived:
            path=fullname.replace('.','/')+'.py'
            class ArchivedLoader(importlib.abc.Loader):
                def create_module(self,spec):return None
                def exec_module(self,module):
                    source=subprocess.check_output(['git','show','8a00af7285533d33826b3cba3da1b70122990601:'+path],cwd=ROOT)
                    module.__file__=str(ROOT/path)
                    exec(compile(source,module.__file__,'exec'),module.__dict__)
            return importlib.util.spec_from_loader(fullname,ArchivedLoader())


def charge(job,period,start,**meta):
    if not start:return
    path=OUT/'physical_attempts.jsonl'
    count=sum(1 for _ in path.open(encoding='utf-8')) if path.exists() else 0
    assert count<240,'Engineering physical hard cap reached'
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(attempt=count+1,job=job,period=period,**meta))+'\n')


def install(variant):
    if variant=='before':sys.meta_path.insert(0,BaselineFinder())
    import torch
    torch.set_num_threads(1)
    from edge_joint import matched_service as e
    if variant=='before':
        from scripts import exp115_parallel as parallel
        parallel.ROOT=OUT/'pair'/variant
    e.ROOT=OUT/'pair'/variant
    return e


def zero(variant):
    e=install(variant)
    p=e.read(ROOT/'runs/results/EXP115/protocol.json');results=[]
    for arm in ('multi','mono'):
        e.install(arm)
        for seed in (20261113,20261117):
            L=e.Learners(seed)
            initial=L.hashes()
            import torch
            cp=ROOT/f'runs/results/EXP115/{arm}/seed{seed}/models/last.pt'
            state=torch.load(cp,map_location='cpu',weights_only=False)
            L.restore(state['state']);assert e.digest(L.state())==e.digest(state['state'])
            case=next(c for c in p['cases'] if c['seed']==seed and c['part']=='test' and c['index']==0)
            env=e.world(case,p['candidate'])
            with torch.no_grad():latent=L.d(env).numpy()
            from edge_joint.adaptive_training import decode_placement
            matrix=decode_placement(L.cfg,env,latent,case['decoder']).matrix
            assert matrix.any(1).all() and (matrix.T@env.spec<=env.capacity+1e-8).all()
            from dataclasses import asdict
            results.append(dict(arm=arm,seed=seed,config=asdict(L.cfg),initial=initial,final=L.hashes(),counts=L.counts(),
                matrix=matrix.astype(int).tolist(),nodes=env.w.nodes.tolist(),stages=env.w.stages.tolist(),
                links=env.c.links,paths=env.w.path_seconds_per_mbit.tolist(),
                requests=[[a.time,a.user,a.service,a.access] for a in env.w.arrivals(0,24,None)],
                plan=env.w.user_plan.identity,physics=dict(cost=env.cost,tail=env.tail,penalty=env.failure_penalty)))
    dump(OUT/f'zero_{variant}.json',results)
    print('Zero-GS complete',variant,flush=True)


def paired(variant,arm,seed):
    e=install(variant);e.install(arm)
    job=f'pair.{variant}.{arm}.{seed}'
    marker=OUT/f'jobs/{job}.started.json'
    if marker.exists():
        # One explicitly audited extraction defect: first attempted window
        # failed before any complete window or gradient. Preserve its receipt.
        repair=OUT/'repair_first_window.json'
        assert repair.exists() and json.loads(repair.read_text())['job']==job
        assert not (OUT/f'jobs/{job}.complete.json').exists()
        assert not (OUT/f'jobs/{job}.retry1.started.json').exists()
        marker=OUT/f'jobs/{job}.retry1.started.json'
    p=e.read(ROOT/'runs/results/EXP115/protocol.json')
    # Only output accounting cap changes. Evaluation uses the original source
    # plan for DS version and checkpoint identity; original data are read-only.
    import torch
    cp=ROOT/f'runs/results/EXP115/{arm}/seed{seed}/models/last.pt'
    state=torch.load(cp,map_location='cpu',weights_only=False)
    L=e.Learners(seed,state['state'].get('t',{}).get('meta',{}).get('scales'));L.restore(state['state'])
    original=e.digest(L.state())
    eng=e.Engine(e.ROOT/arm/f'seed{seed}',p)
    raw_charge=eng.charge
    def checked(plan,run,period,start,tail=0,**kw):
        charge(job,period,start,tail=tail)
        return raw_charge(plan,run,period,start,tail,**kw)
    eng.charge=checked
    case=copy.deepcopy(next(c for c in p['cases'] if c['seed']==seed and c['part']=='test' and c['index']==0))
    dump(marker,dict(job=job,checkpoint_sha256=e.sha(cp)))
    tick=time.perf_counter()
    if arm=='mono':
        case['slots']=8
        z=eng.ds_episode(L,case,job,train=False)
    else:
        physical=e.old112.physical if variant=='before' else e.physical_checkpoint
        physical.ROOT=eng.root
        physical.charge=lambda run,period,start,tail=0,**kw:checked(p,run,period,start,tail,**kw)
        physical.record_gradient=lambda *a,**k:(_ for _ in ()).throw(AssertionError('Frozen update'))
        physical.save_state=lambda *a,**k:None
        from edge_joint.adaptive_storage import random_state,restore_random
        rng=random_state();s=physical.initial(p,L,case)
        z=physical.execute(p,s,job,9,train=False)
        L.s.actions=s['initial_S_actions'];restore_random(rng)
    assert e.digest(L.state())==original,'Frozen learning state changed'
    dump(OUT/f'jobs/{job}.complete.json',dict(seconds=time.perf_counter()-tick,GS=9 if arm=='multi' else 8,
        checkpoint_sha256=e.sha(cp),state_preserved=True,metrics=z['metrics'],result=str(eng.root/f'episodes/{job}.json')))
    print('Paired run complete',job,'seconds',time.perf_counter()-tick,flush=True)


def smoke():
    from edge_joint import matched_service as e,experiment,validation
    import torch
    torch.set_num_threads(1)
    root=OUT/'standalone';experiment.set_root(root);p=experiment.register();experiment.verify(p)
    old=e.Engine.charge
    def counted(self,plan,name,period,start,tail=0,**kw):
        charge('smoke.'+name,period,start,tail=tail)
        return old(self,plan,name,period,start,tail,**kw)
    e.Engine.charge=counted
    # All production environment/configuration/model construction must work
    # without even reading a historical experiment result directory.
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            name=str(args[0]).replace('\\','/').lower()
            if '/results/exp' in name:raise AssertionError('Historical data access in standalone run: '+name)
    sys.addaudithook(guard)
    validation.preflight(p);validation.smoke(p)
    assert not [n for n in sys.modules if n.startswith('scripts.exp')]


if __name__=='__main__':
    register()
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['zero','paired','smoke']);ap.add_argument('--variant',choices=['before','after'],default='after');ap.add_argument('--arm',choices=['multi','mono']);ap.add_argument('--seed',type=int)
    args=ap.parse_args()
    if args.phase=='zero':zero(args.variant)
    elif args.phase=='paired':paired(args.variant,args.arm,args.seed)
    else:smoke()
