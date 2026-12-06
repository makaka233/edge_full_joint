"""Explicit bounded train/evaluate/resume jobs, isolated from EXP115 training.

This API is usable by the next registered experiment; EXP116 CLI still enforces
its own640-GS cap. It does not authorize any multi-scenario long training.
"""
from pathlib import Path
from . import environment as e
from .learning import Learners,Runner,load,save,m,SCHEMES,calibrate_timing_smoke,require_timing_scales

def frozen_exp115(path,scheme,protocol):
    assert scheme in ('adaptive','aggregate')
    path=Path(path);assert path.as_posix() in protocol['protected_models']
    assert e.sha(path)==protocol['protected_models'][path.as_posix()]
    import torch
    z=torch.load(path,map_location='cpu',weights_only=False)
    p=e.read('runs/results/EXP115/protocol.json');assert z['identity']==e.fp(p)
    arm=SCHEMES[scheme]['organization'];assert z['arm']==arm
    L=m.Learners(z['seed'],z['state'].get('t',{}).get('meta',{}).get('scales'),arm=arm)
    L.restore(z['state']);assert m.digest(L.state())==m.digest(z['state'])
    if hasattr(L,'t'):
        scales=require_timing_scales(L)
        if scales['source_steps']!=5040 or scales!=e.read(path.parent.parent/'sealed_scales.json'):
            raise ValueError('EXP115 checkpoint C0/P0 differs from its seed-specific formal calibration seal')
    L.scheme=scheme;return L

def execute(protocol,manifest,resume=False):
    plan=e.read(manifest)
    assert plan['mode'] in ('fixed_model_generalization','independent_training')
    assert plan['scheme'] in SCHEMES and plan['scenario'] in e.levels()
    assert plan['level'] in e.levels()[plan['scenario']]['levels']
    assert all(j['kind'] in ('DS','T','evaluation') for j in plan['jobs'])
    root=(e.ROOT/'jobs'/plan['id']).resolve();assert root.is_relative_to((e.ROOT/'jobs').resolve())
    root.mkdir(parents=True,exist_ok=True);registration=root/'registration.json'
    if registration.exists():assert e.read(registration)==plan
    else:e.write(registration,plan)
    assert sum(j['case']['slots'] for j in plan['jobs'])<=640,'Long training needs next-round registration and authorization'
    runner=Runner(protocol,root);last=root/'models/last.pt'
    if last.exists():
        L,meta=load(last,runner.identity);done=meta.get('done',[])
    else:
        if plan['mode']=='fixed_model_generalization':
            assert all(j['kind']=='evaluation' for j in plan['jobs'])
            if plan.get('exp115_checkpoint'):
                L=frozen_exp115(plan['exp115_checkpoint'],plan['scheme'],protocol)
            else:L,_=load(Path(plan['checkpoint']),runner.identity)
        else:
            assert not plan.get('checkpoint') and not plan.get('exp115_checkpoint'),'Independent training starts randomly'
            L=Learners(plan['scheme'],plan['seed'])
        done=[]
    assert L.scheme==plan['scheme']
    transaction=root/'transaction.json';state=e.read(transaction) if transaction.exists() else {}
    pause=e.ROOT/'PAUSE_REQUESTED'
    if resume and pause.exists():
        e.write(root/'pause_history.json',e.read(pause));pause.unlink()
    for job in plan['jobs']:
        name=job['name']
        if name in done:continue
        kind=job['kind'];train=kind!='evaluation'
        assert plan['mode']=='independent_training' or not train
        long=L.scheme=='static' or kind=='T' or (not train and hasattr(L,'t'))
        pending=state.get('name')==name and not state.get('committed')
        # Never silently repeat a lost physical prefix. Only actual full queue
        # snapshots can be resumed; an interrupted8-step DS episode needs audit.
        if pending:assert resume and long and (root/f'states/{name}.pkl').exists()
        if kind=='T':
            if not hasattr(L,'t'):
                raise ValueError('T job requires a scheme with a timing learner')
            source=job.get('calibration_job')
            if L.t.scales.get('unsealed') and source is not None:
                if source not in done or not any(j['name']==source and j['kind']=='DS' for j in plan['jobs']):
                    raise ValueError('T calibration_job must name a completed DS job in this manifest')
                calibrate_timing_smoke(L,root/f'episodes/{source}.json',runner.identity)
            require_timing_scales(L)
        e.write(transaction,dict(name=name,committed=False,attempted=e.read(e.ROOT/'budget.json')['attempted']))
        if not train:
            z=runner.evaluate(L,job['case'],name,plan['scenario'],plan['level'],resume=pending)
            L=runner.resumed
            if z.get('paused'):return
        elif long:
            z=runner.continuous(L,job['case'],name,family=plan['scenario'],level=plan['level'],resume=pending)
            L=runner.resumed
            if z.get('paused'):return
        else:z=runner.ds(L,job['case'],name,train,plan['scenario'],plan['level'])
        done.append(name);save(L,last,runner.identity,done=done)
        e.write(transaction,dict(name=name,committed=True))
        if job.get('fixed_validation'):
            score=z['metrics']['reward_sum'];best=root/'best_receipt.json'
            if not best.exists() or score>=e.read(best)['score']:
                save(L,root/'models/best.pt',runner.identity,validation=name)
                e.write(best,dict(score=score,validation=name))
    e.write(root/'completion.json',dict(done=done,counts=L.counts(),mode=plan['mode'],at=m.now().isoformat()))
