"""Use the reserved frozen-evaluation budget at the last paired checkpoint."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys


sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from comparison.scenarios import environment as e
from comparison.scenarios.jobs import VERIFY_BRANCH, VERIFY_ROOT, run_coadapt_verify


PLAN=VERIFY_ROOT/'protocol.holdout.json'


def register():
    original=e.read(VERIFY_ROOT/'protocol.recovery.json')
    execution=e.read(VERIFY_ROOT/'execution.recovery.json')
    assert execution['failed']==['t.native.2','t.timing.2']
    for name in execution['failed']:
        root=VERIFY_ROOT/name
        assert e.read(root/'budget.json')==dict(attempted=68,completed=68)
        assert 'sixteen_consecutive_severe_or_large_censor_with_growing_backlog' in (
            root/'console.log').read_text(encoding='utf-8')
    reserved={name:job for name,job in original['jobs'].items() if job['kind']=='evaluation'}
    assert len(reserved)==5 and set(reserved)<=set(execution['blocked'])
    assert not PLAN.exists() and not any(VERIFY_ROOT.glob('holdout.*'))
    paired={'ds.native.2':'ds.native.1','ds.timing.2':'ds.timing.1','warm':'warm'}
    jobs={}
    for name,job in reserved.items():
        new=dict(job,origin=paired[job['origin']])
        for label in ('fixed_s','requires'):
            if label in job:new[label]=paired[job[label]]
        jobs[f'holdout.{name}']=new
    assert sum(job['case']['slots'] for job in jobs.values())==840
    source=subprocess.check_output(['git','rev-parse',VERIFY_BRANCH],text=True).strip()
    dependencies=dict(original['dependencies'])
    for name in paired.values():
        saved=VERIFY_ROOT/original['rerun'].get(name,name)/'learner.pt'
        dependencies[str(saved)]=e.sha(saved)
    dependencies['research/EXP116_COADAPT_VERIFY/HOLDOUT.md']=e.sha('research/EXP116_COADAPT_VERIFY/HOLDOUT.md')
    preserved={name:original['preserved_sources'].get(name,original['source']) for name in paired.values()}
    e.write(PLAN,dict(original,source=source,preserved_sources=preserved,jobs=jobs,
                      dependencies=dependencies,physical_limit=840,training_cycles=1))


def evaluate(name):
    import contextlib
    import torch

    torch.set_num_threads(1)
    root=VERIFY_ROOT/name
    root.mkdir(exist_ok=True)
    with (root/'console.log').open('x',encoding='utf-8') as log, contextlib.redirect_stdout(log):
        run_coadapt_verify(name,evaluation_plan=PLAN)
    return name


def launch(name):
    subprocess.run([sys.executable,'-u',__file__,'--member',name],check=True)
    return name


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        register()
    elif len(sys.argv)==3 and sys.argv[1]=='--member':
        evaluate(sys.argv[2])
    elif not sys.argv[1:]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for complete in pool.map(launch,e.read(PLAN)['jobs']):
                print(complete,'completed',flush=True)
    else:
        raise SystemExit('Expected --register or no arguments')
