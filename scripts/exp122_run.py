"""Serial bounded EXP122 launcher. Each frozen job uses an independent process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from scripts.exp122_diagnosis import ROOT,SEEDS,read,write,now


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    if a.resume:(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True)
    assert (ROOT/'physical_protocol.json').exists()
    assert (ROOT/'zero_gs_checks.json').exists() and read(ROOT/'zero_gs_checks.json')['passed']
    plan=read(ROOT/'physical_protocol.json');jobs=[]
    seal=read(ROOT/'execution_seal.json')
    from scripts.exp122_diagnosis import sha
    assert all(sha(f)==h for f,h in seal['files'].items()),'Execution source changed since sealing'
    for seed in SEEDS:jobs.append((f'prefix.{seed}',['prefix','--seed',str(seed)]))
    for mode in ('D0_KEEP_S','P1_REPLAY_P3','P4_KEEP_P3'):
        for seed in SEEDS:
            logical=f'{mode}.{seed}'
            if logical in plan.get('skipped_jobs',{}):continue
            job=plan.get('job_aliases',{}).get(logical,logical)
            args=['full','--seed',str(seed),'--mode',mode]
            if job!=logical:args+=['--attempt',job.removeprefix(logical+'.')]
            jobs.append((job,args))
    for seed in SEEDS:
        p=plan['timing_periods'][str(seed)]
        for arm in ('keep','redeploy'):jobs.append((f'timing.{seed}.p{p}.{arm}',['fork','--seed',str(seed),'--kind','timing','--period',str(p),'--arm',arm]))
        for p in (33,113):
            for arm in ('keep','delete'):jobs.append((f'replica.{seed}.p{p}.{arm}',['fork','--seed',str(seed),'--kind','replica','--period',str(p),'--arm',arm]))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(job,args):
        if (ROOT/'jobs'/job/'summary.json').exists():
            cached=read(ROOT/'jobs'/job/'summary.json')
            assert cached['job']==job and cached['new_gradients']==0
            if cached.get('source_sha256'):assert cached['source_sha256']==plan['models'][str(cached['seed'])]['sha256']
            return True
        if (ROOT/'PAUSE_REQUESTED').exists():return False
        stdout=ROOT/'process_logs'/f'{job}.stdout.log';stdout.parent.mkdir(parents=True,exist_ok=True)
        stderr=stdout.with_name(f'{job}.stderr.log')
        # A failed physical attempt is never silently retried.
        attempted=read(ROOT/'physical_budget.json')['jobs'] if (ROOT/'physical_budget.json').exists() else {}
        if job in attempted and not (ROOT/'paused'/f'{job}.json').exists():
            raise RuntimeError('Incomplete attempted job requires explicit investigation: '+job)
        write(ROOT/'launcher.json',dict(at=now(),job=job,pid=os.getpid(),status='running'))
        with stdout.open('a',encoding='utf8') as out,stderr.open('a',encoding='utf8') as err:
            r=subprocess.run([sys.executable,'-B','-m','scripts.exp122_diagnosis',*args],stdout=out,stderr=err,env=env)
        if r.returncode==75:return False
        if r.returncode:raise RuntimeError(f'{job} failed ({r.returncode}); inspect {stderr}')
        print(job,'complete',flush=True);return True
    for job,args in jobs:
        if not run(job,args):return
    selection=ROOT/'schedule_selection.jsonl'
    chosen=[json.loads(line) for line in selection.read_text().splitlines()] if selection.exists() else []
    for r in chosen:
        for arm in ('learned','p3'):
            job=f'schedule.{r["seed"]}.{r["category"]}.{arm}'
            if not run(job,['fork','--seed',str(r['seed']),'--kind','schedule','--category',r['category'],'--arm',arm]):return
    write(ROOT/'launcher.json',dict(at=now(),status='complete',physical_budget=read(ROOT/'physical_budget.json'),missing_schedule_strata=[(s,c) for s in SEEDS for c in plan['schedule_categories'] if not any(r['seed']==s and r['category']==c for r in chosen)]))

if __name__=='__main__':main()
