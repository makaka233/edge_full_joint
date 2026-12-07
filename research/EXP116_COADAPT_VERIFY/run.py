"""Run the preregistered verification jobs with independent, bounded ledgers."""
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import subprocess
import sys


ROOT = Path('runs/results/EXP116_COADAPT_VERIFY')


def run_one(name,directory):
    root=ROOT/directory
    root.mkdir(exist_ok=True)
    if (root/'receipt.json').exists():
        return True
    if (root/'budget.json').exists() or (root/'console.log').exists():
        print(name,'previous attempt preserved',flush=True)
        return False
    with (root/'console.log').open('xb') as log:
        proc=subprocess.run([sys.executable,'-u','scripts/exp116_compare.py','--phase','coadapt-verify-run','--job',name],
                            stdout=log,stderr=subprocess.STDOUT)
    print(name,'exit',proc.returncode,flush=True)
    return proc.returncode==0 and (root/'receipt.json').exists()


def main():
    recovery=ROOT/'protocol.recovery.json'
    plan=json.loads((recovery if recovery.exists() else ROOT/'protocol.json').read_bytes())
    jobs=plan['jobs']
    dependencies={name:{job[k] for k in ('origin','donor','prior_aux','fixed_s','requires') if job.get(k)}
                  for name,job in jobs.items()}
    pending=set(jobs)
    completed=set()
    failed=set()
    blocked=set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        active={}
        while pending or active:
            size=len(pending)
            for name in sorted(pending):
                if dependencies[name] & (failed|blocked):
                    blocked.add(name)
                    pending.remove(name)
                elif dependencies[name]<=completed and len(active)<4:
                    pending.remove(name)
                    active[pool.submit(run_one,name,plan.get('rerun',{}).get(name,name))]=name
            if not active:
                assert len(pending)<size
                continue
            available,_=wait(active,return_when=FIRST_COMPLETED)
            for task in available:
                name=active.pop(task)
                (completed if task.result() else failed).add(name)
    receipt='execution.recovery.json' if recovery.exists() else 'execution.json'
    (ROOT/receipt).write_text(json.dumps(dict(completed=sorted(completed),failed=sorted(failed),
                                                       blocked=sorted(blocked)),indent=2),encoding='utf-8')
    print('Complete:',len(completed),'failed:',sorted(failed),'blocked:',sorted(blocked),flush=True)
    return bool(failed or blocked)


if __name__=='__main__':
    raise SystemExit(main())
