"""Local evaluation queue only. Never launch training or feed results into a policy.

Run at project root with python -B -m research.REBUILD192.panels --out queue_a.
The main program evaluates at most one panel at once. Another process has
already taken responsibility for H3 through 1152, Linear through 256 and
H5 day 0..48. This schedule is frozen for the remainder of these runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/results/REBUILD192'
SOURCES = {'h3':'h3_duration','linear':'h3_linear','h5':'h5_exposure'}
SHORT = {
    'h3':[1280,1408,1536],
    'linear':[512,1000,1280,1536],
    'h5':[96,160,256,384,512,640,768,896,960,992,1000,1024,1152,1280,1408,1536],
}
LONG = {'h3':[1536], 'linear':[512,1000,1536], 'h5':[48,512,1000,1536]}


def plan():
    for tag,src in SOURCES.items():
        for first,systems,steps,checkpoints in [
            (0,12,12,SHORT[tag]), (24,12,12,SHORT[tag]), (36,8,336,LONG[tag])
        ]:
            for u in checkpoints:
                name=f'{tag}_dev_{first}_{u}'
                extra=['controls','shared'] if tag=='linear' else []
                group=f'{src}:{u}:base'
                cmd=[sys.executable,'-B','-m','training.deployment','study192',*extra,
                     'validate','--snapshot','--run',name,'--first',str(first),
                     '--systems',str(systems),'--steps',str(steps),'--workers','3',
                     '--groups',group]
                yield dict(name=name,src=src,update=u,steps=steps,cmd=cmd,group=group,
                           systems=systems,first=first)


def sha(src):
    return hashlib.sha256(src.read_bytes()).hexdigest()


def check(job):
    d=OUT/job['name']
    report=json.loads((d/'summary.json').read_bytes())
    key=job['group'].replace(':','-')
    src=OUT/job['src']/f"w{job['update']:05d}.pt"
    meta=json.loads((d/'run.json').read_bytes())
    if meta['argv'][1:]!=job['cmd'][4:]:raise ValueError('command mismatch')
    if json.loads((d/'sources.json').read_bytes())!={key:sha(src)}:raise ValueError('weights')
    if report['results'][key]['cases']!=job['systems']:raise ValueError('cases')
    for i in range(job['first'],job['first']+job['systems']):
        row=json.loads((d/f'{i}.json').read_bytes())[key][0]
        if row['index']!=i or row['steps']!=job['steps'] or not (d/f'{i}_{key}_0.npz').is_file():
            raise ValueError('incomplete physical evidence')
    return dict(result=report['results'][key],seconds=report['wall'],sha=sha(d/'summary.json'))


def ready(j):
    d=OUT/j['src']
    u=j['update']
    weight=d/f'w{u:05d}.pt'
    if not weight.exists() or (u==1536 and not (d/'summary.json').is_file()):return 0
    # Writers publish weights before appending the corresponding completed step.
    if u<1536 and not (d/f'w{u+1:05d}.pt').exists():return 0
    return weight.stat().st_mtime


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    a=parser.parse_args()
    if not a.out.isidentifier() or Path.cwd()!=ROOT:raise ValueError('project root or output')
    dest=OUT/a.out
    dest.mkdir()
    jobs=list(plan())
    (dest/'plan.json').write_text(json.dumps(dict(jobs=jobs,script=sha(Path(__file__)),
        pid=os.getpid(),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()),
        indent=2),encoding='utf8')
    def log(state,j,**data):
        line=json.dumps(dict(event=state,time=time.time(),job=j['name'],**data),allow_nan=False)
        with (dest/'events.jsonl').open('a',encoding='utf8') as f:f.write(line+'\n')
        print(line,flush=True)
    start=last=time.time()
    pending=[]
    for j in jobs:
        if (OUT/j['name']).exists():log('checked',j,**check(j))
        else:pending.append(j)
    while pending:
        available=[(ready(j),j) for j in pending]
        work=[(t,j) for t,j in available if t]
        if not work:
            if time.time()-last>2700:raise RuntimeError('45 minutes without a due checkpoint; inspect trainers')
            time.sleep(12)
            continue
        j=min(work,key=lambda x:(x[0],x[1]['first']))[1]
        with (dest/(j['name']+'.log')).open('xb') as f:
            child=subprocess.Popen(j['cmd'],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
            log('started',j,pid=child.pid)
            rc=child.wait()
        if rc:
            log('failed',j,exit=rc)
            raise RuntimeError(j['name'])
        log('finished',j,**check(j))
        pending.remove(j)
        last=time.time()
    (dest/'finished.json').write_text(json.dumps(dict(seconds=time.time()-start,count=len(jobs))))


if __name__=='__main__':
    main()
