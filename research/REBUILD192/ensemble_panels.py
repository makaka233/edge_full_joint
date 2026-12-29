"""Queue only independent H6 development checkpoints, without changing training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .panels import OUT, ROOT, ready, sha

SOURCE='h6_joint'
REVISION='fe993b12'
SHORT=[48,96,160,256,384,512,640,768,896,960,1000,1024,1152,1280,1408,1536]
LONG=[48,512,1000,1536]


def plan():
    for u in SHORT:
        for first,size,steps in ((0,12,12),(24,12,12),(36,8,336)):
            if steps==336 and u not in LONG:
                continue
            at=[0,8,24,48] if u==48 and steps==12 else [992,1000] if u==1000 and steps==12 else [u]
            name=f'h6_dev_{first}_{u}'
            cmd=[sys.executable,'-B','-m','training.deployment','study192','ensemble','validate',
                 '--run',name,'--source',SOURCE,'--first',str(first),'--systems',str(size),
                 '--steps',str(steps),'--workers','2','--at',*map(str,at)]
            yield dict(src=SOURCE,name=name,first=first,systems=size,steps=steps,at=at,update=u,cmd=cmd)


def read(path):
    return json.loads(path.read_bytes())


def check(j):
    d=OUT/j['name']
    info=read(d/'run.json')
    train=read(OUT/SOURCE/'run.json')
    if (info['argv'][1:]!=j['cmd'][4:] or info['dll']!=train['dll'] or
        any(info['hashes'].get(k)!=v for k,v in train['hashes'].items())):
        raise ValueError('wrong command or engine')
    sources={f'{SOURCE}-{k}-base':sha(OUT/SOURCE/f'w{k:05d}.pt') for k in j['at']}
    summary=read(d/'summary.json')
    if read(d/'sources.json')!=sources or set(summary['results'])!=set(sources):
        raise ValueError('wrong model')
    for i in range(j['first'],j['first']+j['systems']):
        data=read(d/f'{i}.json')
        if set(data)!=set(sources):
            raise ValueError('missing run')
        for g,r in data.items():
            row=r[0]
            if (len(r)!=1 or row['index']!=i or row['steps']!=j['steps'] or
                row['observations']!=int(g.split('-')[1])*2 or row['integration_error']>1.e-7 or
                not (d/f'{i}_{g}_0.npz').is_file()):
                raise ValueError('different system, missing evidence or bad reconstruction')
    return dict(results=summary['results'],sha=sha(d/'summary.json'),seconds=summary['wall'])


def primary_idle():
    a=OUT/'queue_a'/'events.jsonl'
    last=a.read_bytes().splitlines()[-1]
    try:
        return json.loads(last)['event']!='started'
    except ValueError:
        return False


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    info=read(OUT/SOURCE/'run.json')
    if (not a.out.isidentifier() or not info['revision'].startswith(REVISION) or
        info['argv'][1:]!=['study192','ensemble','learn','--run',SOURCE,'--seed','192941',
                            '--steps','12','--pairs','2','--updates','1536','--workers','4']):
        raise ValueError('training source or output')
    out=OUT/a.out
    out.mkdir()
    jobs=list(plan())
    start=last=time.time()
    with (out/'plan.json').open('x') as f:
        json.dump(dict(jobs=jobs,script=sha(Path(__file__)),training=sha(OUT/SOURCE/'run.json'),
            revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()),f,indent=2)

    def log(event,**data):
        line=json.dumps(dict(time=time.time(),event=event,job=j['name'],**data),allow_nan=False)
        with (out/'events.jsonl').open('a') as f:
            f.write(line+'\n')
        print(line,flush=True)

    for j in jobs:
        if (OUT/j['name']).exists():
            log('checked',**check(j))
            continue
        while not ready(j) or not primary_idle():
            if time.time()-last>3600:
                raise TimeoutError('No H6 checkpoint or free evaluation slot within one hour')
            time.sleep(15)
        with (out/(j['name']+'.log')).open('xb') as f:
            proc=subprocess.Popen(j['cmd'],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
            log('started',pid=proc.pid)
            rc=proc.wait()
        if rc:
            log('failed',exit=rc)
            raise RuntimeError(j['name'])
        log('finished',**check(j))
        last=time.time()
    with (out/'finished.json').open('x') as f:
        json.dump(dict(count=len(jobs),seconds=time.time()-start),f)


if __name__=='__main__':
    main()
