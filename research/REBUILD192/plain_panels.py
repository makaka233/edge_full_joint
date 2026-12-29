"""H8 linear readout comparison. Only executes independent evaluation jobs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from . import compact_panels as controls, balanced_panels as full
from .admission_panels import read,occupied
from .panels import ROOT,OUT,ready,sha

SOURCE='h8_linear'
QUEUES=(*full.QUEUES,'queue_e')
TRAIN=['study192','plain','learn','--run',SOURCE,'--seed','192941','--updates','1536',
       '--pairs','2','--steps','12','--workers','4']


def plan():
    for j in controls.plan():
        name=f"plain_dev_{j['first']}_{j['update']}"
        replace={controls.SOURCE:SOURCE,'compact':'plain',j['name']:name}
        yield dict(j,name=name,src=SOURCE,cmd=[replace.get(k,k) for k in j['cmd']])


def sources():
    info=read(OUT/SOURCE/'run.json')
    other=read(OUT/full.SOURCE/'run.json')
    if (info['argv'][1:]!=TRAIN or info['dll']!=other['dll'] or
        any(info['hashes'].get(k)!=h for k,h in other['hashes'].items())):
        raise ValueError('not the registered training pair')
    for path in ('training/plain192.py','training/stagebalance192.py','training/compact192.py'):
        blob=subprocess.check_output(['git','cat-file','blob',info['revision']+':'+path],cwd=ROOT)
        if sha(ROOT/path)!=info['hashes'][Path(path).name] or hashlib.sha256(blob).hexdigest()!=sha(ROOT/path):
            raise ValueError('changed code')
    return info


def check(j):
    info=sources()
    d=OUT/j['name']
    meta=read(d/'run.json')
    if (meta['argv'][1:]!=j['cmd'][4:] or info['dll']!=meta['dll'] or
        any(meta['hashes'].get(k)!=h for k,h in info['hashes'].items())):
        raise ValueError('wrong evaluation')
    saved={f'{SOURCE}-{u}-base':sha(OUT/SOURCE/f'w{u:05d}.pt') for u in j['at']}
    s=read(d/'summary.json')
    if set(s['results'])!=set(saved) or saved!=read(d/'sources.json'):
        raise ValueError('checkpoint drift')
    byname={name:[] for name in saved}
    for i in range(j['first'],j['first']+j['systems']):
        data=read(d/f'{i}.json')
        if set(data)!=set(saved) or len({(z[0]['hash'],z[0]['requests']) for z in data.values()})!=1:
            raise ValueError('wrong subjects')
        for name,z in data.items():
            a=z[0]
            if (len(z)!=1 or (a['index'],a['split'],a['arm'],a['steps'])!=(i,'dev',0,j['steps'])
                or a['observations']!=int(name.split('-')[1])*2 or not 0<=a['integration_error']<=1.e-7
                or not (d/f'{i}_{name}_0.npz').is_file()):
                raise ValueError('unmatched observation')
            byname[name].append(a)
    for name,z in byname.items():
        n=sum(a['requests'] for a in z)
        b=s['results'][name]
        if (n!=b['requests'] or b['cases']!=len(z) or sum(a['backlog']>10000 for a in z)!=b['severe']
            or b['peak']!=max(a['backlog'] for a in z)
            or not math.isclose(sum(a['total'] for a in z)/n,b['delay'],abs_tol=1.e-12,rel_tol=1.e-12)):
            raise ValueError('panel reconstruction')
    return dict(sha=sha(d/'summary.json'),results=s['results'],seconds=s['wall'])


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not a.out.isidentifier() or a.out in QUEUES or Path.cwd()!=ROOT:
        raise ValueError('expected unique output name and root directory')
    info=sources()
    out=OUT/a.out
    out.mkdir()
    jobs=list(plan())
    before=time.monotonic()
    with (out/'plan.json').open('x') as f:
        json.dump(dict(jobs=jobs,script=sha(Path(__file__)),training=sha(OUT/SOURCE/'run.json'),
                       training_revision=info['revision'],peers=QUEUES),f,indent=2)

    def log(event,**data):
        line=json.dumps(dict(job=j['name'],time=time.time(),event=event,**data),allow_nan=False)
        with (out/'events.jsonl').open('a') as f:
            print(line,file=f)
        print(line,flush=True)

    for j in jobs:
        try:
            if (OUT/j['name']).exists():
                log('checked',**check(j))
                continue
            start=time.monotonic()
            while not ready(j) or sum(map(occupied,QUEUES))>=2:
                if time.monotonic()-start>3*3600:
                    raise TimeoutError('pending evaluation or checkpoint')
                time.sleep(16)
            with (out/(j['name']+'.log')).open('xb') as f:
                proc=subprocess.Popen(j['cmd'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                log('started',pid=proc.pid)
                rc=proc.wait()
            if rc:
                raise RuntimeError(rc)
            log('finished',**check(j))
        except Exception as e:
            log('failed',error=str(e))
            raise
    with (out/'finished.json').open('x') as f:
        json.dump(dict(count=len(jobs),seconds=time.monotonic()-before),f)


if __name__=='__main__':
    main()
