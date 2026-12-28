"""One independent confirmation panel, no early stop or checkpoint search."""
from pathlib import Path
from time import sleep
import json
import math
import subprocess
import sys

from research.REBUILD181.evaluate import BASE, ROOT, MAIN, DEV
from training.eval180 import _digest, _publish

HELD = [181941,181942,181943]


def read(file):
    return json.loads(file.read_text('utf8'))


def panel(src, step, inputs):
    name = f'hold_{src}_{step:04d}'
    checkpoint = BASE/src/f'step_{step:04d}.pt'
    while not checkpoint.exists():
        sleep(20)
    folder = BASE/name
    doc = folder/'summary.json'
    if not doc.exists():
        cmd = [sys.executable,'-B','-u','-m','training.deployment','evaluate181','--run',name,
               '--source',src,'--step',str(step),'--periods','168','--workers','3',
               '--seeds',*map(str,HELD),'--temp','0.18']
        print('start',name,flush=True)
        subprocess.run(cmd,check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
    q = read(doc)
    c = q['config']
    if (not q['complete'] or c['source']!=src or c['step']!=step or c['periods']!=168
            or c['seeds']!=HELD or c['modes']!=[7] or c['fixed'] or c['reference']
            or q['temperature']!=.18 or q['weight']!=_digest(checkpoint)
            or q['dll_sha256']!=read(BASE/src/'run.json')['dll_sha256']
            or [f['seed'] for f in q['flows']]!=HELD):
        raise ValueError(doc)
    for f in q['flows']:
        if f['inputs']!=inputs.setdefault(f['seed'],f['inputs']):
            raise ValueError('exogenous mismatch')
        path=folder/f['path']
        rows=list(map(json.loads,path.read_text('utf8').splitlines()))
        if (len(rows)!=168 or not rows[-1]['done'] or rows[-1]['completed']!=f['n']
                or rows[-1]['arrived']!=f['n'] or _digest(path)!=f['sha256']
                or sum(v['pending']>10000 for v in rows)!=f['severe']
                or not math.isclose(math.fsum(v['request_s'] for v in rows), f['request_s'],rel_tol=2e-8)):
            raise ValueError(path)
    a=q['aggregate']['7']
    if not math.isclose(math.fsum(f['request_s'] for f in q['flows'])/sum(f['n'] for f in q['flows']),
                        a['mean_s'], rel_tol=2e-8):
        raise ValueError('mean')
    print(name,round(a['mean_s']*1000,3),a['severe'],a['peak'],flush=True)
    return dict(**a, individual_ms=[f['mean_s']*1000 for f in q['flows']],summary_sha256=_digest(doc))


if __name__=='__main__':
    other=set(MAIN+DEV+(181701,181702,181703))
    for src in ('G1','L1','G2','L2'):
        other.update(read(BASE/src/'run.json')['scenes'])
    if other.intersection(HELD):
        raise ValueError('holdout overlap')
    inputs={}
    results={f'{src}_{k}':panel(src,k,inputs) for k in (512,1000,1280) for src in ('G2','L2')}
    _publish(BASE/'holdout.json',dict(results=results,inputs=inputs,temperature=.18))
