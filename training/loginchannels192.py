"""H7 audit on exactly the five H6 dependency interventions."""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import draw, key, provision
from simulation.world192 import OUT, STEP
from research.REBUILD192.paired_runs import require, read
from training import admission192 as h7, dependence192 as base
from training.persistlogin192 import CHECKPOINTS, ARCHIVE, digest
from training.run192 import start, write

PRIOR=OUT/'dep_1536'
CASES=range(19285000,19285024)


@torch.no_grad()
def study(ix, model, out):
    s=provision(draw('audit', ix))
    stream=s.exogenous(base.NSTEP*STEP)
    actor,fore,resp,counts,beta=model
    opts=SimpleNamespace(steps=base.NSTEP,seed=key('audit',ix,'eval'))
    ref=h7.run(s,stream,*model,None,0,opts)
    estimate=h7.Opening(fore,h7.sensor(s),beta)
    previous=read(PRIOR/f'{ix}.json')['base']
    identity=ref.row['hash'],ref.row['requests']
    require(identity==(previous['hash'],previous['requests']), 'unmatched H6 stream')
    with np.load(PRIOR/f'{ix}_base.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(ref.tape['history'],z['history'])
    arms={}
    for mode in base.GROUPS:
        row,tape=base.simulate(s,stream,(actor,estimate,resp,counts),mode,opts,out)
        require((row['hash'],row['requests'])==identity, 'request drift')
        np.testing.assert_array_equal(tape['history'],ref.tape['history'])
        if mode=='base':
            for k,v in tape.items():
                np.testing.assert_array_equal(ref.tape[k],v,err_msg=k)
            require(row['total']==ref.row['total'], 'deployment outcome')
        n={'order':2,'region':1}.get(mode,0)
        np.testing.assert_array_equal(tape['x'][:n],ref.tape['x'][:n])
        row['changed_bits']=(tape['x']!=ref.tape['x']).sum((1,2))
        row['archive']=digest(out/f'{ix}_{mode}.npz')
        arms[mode]=row
    write(out/f'{ix}.json',arms)
    return arms


def main(argv=None):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--workers',type=int,choices=[1],required=True)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=OUT/'h7_login'
    require(all(digest(root/k)==v for k,v in ARCHIVE.items()),'archive')
    model,sha=h7.frozen('h7_login',1536)
    require(sha==CHECKPOINTS[1536],'state')
    t=time.perf_counter()
    out=start(args)
    ref=read(root/'run.json')
    meta=read(out/'run.json')
    require(meta['dll']==ref['dll'] and meta['argv'][1:3]==['study192','loginchannels']
            and all(meta['hashes'].get(k)==v for k,v in ref['hashes'].items()),'protocol or physics')
    write(out/'protocol.json',dict(weight=sha,source=ref['revision'],prior=digest(PRIOR/'summary.json'),
          cases=list(CASES),rules=digest(Path('research/REBUILD192/LOGIN_CHANNELS.md'))))
    rows=[]
    try:
        for ix in CASES:
            rows.append(study(ix,model,out))
            print(ix,len(rows),round(time.perf_counter()-t,2),flush=True)
    except Exception as exc:
        write(out/'error.json',dict(error=repr(exc),completed=len(rows)))
        raise
    result=base.report(rows)
    for name,d in result.items():
        d['both20']=base.summarize([v for v in rows if max(v['base']['backlog'],v[name]['backlog'])<=20],name)
    write(out/'summary.json',dict(groups=result,seconds=time.perf_counter()-t,source=sha,
          cases=[digest(out/f'{i}.json') for i in CASES]))
