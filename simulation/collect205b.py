"""Consolidate the original B panel after the two diagnostic queues exit.

No main scoring is launched here. If a waiting queue timed out, only missing
diagnostics with a completed guided anchor are eligible. Never replay a seed
with partial files. The aggregate panel requires every registered result.
"""
import sys,json,time
import numpy as np
from simulation.build205 import ROOT
from simulation.replay205b import diagnose,save,revision
from simulation.cross205b import run as cross,collect
from simulation.audit_replay205b import run as candidates
from simulation.support205b import attribution
from simulation.equivalence205b import characterize
from simulation.audit205b import audit
from simulation.substitution205 import diagnose as substitution
from simulation.value205b import run as value

def run(panel,archive,paired,demand,label):
    src,d,c,e,log=[ROOT/a for a in (panel,archive,paired,demand,label)]
    log.mkdir()
    seeds=json.loads((src/'run.json').read_text())['config']['seeds']
    record=dict(sha=revision(),start=time.time(),completed=[],new_replay=[],new_cross=[])
    save(log/'run.json',record)
    while len(record['completed'])<len(seeds):
        changed=False
        for s in seeds:
            if s in record['completed']:continue
            anchor=src/f'{s}_guided'
            if anchor.with_suffix('.failure').exists():raise RuntimeError(s)
            if not anchor.with_suffix('.json').exists():continue
            files=[d/f'{s}_{t}.{ext}' for t in (0,7200) for ext in ['json','npz']]
            if not any(p.exists() for p in files):
                diagnose((s,d,panel,'guided','move'))
                record['new_replay'].append(s)
            if not all(p.exists() for p in files):raise RuntimeError(('partial archive',s))
            if not (c/f'{s}.json').exists():
                cross((src,d,c,s))
                record['new_cross'].append(s)
            record['completed'].append(s)
            save(log/'run.json',record)
            changed=True
        if not changed:time.sleep(30)
    if not (c/'summary.json').exists():collect(c,seeds)
    candidates(archive)
    attribution(archive)
    characterize(panel,archive)
    record['paired_end']=time.time()
    save(log/'run.json',record)
    while True:
        try:info=json.loads((src/'run.json').read_text())
        except json.JSONDecodeError:info={}
        if 'failures' in info:break
        time.sleep(30)
    if info['failures']:raise RuntimeError(info['failures'])
    for s in seeds:
        with np.load(e/f'{s}.npz') as raw:
            for k in info['config']['arms']:
                with np.load(src/f'{s}_{k}.npz') as f:
                    np.testing.assert_array_equal(f['meta'][-1,6:8],raw['digest'])
                    np.testing.assert_array_equal(f['stats'][-1][:,[0,3,22,23]],raw['stats'][:,[0,3,22,23]])
    for part in ['development','additional','all']:audit(panel,part)
    substitution(panel)
    value(panel)
    record['end']=time.time()
    save(log/'run.json',record)

if __name__=='__main__':run(*sys.argv[1:])
