"""Secondary descriptive statistics for the fixed experiment, without a model or DLL."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def evidence(folder,seed):
    def read(name):
        with (folder/str(seed)/(name+'.jsonl')).open() as f:
            return [json.loads(line) for line in f]
    with (folder/'summary.csv').open() as f:
        runs=[x for x in csv.DictReader(f) if int(x['seed'])==seed]
    top=runs[0]['best_static']
    names=[r['arm'] for r in runs]
    histories={n:read(n) for n in names}
    inputs=read('input')
    assert len(inputs)==168 and len(histories)==9
    def arr(n,k):
        return np.array([x[k] for x in histories[n]])
    def rw(n):
        return arr(n,'reward_raw')
    def fee(n):
        return arr(n,'holding')+arr(n,'switching')
    ordered=np.argsort([x['expected'] for x in inputs],kind='stable')
    strata={}
    for label,idx in zip(('light','middle','heavy'),np.split(ordered,3)):
        strata[label]={name:dict(reward=float(rw(name)[idx].mean()),
             mean_gs_ms=float(arr(name,'e2e_penalized_ms')[idx].mean()),
             timeout=int(arr(name,'timed_out')[idx].sum())) for name in names}
    effects={}
    for a,b in [('g8','g12'),('g12','g16'),('cpu12','g12'),('initial',top),
                ('learned',top),('final','learned'),(top,'current'),(top,'offline')]:
        gap=rw(b)-rw(a)
        delay=arr(a,'e2e_penalized_ms')-arr(b,'e2e_penalized_ms')
        extra=fee(b)-fee(a)
        np.testing.assert_allclose(gap,.01*delay-extra,atol=1e-10,rtol=0)
        effects[a+' to '+b]=dict(net=float(gap.sum()),equivalent_ms_per_GS=float(100*gap.mean()),
            mean_gs_ms_saved=float(delay.mean()),extra_fees=float(extra.sum()),
            strict_wins=int((gap>1e-10).sum()),strict_losses=int((gap< -1e-10).sum()),
            worst_day=float(gap.reshape(14,12).sum(1).min()),best_day=float(gap.reshape(14,12).sum(1).max()))
    fixed=rw(top)
    expected=np.array([x['expected'] for x in inputs])
    exogenous=dict(corr_fixed_diff=float(np.corrcoef(np.diff(expected),np.diff(fixed))[0,1]),
        fixed_abs_diff=float(np.abs(np.diff(fixed)).mean()),
        fixed_largest_jump=float(np.abs(np.diff(fixed)).max()),
        learned_abs_diff=float(np.abs(np.diff(rw('learned'))).mean()))
    return dict(best_static=top,seed=seed,descriptive_load_tertiles=strata,
                comparisons=effects,fluctuations=exogenous)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--root',type=Path,default=Path('runs/results')/Path(__file__).parent.name)
    a=arg.parse_args()
    if not __debug__:
        arg.error('Enable assertions')
    print(json.dumps([evidence(a.root,k) for k in (13,14)],indent=2))
