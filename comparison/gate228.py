"""Independent phase gate. Numeric failure is final for a cohort; success still needs review."""
from pathlib import Path
import json
import numpy as np
from training.physical228 import ROOT,save
from comparison.report228 import read


def signature(z):
    return z['hash_lo'],z['hash_hi'],z['q']


def criteria(h,whole,direct,combo):
    return dict(latency=200<=h['delayMS']<=400,wired=.15<=h['wired']<=.4,
                whole=h['delayMS']<=whole*.80,
                direct=h['delayMS']<=min(direct*.85,direct-30),
                portfolio=h['delayMS']<=min(combo*.85,combo-30))


def gate(tag):
    d=ROOT/tag
    manifest=read(d/'manifest.json')
    audit=read(d/'audit.json')
    diag=read(d/'diagnosis.json')
    assert manifest==audit['manifest'] and audit['deep']
    assert manifest['raw'] and manifest['separate'] and not manifest['grid']
    assert manifest['seconds']==10800 and manifest['duration']==120
    assert manifest['budget']==2 and manifest['trials']==3
    assert manifest['rev']!='working tree'
    model=read(ROOT/manifest['model'])
    train=model['manifest']
    training=set(range(train['seed'],train['seed']+train['count']))
    ids=list(range(manifest['seed'],manifest['seed']+manifest['count']))
    assert not training.intersection(ids)
    assert [r['seed'] for r in diag['systems']]==ids
    methods=set(manifest['methods'])
    assert {'jointsearch','portfolio','summary','jointsearchzero','portfoliozero',
            'wholebalance','fillbalance','entire',model['best_direct'],model['best_whole']}<=methods
    for i in ids:
        p=d/str(i)
        system=read(p/'system.json')
        plans=read(p/'plans.json')
        assert system['revision']==manifest['rev'] and system['noise']==101*i+71
        assert set(plans)==methods==set(read(p/'complete.json'))
        assert max(system['whole_cpu'])<1 and max(system['whole_link'])<1
        runs={name:read(p/(name+'.json')) for name in methods}
        assert len({signature(v) for v in runs.values()})==1
        trials=[]
        for name,z in runs.items():
            assert z['done']==z['q'] and z['elapsed']>=manifest['seconds']
            assert z['history'][-1][0]==manifest['seconds']
            assert z['decisions']==(z['q'] if z['whole'] else z['stages'])
            assert z['scheduler']==model[('single' if z['whole'] else 'parts')+'scheduler']
            assert z['scheduler']==plans[name]['scheduler']
            assert abs(z['demand']-z['served'])<1e-8*z['demand']
            if name in ('jointsearch','entire','portfolio','summary'):
                b=read(p/(name+'-budget.json'))
                assert len(b['trials'])==manifest['trials']
                assert all(y['q']==y['done'] and y['history'][-1][0]==manifest['duration']
                           for y in b['trials'])
                trials.extend(signature(y) for y in b['trials'])
                prefix='joint' if name=='jointsearch' else name
                pick=int(np.argmin([y['ms'] for y in b['trials']]))
                np.testing.assert_array_equal(np.load(p/(name+'.npy')),np.load(p/(prefix+'-forecast'+str(pick)+'.npy')))
                if name+'zero' in methods:
                    np.testing.assert_array_equal(np.load(p/(name+'zero.npy')),np.load(p/(prefix+'-forecast0.npy')))
        assert len(set(trials))==1 and signature(runs['jointsearch']) not in trials
    summary=audit['summary']
    whole=min(summary[m]['delayMS'] for m in methods if m.startswith('whole') or m=='entire')
    direct=min(summary[m]['delayMS'] for m in {model['best_direct'],'fillbalance'})
    combo=summary['portfolio']['delayMS']
    passed=criteria(summary['jointsearch'],whole,direct,combo)
    row=dict(version=manifest['rev'],cohort=tag,systems=ids,whole_ms=whole,direct_ms=direct,
             portfolio_ms=combo,required_max_ms=min(.8*whole,.85*direct,direct-30,.85*combo,combo-30),
             tests=passed,decision='needs independent review' if all(passed.values()) else 'failed',
             observed_selection_floor_ms=diag['oracle_observed_only_ms'])
    save(d/'gate.json',row)
    return row
