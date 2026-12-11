"""Independent frozen demand oracle shared by diagnostics and tests only.

This module executes the sealed reference class AST, never a historical
training entry. It is not imported by the active training program.
"""
import ast, hashlib, json
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
from ..paths import PROJECT, FIXTURES, CONFIG as CONFIG_DIR
from ..formal_userplan import make_plan, REGIONS
from ..formal_demand import FormalDemand, DAY, PREF, LONG
HERE=FIXTURES
ROOT=PROJECT

SOURCE={
    HERE/'source_reference'/'_engine'/'dynamic.py':'4557c863bc167afdcd7ce442780ce324c6728ff1',
    HERE/'source_reference'/'long_demand.py':'df1a1b7784e0ed110766b8dfbf847532a807596f',
    HERE/'source_reference'/'user_lifecycle.py':'5dd7fa5dfe1337335148990fac16e791384683b8',
}


def ref_class(file, name,namespace):
    raw=file.read_bytes()
    sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if sha != SOURCE[file]:
        raise ValueError('Frozen demand reference Git blob changed: '+str(file))
    cls=next(n for n in ast.parse(file.read_text()).body if isinstance(n,ast.ClassDef) and n.name==name)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(file),'exec'),namespace)
    return namespace[name]


def ref_world_and_plan(seed, n=336):
    namespace={'np':np,'hashlib':hashlib,'json':json,'Path':Path,'deepcopy':deepcopy}
    namespace['World']=type('OriginalWorld',(object,),{})
    namespace['Arrival']=make_dataclass('Arrival',[('time',float),('user',int),('access',int),('service',int)])
    namespace['stable_seed']=lambda *tokens: int.from_bytes(hashlib.sha256('\0'.join(map(str,tokens)).encode()).digest()[:4],'big')
    DynamicWorld=ref_class(HERE/'source_reference'/'_engine'/'dynamic.py','DynamicWorld',namespace)
    LongDemandWorld=ref_class(HERE/'source_reference'/'long_demand.py','LongDemandWorld',namespace)
    SourceUserPlan=ref_class(HERE/'source_reference'/'user_lifecycle.py','UserPlan',namespace)
    LifecycleDemandWorld=ref_class(HERE/'source_reference'/'user_lifecycle.py','LifecycleDemandWorld',namespace)
    c=SimpleNamespace(n=32,regions=4,services=list(range(10)),user_rate=20/3500.,
      period_seconds=7200.,day_seconds=DAY,region_phases=[0.,.8,1.5,2.3],daily_amplitude=.7)
    source_config=json.loads((CONFIG_DIR/'exp112_lifecycle.json').read_text());source_config['plan_periods']=max(182,n+14)
    source_plan=SourceUserPlan.generate(source_config,seed,'variable',REGIONS)
    migrated_plan=make_plan(seed,training_steps=n)
    assert source_plan.identity==migrated_plan.identity
    params=json.loads((CONFIG_DIR/'experiment.json').read_text())['demand_model'] if (CONFIG_DIR/'experiment.json').exists() else dict(
        regime_initial=[.25,.5,.25],regime_levels=[.7,1.,1.35],hot_region_gain=1.65,hot_service_gain=2.4,
        global_clip=.55,region_clip=.65,service_clip=.8)
    # Frozen demand base fields only; original code computes all new regime
    # innovations itself. Plan is attached *after* LongDemandWorld prehistory.
    groups=np.ones((5,10));[groups.__setitem__((g,slice(2*g,2*g+2)),4.) for g in range(5)]
    first=source_plan.active[0]
    user_counts=source_plan.counts[0]
    original=SimpleNamespace(c=c,params=params,regions=REGIONS,preference=PREF,
      base_pref=np.full((32,10),.1),user_counts=user_counts.copy(),
      user_access=source_plan.access,user_group=source_plan.group,group_affinity=groups,
      users_by_access=[first[source_plan.access[first]==node] for node in range(32)],
      t=0.,rng=np.random.default_rng(0))
    long=LongDemandWorld(original,LONG,seed)
    source=LifecycleDemandWorld(long,source_plan)
    migrated=FormalDemand(migrated_plan,seed)
    return source,migrated
