"""Direct source LongDemandWorld/LifecycleDemandWorld vs migrated FormalDemand.

Loads exact SHA-matched class AST from original GitHub P9 files, with a frozen
fake world supplying only initial network/user metadata. Does not import or
execute unrelated legacy physical simulator. Compares real marked arrivals.
"""
from __future__ import annotations
import ast,hashlib,json,subprocess,sys
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'accelerated')]
from formal_userplan import make_plan,REGIONS
from formal_demand import FormalDemand,H,DAY,PREF,LONG

SOURCE={
    HERE/'source_reference'/'_engine'/'dynamic.py':'4557c863bc167afdcd7ce442780ce324c6728ff1',
    HERE/'source_reference'/'long_demand.py':'df1a1b7784e0ed110766b8dfbf847532a807596f',
    HERE/'source_reference'/'user_lifecycle.py':'5dd7fa5dfe1337335148990fac16e791384683b8',
}


def ref_class(file, name,namespace):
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
    source_config=json.loads((ROOT/'configs'/'exp112_lifecycle.json').read_text());source_config['plan_periods']=max(182,n+14)
    source_plan=SourceUserPlan.generate(source_config,seed,'variable',REGIONS)
    migrated_plan=make_plan(seed,training_steps=n)
    assert source_plan.identity==migrated_plan.identity
    params=json.loads((ROOT/'configs'/'experiment.json').read_text())['demand_model'] if (ROOT/'configs'/'experiment.json').exists() else dict(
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


def test_original_demand_files_all_git_blob_exact():
    for path,expected in SOURCE.items():
        actual=subprocess.check_output(['git','hash-object',str(path)],text=True).strip()
        assert actual==expected,(str(path),actual,expected)


@pytest.mark.parametrize('seed',[13,14])
def test_frozen_original_macros_and_marked_arrivals_direct_source(seed):
    source,adapted=ref_world_and_plan(seed)
    for p in range(5):
        assert source.plan_period==adapted.period==p+1
        assert source.hot_region==adapted.hot_region
        assert source.hot_service==adapted.hot_service
        np.testing.assert_allclose(source.user_counts,adapted.user_counts,rtol=0,atol=0)
        np.testing.assert_allclose(source.scale,adapted.scale,rtol=1e-14,atol=1e-14)
        np.testing.assert_allclose(source.region_scale,adapted.region_scale,rtol=1e-14,atol=1e-14)
        np.testing.assert_allclose(source.group_mark,adapted.group_mark,rtol=1e-14,atol=1e-14)
        np.testing.assert_allclose(source.rates(p*H),adapted.rates(p*H),rtol=1e-14,atol=1e-14)
        assert source.daily_factor==adapted.daily_factor
        # Independent identical RNG streams: source thinning and marked request
        # identities/times must match for same realized state, not merely mean.
        r1=np.random.default_rng(seed+9202+p)
        r2=np.random.default_rng(seed+9202+p)
        begin=p*H;end=begin+10.
        actual=source.arrivals(begin,end,r1)
        expected=adapted.arrivals(begin,end,r2)
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            assert (a.time,a.user,a.access,a.service)==(b.time,b.user,b.access,b.service)
        if p<4:source.advance();adapted.advance()


@pytest.mark.parametrize('seed',[13,14])
def test_full_336_macro_original_source_demand_and_arrival_prefix(seed):
    """Every period's actual intensity/identity and micro-sample, not just 5GS."""
    source,adapted=ref_world_and_plan(seed)
    arrival_count=0
    for p in range(336):
        assert source.plan_period==adapted.period==p+1
        assert source.hot_region==adapted.hot_region
        assert source.hot_service==adapted.hot_service
        np.testing.assert_allclose(source.region_scale,adapted.region_scale,atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(source.scale,adapted.scale,atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(source.group_mark,adapted.group_mark,atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(source.mark,adapted.mark,atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(source.rates(p*H),adapted.rates(p*H),atol=1e-14,rtol=1e-14)
        np.testing.assert_array_equal(source.user_counts,adapted.user_counts)
        assert source.daily_factor==adapted.daily_factor
        rng1=np.random.default_rng(seed*1000+p)
        rng2=np.random.default_rng(seed*1000+p)
        begin=p*H;end=begin+0.1
        arrivals_source=source.arrivals(begin,end,rng1)
        arrivals_adapter=adapted.arrivals(begin,end,rng2)
        assert [(a.time,a.user,a.access,a.service) for a in arrivals_source]==[
            (a.time,a.user,a.access,a.service) for a in arrivals_adapter]
        arrival_count+=len(arrivals_source)
        if p<335:source.advance();adapted.advance()
    assert arrival_count>100
