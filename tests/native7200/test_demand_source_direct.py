"""Direct source LongDemandWorld/LifecycleDemandWorld vs migrated FormalDemand.

Loads exact SHA-matched class AST from original GitHub P9 files, with a frozen
fake world supplying only initial network/user metadata. Does not import or
execute unrelated legacy physical simulator. Compares real marked arrivals.
"""
from __future__ import annotations
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import ast,hashlib,json,subprocess,sys
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
ROOT=PROJECT
HERE=FIXTURES
from edge_joint.native7200.formal_userplan import make_plan, REGIONS
from edge_joint.native7200.formal_demand import FormalDemand, H, DAY, PREF, LONG

from edge_joint.native7200.validation.reference_demand import SOURCE, ref_world_and_plan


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
        assert r1.bit_generator.state==r2.bit_generator.state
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
        assert rng1.bit_generator.state==rng2.bit_generator.state
        assert [(a.time,a.user,a.access,a.service) for a in arrivals_source]==[
            (a.time,a.user,a.access,a.service) for a in arrivals_adapter]
        arrival_count+=len(arrivals_source)
        if p<335:source.advance();adapted.advance()
    assert arrival_count>100
