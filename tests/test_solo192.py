"""Compare the opt-in Solo build against the unchanged REBUILD192 engine."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from simulation import world192 as baseline
from simulation.catalog192 import AP, B, M, draw, provision
from training.management192 import config
from training.speed192 import build, equal, independent, replay


# Compile as a separate executable in the speed_native results directory.
PROBE = r"""
#undef Processor
#include <cstring>
#include <iostream>
#include <random>
using namespace e192;

static void require(bool ok) {
    if (!ok) throw std::logic_error("processor mismatch");
}
static void same(double a, double b) {
    require(!std::memcmp(&a, &b, sizeof(a)));
}
struct Pair {
    Processor base;
    Solo solo;
    void verify() const {
        require(base.size()==solo.size());
        same(base.next(),solo.next());
        same(base.rate(),solo.rate());
        same(base.remaining(),solo.remaining());
    }
    void advance(double t) {base.advance(t);solo.advance(t);verify();}
    void set(double t, double v) {base.set(t,v);solo.set(t,v);verify();}
    void add(double t, int i, double w) {
        base.push(t,i,i%8,w);solo.push(t,i,i%8,w);verify();
    }
    Done pop() {
        Done a=base.pop(), b=solo.pop();
        require(a.id==b.id);
        same(a.time,b.time); same(a.contested,b.contested); same(a.cross,b.cross);
        same(a.work,b.work); same(a.exclusive,b.exclusive);
        verify();
        return a;
    }
};
int main() {
    const double t=28.*86400.;
    Pair p;
    p.set(t,1.e10);
    p.add(t,0,1.);
    require(p.base.next()==t);
    require(p.pop().exclusive>0.); // sub-ULP elapsed service
    p.set(t,1.);
    p.add(t,1,4.);
    auto copy=p;
    copy.advance(t+1.);
    copy.set(t+2.,2.);
    require(copy.pop().time==t+3.);
    require(p.pop().time==t+4.);
    bool rejected=false;
    try {p.solo.advance(t+3.);} catch (const std::logic_error&) {rejected=true;}
    require(rejected);
    p.add(t+4.,2,2.);
    p.add(t+6.,3,1.); // arrival at a pending completion
    require(p.pop().time==t+6.);
    p.set(t+7.,0.);
    require(p.pop().time==t+7.);
    p.add(t+7.,4,1.);
    p.add(t+8.,5,0.);
    require(p.pop().id==5);
    p.set(t+9.,2.);
    require(p.pop().time==t+9.5);
    std::mt19937_64 g(192095);
    double a=t+10.;
    for(int j=0;j<10000;++j) {
        a+=double(g()%1024)/1024.;
        while(p.base.next()<=a) p.pop();
        if(j%17==0) p.advance(a);
        if(j%13==0) p.set(a, .3+double(g()%8));
        p.add(a,j,double(1+g()%2000)/2000.);
    }
    while(p.base.size()) p.pop();
    std::cout<<"10000 randomized calls and exact endpoints passed\n";
}
"""


def test_clock_and_queue_edges():
    subprocess.run([str(build(PROBE))], check=True, timeout=30)


@pytest.fixture(scope='module')
def alternate():
    before = Path(baseline.load()._name)
    module = independent()
    assert Path(module.load()._name).parent.parent.name == 'speed_native'
    assert before == Path(baseline.load()._name)
    assert before.parent.name == 'native'
    return module


def congested():
    estate = provision(draw('audit', 192096))
    x = np.zeros((M, estate.n), np.uint8)
    # At least one copy per stage with a single image on each host.
    assert estate.n >= M
    x[np.arange(M), np.arange(M)] = 1
    frames = 4
    cdf = np.full((frames, AP*B), 2.)
    cdf[-1] = 0.
    caps = np.tile(estate.rates, (frames, 1))
    # Only telemetry arrives. Its first stage creates a deterministic
    # backlog. Change rate partway through and drain at the terminal rate.
    caps[:, 0] = estate.work[0, 0]*np.array([.3, .5, 2., 6.])
    return estate, (cdf, caps), x


def test_congestion_activation_and_boundaries(alternate):
    estate, external, x = congested()
    kwargs = dict(management=config(estate, 100.), count=1)
    actions = np.stack([x]*4)
    a, _, row = replay(baseline, estate, external, actions, **kwargs)
    b, _, alt_row = replay(alternate, estate, external, actions, **kwargs)
    equal(b, a)
    assert row == alt_row
    assert a['pins'][0, 0, 0] and a['residual'][0, 0, 1] > 0
    assert row['pulls'] == M and row['startup'] > 0
    assert row['backlog'] > 100 and row['contested'][0] > 0
    assert not b['pins'][-1].any() and not b['residual'][-1].any()
    # A branch inherits the in-flight jobs, then the first stage moves to
    # a different host. The pinned original remains valid for old work.
    moved = x.copy()
    moved[0, 0], moved[0, -1] = 0, 1
    results = []
    for lib in (baseline, alternate):
        with lib.World(estate, 4, tape=external, management=kwargs['management']) as w:
            w.advance(x, 1)
            with w.branch() as branch:
                branch.advance(moved, 3)
                results.append(dict(frames=branch.out, hist=branch.hist, pairs=branch.pairs_sum,
                                    resources=branch.resources_sum, exposure=branch.exposure,
                                    history=branch.history, pulls=branch.pulls))
            w.advance(x, 3)
            equal(dict(frames=w.out, hist=w.hist), dict(frames=a['frames'], hist=a['hist']))
    equal(results[0], results[1])


def test_seeded_multi_service_dynamic_dispatch(alternate):
    estate = provision(draw('audit', 192097))
    rng = np.random.default_rng(192097)
    resources = estate.n+estate.edges+AP
    caps = estate.rates * rng.uniform(.65, .95, (3, resources))
    cdf = np.cumsum(rng.uniform(.001, .012, (3, AP*B)), axis=1)
    x = np.zeros((M, estate.n), np.uint8)
    assert estate.n >= M+2
    x[np.arange(M), np.arange(M)] = 1
    x[0, -1] = x[1, -2] = 1
    actions = np.stack([x]*3)
    kwargs = dict(neural=rng.standard_normal(64), count=1, management=config(estate, 100.))
    a, _, row = replay(baseline, estate, (cdf, caps), actions, **kwargs)
    b, _, alt_row = replay(alternate, estate, (cdf, caps), actions, **kwargs)
    equal(a, b)
    assert row == alt_row and row['free'] > 0 and all(row['cpu_wire_radio'])
