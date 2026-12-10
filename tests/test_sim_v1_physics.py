"""V1 structural and actual event-physics unit checks; no learned policies."""
import numpy as np
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from edge_d.world import LoadAwareHeuristic
from research.SIM_V1_VALIDATION.run import (
    world, structural, deployment, INPUT_BYTES, OUTPUT_BYTES, link_type,
)


def test_contract_and_stage_messages():
    r=structural()
    assert r['status']=='passed'
    assert r['link_types']=={'ring':32,'shortcut':16,'cross':4}
    assert r['hosts_capable_of_all28']==16
    assert len(INPUT_BYTES)==len(OUTPUT_BYTES)==10


def test_equal_count_positions_and_superset():
    e=world()
    a,b,c=(deployment(e,name) for name in ('A','B','PLUS'))
    assert a.sum()==b.sum()==280 and c.sum()==336
    assert np.array_equal(a.sum(1),b.sum(1))
    assert np.all(a<=c) and np.all(b<=c)
    assert not np.array_equal(a,b)


def test_scaled_cpu_and_work_preserve_true_physical_completion():
    def result(scaled):
        e=world(scaled=scaled)
        sim=FastExactPeriodSimulator(e,deployment(e,'PLUS'),
            LoadAwareHeuristic().scheduler(np.random.default_rng(77),0.),
            1,0,False,request_timeout_seconds=1.5)
        sim.add_arrivals([Arrival(.01,0,0,0)])
        sim.run_until(1.51)
        assert sim.requests[0].finish is not None
        assert sim.verify()[0]<1e-6
        return sim.requests[0].finish
    assert abs(result(True)-result(False)) < 1e-6


def test_unmodified_topology_and_independent_fixed_wireless():
    e=world()
    assert len(e.c.links)==52 and len(e.w.directed)==104
    assert all(n[3]==300 for n in e.c.nodes)
    assert all(edge[2]=={'ring':500,'shortcut':300,'cross':200}[
        link_type(edge[0],edge[1])] for edge in e.c.links)