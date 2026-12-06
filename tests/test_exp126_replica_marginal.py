from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from edge_d._engine.edge_rl.cpu_allocation import cpu_rates
from edge_d._engine.edge_rl.physics import kkt
from edge_d.placement import decode
from edge_d.replica_marginal import (LiveCompetition, SerialPaths, competition_seconds, estimate,
                                     marginal_holding, route_flows, wire_hops)
from edge_joint.adaptive_physics import footprint
from edge_joint.lifecycle_learning import MarginalPlacementPolicy, PlannedPlacementPolicy


def fixture():
    # Direct symmetric chain-free topology. Stage 1 has zero input bits.
    directed = [(0, 1, 10.), (1, 0, 20.), (1, 2, 8.), (2, 1, 5.)]
    routes = [[(), (0,), (0,2)], [(1,), (), (2,)], [(3,1), (3,), ()]]
    seconds = np.array([[sum(1./directed[e][2] for e in route) for route in row] for row in routes])
    nodes = np.array([[4.,6,6,10], [10.,8,4,10], [5.,4,9,10]])
    stages = np.array([[2.,1.,1.,1.], [1.,0.,1.,1.], [3.,2.,1.,1.]])
    demand = np.array([[1.,0.], [.5,0.], [0.,1.]])
    world = SimpleNamespace(nodes=nodes, stages=stages, stage_service=np.array([0,0,1]),
        c=SimpleNamespace(services=[[0,1],[2]]), directed=directed, routes=routes,
        path_seconds_per_mbit=seconds,node_demand=lambda:demand)
    incidence = np.zeros((3,3,len(directed)))
    for i,j in product(range(3),repeat=2):
        incidence[i,j,list(routes[i][j])] = 1.
    world.path_incidence=incidence
    env = SimpleNamespace(w=world,K=3,N=3,spec=stages[:,2:].copy(),capacity=nodes[:,1:3].copy(),
        cost=dict(holding_weight=.08,resource_normalizer=2.,delay_weight=10.))
    return env, np.eye(3,dtype=bool), demand


def test_min_plus_matches_complete_enumeration_and_forced_routes():
    world=fixture()[0].w
    allowed=np.array([[1,0,1],[1,1,0],[0,1,1]],dtype=bool)
    cpu=world.stages[:,0,None]/world.nodes[:,0]
    wire=world.stages[:,1,None,None]*world.path_seconds_per_mbit
    for length in (1,2,3):
        a=allowed[:length]
        paths=SerialPaths(a,cpu[:length],wire[:length])
        def duration(route,source):
            return sum(cpu[j,n]+wire[j,prev,n] for j,(prev,n) in enumerate(zip((source,*route),route)))
        for source in range(3):
            best=min(duration(route,source) for route in product(*(np.flatnonzero(r) for r in a)))
            assert paths.base_seconds[source]==pytest.approx(best)
            assert duration(paths.base[source],source)==pytest.approx(best)
            for stage in range(length):
                choices,times=paths.forced(stage)
                for node in range(3):
                    index=[np.flatnonzero(r) for r in a]
                    index[stage]=[node]
                    exact=min(duration(route,source) for route in product(*index))
                    assert times[node,source]==pytest.approx(exact)
                    assert duration(choices[node,source],source)==pytest.approx(exact)


def test_move_changes_incoming_and_successor_link_visits():
    world=fixture()[0].w
    hops=wire_hops(world)
    rate=np.array([[2.,0.,0.]])
    p0=np.broadcast_to([0,2],(1,3,2))
    p1=np.broadcast_to([1,2],(1,3,2))
    _,a=route_flows(p0,rate,hops,4)
    _,b=route_flows(p1,rate,hops,4)
    np.testing.assert_array_equal(b[0,0]-a[0,0],[2,0,0,0])
    np.testing.assert_array_equal(b[0,1]-a[0,1],[-2,0,0,0])


@pytest.mark.parametrize('kind',('cpu','wired'))
def test_no_competitor_zero_extra_and_active_share_matches_allocator(kind):
    capacity=10.
    target,other=2.,6.
    reference=1.
    weights=lambda w:1/(1+w/reference) if kind=='cpu' else np.sqrt(w)
    exact=(cpu_rates([target,other],capacity,'finish_pf',reference) if kind=='cpu'
           else kkt([target,other],capacity))
    solo=np.array([[target/capacity]])
    weight=np.array([[weights(target)]])
    # An external competitor assumed present throughout this instantaneous
    # calculation. Fresh overlap is removed to isolate that test.
    arrivals=np.array([[1.]])
    fresh=arrivals[0,0]*solo[0,0]*weight[0,0]
    expected=target/exact[0]-solo[0,0]
    result=competition_seconds(arrivals,solo,weight,np.array([weights(other)-fresh]),24.)
    assert result==pytest.approx(expected)
    assert competition_seconds(np.zeros((1,1)),solo,weight,np.zeros(1),24.)==0.
    assert target/capacity + result==pytest.approx(target/exact[0])


def test_live_snapshot_is_causal_and_read_only():
    job=SimpleNamespace(remaining=8.,rate=2.)
    resource=SimpleNamespace(jobs={0:job},capacity=5.,last=1.)
    sim=SimpleNamespace(cpu=[resource],wired=[resource],now=2.,cpu_reference_work=3.,cpu_allocator='finish_pf')
    result=LiveCompetition.capture(sim,horizon=2.)
    assert result.cpu[0]==pytest.approx((6./10.)/(1.+6./3.))
    assert result.wired[0]==pytest.approx(np.sqrt(6.)*6./10.)
    assert job.remaining==8. and resource.last==1.


def test_holding_units_empty_demand_eligibility_and_finite_pressure():
    env, matrix, demand=fixture()
    holding=marginal_holding(env)
    for stage,node in zip(*np.where(~matrix)):
        with_one=matrix.copy()
        with_one[stage,node]=1
        delta=env.cost['holding_weight']*(footprint(env,with_one)-footprint(env,matrix))
        assert holding[stage,node]==pytest.approx(delta)
    assert holding[0,0]!=holding[0,1]
    out=estimate(env,matrix,np.zeros_like(demand))
    np.testing.assert_array_equal(out.reward,np.where(~matrix,-holding,0.))
    assert not out.solo_seconds.any() and not out.cpu_seconds.any() and not out.link_seconds.any()
    pressure=estimate(env,matrix,demand*10000.,LiveCompetition(np.ones(3),np.ones(4)))
    assert np.isfinite(pressure.reward).all()
    np.testing.assert_allclose(pressure.reward[pressure.eligible],(
        10*(pressure.solo_seconds+pressure.cpu_seconds+pressure.link_seconds)-pressure.holding)[pressure.eligible])
    env.capacity[0]=env.spec[0]
    assert not estimate(env,matrix,demand).eligible[:,0].any()
    unphysical=matrix.astype(float)
    unphysical[0,0]=2.
    with pytest.raises(ValueError,match='legal complete'):
        estimate(env,unphysical,demand)


def test_bonus_changes_admission_and_never_prohibits_a_negative_benefit():
    env, _, _=fixture()
    latent=np.zeros(8)
    latent[4]=-50.
    base=decode(env,latent,3,True,include_optional=False).matrix
    slot=next(zip(*np.where(~base)))
    bonus=np.zeros_like(base,dtype=float)
    bonus[slot]=100.
    np.testing.assert_array_equal(decode(env,latent,3,True).matrix,base)
    assert decode(env,latent,3,True,optional_bonus=lambda *_:bonus).matrix[slot]
    latent[4]=50.
    assert decode(env,latent,3,True,optional_bonus=lambda *_:-bonus*.01).matrix[slot]


def test_additional_coordinate_is_in_actual_score_function_without_initial_rng_shift():
    state=torch.random.get_rng_state()
    original=PlannedPlacementPolicy()
    after=torch.random.get_rng_state()
    torch.random.set_rng_state(state)
    policy=MarginalPlacementPolicy()
    assert torch.equal(after,torch.random.get_rng_state())
    features=torch.ones(3,4,39)
    mean=policy.mean_from_features(features)
    assert torch.equal(mean[:-1],original.mean_from_features(features))
    z=mean.detach()+.25
    logp=torch.distributions.Normal(mean,.5).log_prob(z).sum()
    logp.backward()
    assert policy.strength.weight.grad.abs().sum()>0. and policy.strength.bias.grad.item()!=0.
