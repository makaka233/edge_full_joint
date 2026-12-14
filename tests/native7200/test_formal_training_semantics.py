"""Deterministic engineering parity checks for EXP112/P7/P8 wiring.

These are unit tests of semantic contracts. Artificial rewards below are
TEST FIXTURES and must not be presented as physical training outcomes.
"""
from __future__ import annotations
import math
import numpy as np
import pytest
import torch
from simulation.demand import make_plan
from simulation.demand import FormalDemand
from simulation.topology import placement_features, timing_observation
from agents.timing.policy import StrictP8
from agents.scheduling.policy import StrictS
from agents.deployment.policy import decode_scores_original
from simulation.environment import Runner
from simulation.reward import legal

@pytest.fixture(scope='module')
def two_plans():
    return make_plan(13),make_plan(14)


def test_evolving_decisions_use_no_latent_rates_or_future_requests():
    from simulation.demand import EvolvingDemand, H
    from simulation.native.inputs import TRAINING
    from training.trainer import create_rows
    a,b = EvolvingDemand(41),EvolvingDemand(42)
    empty = np.zeros((28,32),bool)
    feature = placement_features(empty,a)
    torch.testing.assert_close(feature, placement_features(empty,b))
    # D and T cannot see the pre-generated current cohort before advance().
    rows = create_rows(a,None,0,0)
    assert len(rows) == a.counts.sum()
    torch.testing.assert_close(feature, placement_features(empty,a))
    layout = decode_scores_original(np.zeros((28,32)))
    r = Runner()
    try:
        def obs(d):
            return timing_observation(r,layout,layout,d,None,None,1,1)
        np.testing.assert_array_equal(obs(a),obs(b))
    finally:
        r.close()
    a.advance()
    assert not torch.equal(feature,placement_features(empty,a))
    assert a.clock == H
    from agents.scheduling.policy import SWithoutPrior
    assert not TRAINING['evolving_resource_q_prior']
    s = SWithoutPrior(13)
    x = torch.rand(4,32,24)
    x[...,7] = 1
    with torch.no_grad():
        torch.testing.assert_close(s.team_q(x),s.online(x))
        torch.testing.assert_close(s.team_q(x,target=True),s.target(x))

def test_original_user_plan_is_deterministic_has_full_182_gs_and_64bit_uid(two_plans):
    a,b=two_plans
    assert a.identity=='b5596bed5b04a160f74fc1c1d20ce0cfb4acfe207e6ddd19bf7ddd4112c5ad18'
    assert a.identity!=b.identity
    for z in (a,b):
        assert len(z.active)==182
        assert len(z.active[0])==3500
        assert all(2500<=len(t)<=4500 for t in z.active)
        assert max(z.uid)>2**31
        assert len(z.summary(1))==20
        assert all(np.isfinite(z.summary(i)).all() for i in [1,8,32,168])
        for i in range(1,182):
            assert len(z.active[i])-len(z.active[i-1])==z.joins[i]-z.leaves[i]

def test_exp112_stable_source_plan_keeps_population_fixed():
    stable=make_plan(13,'stable')
    assert all(len(a)==3500 for a in stable.active)

def test_formal_demand_is_seed_deterministic_and_user_provenance(two_plans):
    p=two_plans[0]
    a,b=FormalDemand(p,13),FormalDemand(p,13)
    ra=np.random.default_rng(5171); rb=np.random.default_rng(5171)
    for k in range(3):
        assert a.period==k+1
        x=a.arrivals(k*7200,k*7200+5,ra)
        y=b.arrivals(k*7200,k*7200+5,rb)
        assert x==y
        active=set(p.active[k])
        ids=set(p.uid[j] for j in active)
        assert all(r.user in ids for r in x)
        assert all(r.access==p.access[p.uid.index(r.user)] for r in x)
        assert np.array_equal(a.plan.summary(k+1),b.plan.summary(k+1))
        a.advance();b.advance()

def test_observations_keep_all_source_dimensions(two_plans):
    d=FormalDemand(two_plans[0],13)
    layout=decode_scores_original(np.random.default_rng(1).normal(size=(28,32)))
    features=placement_features(layout,d)
    assert features.shape==(28,32,39)
    assert torch.isfinite(features).all()
    r=Runner('A')
    try:
        r.set_layout(layout)
        obs=timing_observation(r,layout,layout,d,None,None,1,1)
        assert obs.shape==(74,)
        assert np.isfinite(obs).all()
        assert np.array_equal(obs[-21:-1], d.plan.summary(1))
    finally:r.close()

def test_d_decoder_is_coverage_ram_ssd_only():
    x=decode_scores_original(np.random.default_rng(13).normal(size=(28,32)))
    assert legal(x)
    assert x.shape==(28,32)
    assert x.any(axis=1).all()


def test_competition_sums_match_capacity_and_change_only_with_peers():
    from agents.deployment.policy import CompetitionMatrix39
    from comparison.physical import _pressure_cases
    from simulation.topology import CPU, WORK, STAGE_SERVICE
    from simulation.demand import EvolvingDemand, H
    demand = EvolvingDemand(8101)
    demand.read(0,H)
    demand.advance()
    cases = list(_pressure_cases(8101,None))
    x,y = [m for key,m in cases[:2]]
    assert legal(x) and legal(y)
    a,b = placement_features(x,demand),placement_features(y,demand)
    net = CompetitionMatrix39(StrictP8(13).d)
    other,pressure,_ = net.messages(a)
    work = demand.history[-1].sum(0)[STAGE_SERVICE]*WORK/H
    claim = (x.T*(work/(x@CPU))).T
    np.testing.assert_allclose((x@CPU)[:,None]-x*CPU,other.numpy(),atol=1e-5)
    np.testing.assert_allclose(claim.sum(0)-claim,pressure.numpy(),atol=1e-6)
    assert claim.sum(0)@CPU==pytest.approx(work.sum())
    same = (a==b).all(-1)&(a[...,11]==0)
    local = CompetitionMatrix39(StrictP8(13).d,peers=False)
    assert sum(p.numel() for p in net.parameters())==sum(p.numel() for p in local.parameters())
    assert torch.equal(local.context(a)[same],local.context(b)[same])
    assert (pressure[same]-net.messages(b)[1][same]).abs().max()>.01
    torch.testing.assert_close(net.context(torch.stack([a,b]))[0],net.context(a))


def test_competition_is_action_compatible_and_reachable_from_policy_gradient():
    from agents.deployment.policy import CompetitionMatrix39
    from simulation.demand import EvolvingDemand, H
    base = StrictP8(14)
    demand = EvolvingDemand(8102)
    blank = placement_features(np.zeros((28,32),bool),demand)
    demand.read(0,H)
    demand.advance()
    old = decode_scores_original(base.d(blank).detach().numpy())
    f = placement_features(old,demand)
    net = CompetitionMatrix39(base.d)
    assert torch.equal(net(blank),base.d(blank))
    assert torch.equal(net(f),base.d(f))
    noise = torch.randn(896,generator=torch.Generator().manual_seed(14))
    draw = (net(f)+base.sigma*noise).detach()
    np.testing.assert_array_equal(decode_scores_original(draw.numpy()),base.propose(f,1))
    # Two score-function steps with a unit test advantage; no training data.
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    for _ in range(2):
        opt.zero_grad()
        mu = net(f)
        draw = mu.detach()+base.sigma*noise
        loss = -torch.distributions.Normal(mu,base.sigma).log_prob(draw).mean()
        loss.backward()
        for module in [net.score,net.gate,net.encode,net.pressure]:
            assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        opt.step()
    for module in [net.score,net.gate,net.encode,net.pressure]:
        assert sum(p.grad.abs().sum() for p in module.parameters())>0
    assert legal(decode_scores_original(net(f).detach().numpy()))

@pytest.mark.parametrize("installs", [(), (1,), (1, 8)])
def test_first_d_block_with_trainer_delayed_settlement(installs):
    # Clock fixture only. Like trainer.training, settle p-1 before finish_period(p).
    agent = StrictP8(13)
    f = torch.zeros((28,32,39))
    with torch.no_grad():
        old = decode_scores_original(agent.d(f).numpy())
    obs = np.zeros(74,np.float32)
    actions = ['BOOTSTRAP']
    agent.finish_period(0)
    for p in range(1,10):
        candidate = agent.propose(f,p)
        action = 'REDEPLOY' if p in installs else 'KEEP'
        actions.append(action)
        agent.observe_decision(p,action,obs,candidate,old)
        if p in installs:
            assert not np.array_equal(candidate,old)
            old = candidate
        agent.settle(p-1,actions[p-1],-1.)
        report = agent.finish_period(p)
        if p<9:
            assert not report['D_updates'] and not agent.d_updates
    assert agent.d_updates==int(bool(installs))
    assert report['D_updates'][0]['used']==len(installs)
    if installs:
        expected = [sum(agent.gamma**j for j in range(9-p)) for p in installs]
        assert agent.d_baseline==pytest.approx(-np.mean(expected))
    else:
        assert agent.d_baseline is None


def test_p8_original_32gs_warmup_8gs_credit_and_no_keep_credit():
    # Fictitious unit-only rewards; no fake physical performance claimed.
    m=StrictP8(13)
    m.settle(0,'BOOTSTRAP',-4.)
    m.finish_period(0)
    assert m.d_updates==0 and m.t_updates==0
    old=np.zeros((28,32),dtype=bool)
    features=torch.zeros((28,32,39),dtype=torch.float32)
    zero=np.zeros((74,),dtype=np.float32)
    for p in range(1,40):
        x=m.propose(features,p)
        action='REDEPLOY' if p%8==0 else 'KEEP'
        m.observe_decision(p,action,zero,x,old)
        m.settle(p,action,-4.-p/100.)
        m.finish_period(p)
        if p<8:assert m.d_updates==0
        if p<39:assert m.t_updates==0
    assert m.d_updates==4
    assert m.t_updates==1
    assert m.d_proposals==39
    assert m.keep_count==35
    assert m.redeploy_count==4
    assert len(m.t_replay)>=32

def test_p7_packed_replay_exact_no_data_loss(tmp_path):
    s=StrictS(13)
    rng=np.random.default_rng(42)
    for i in range(65):
        observation=rng.normal(size=(32,24)).astype('float32')
        next_observation=rng.normal(size=(32,24)).astype('float32')
        mask=np.ones((32,),bool)
        s.data.append(dict(obs=observation,next_obs=next_observation,
            mask=mask,next_mask=mask.copy(),action=i%32,
            reward=float(np.float32(-float(i)/17)),terminal=bool(i%7==0),stage=i%28,
            owner=i,policy_version=i//10,dispatch_period=i//30,
            timed_out=bool(i%13==0)))
    s.position=65
    path=tmp_path/'replay.pt'
    torch.save(s,path)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert len(saved.data)==65 and saved.position==65
    for a,b in zip(s.data,saved.data):
        assert a.keys()==b.keys()
        for key in a:
            if isinstance(a[key],np.ndarray):assert np.array_equal(a[key],b[key])
            else:assert a[key]==b[key]
    assert torch.equal(s.online.encoder[0].weight,saved.online.encoder[0].weight)

def test_native_s24_actions_match_original_dueling_plus_resource_q_prior():
    """No artificial Q prior optimization: parity with original P7 team_q."""
    rng=np.random.default_rng(20261211)
    s=StrictS(13)
    r=Runner('A')
    try:
        r.set_native_s24(s.online,epsilon=0,seed=1301,resource_q_prior=True)
        differing_prior_vs_network=0
        for _ in range(150):
            obs=rng.uniform(0,.15,(32,24)).astype('float32')
            obs[:,0]=rng.uniform(.3,1.1,32)
            obs[:,8]=rng.uniform(.2,1.2,32)
            obs[:,5]=rng.uniform(0,.12,32)
            obs[:,16:19]=rng.uniform(0,.6,(32,3))
            mask=rng.random(32)<.55
            if not mask.any():mask[0]=True
            obs[:,7]=mask.astype('float32')
            tx=torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                expected=int(s.team_q(tx)[0].masked_fill(~torch.as_tensor(mask),-1e9).argmax())
                without=int(s.online(tx)[0].masked_fill(~torch.as_tensor(mask),-1e9).argmax())
            got=r.native_choose24(obs,mask)
            assert got==expected,(got,expected)
            differing_prior_vs_network+=int(expected!=without)
        assert differing_prior_vs_network>0, 'Prior feature must actually influence actions'
    finally:r.close()

def test_p8_true_168gs_terminal_in_replay_without_physical_queue_reset():
    # Synthetic credit solely to test the source terminal/bootstrapping mask.
    m=StrictP8(6)
    obs=tuple([0.]*74)
    m.executions[167]=(obs,0)
    m.rewards[167]=-3.75
    newly=m._admit_t(167)
    assert newly==[167]
    assert len(m.t_replay)==1
    (_,action,reward,next_obs,done)=m.t_replay[-1]
    assert action==0 and reward==-3.75 and done
    assert next_obs==obs


def test_native_s24_resource_prior_toggle_matches_source_without_physical_events():
    """Both scalar and BLAS builds must honor the same existing prior flag."""
    s=StrictS(13)
    rng=np.random.default_rng(20261211)
    runner=Runner('A')
    changed=0
    try:
        for _ in range(32):
            obs=rng.uniform(0,.15,(32,24)).astype('float32')
            obs[:,0]=rng.uniform(.3,1.1,32)
            obs[:,8]=rng.uniform(.2,1.2,32)
            obs[:,5]=rng.uniform(0,.12,32)
            obs[:,16:19]=rng.uniform(0,.6,(32,3))
            mask=rng.random(32)<.55
            if not mask.any():mask[0]=True
            obs[:,7]=mask.astype('float32')
            tensor=torch.from_numpy(obs).unsqueeze(0)
            actions=[]
            for enabled in (False,True):
                runner.set_native_s24(s.online,epsilon=0,seed=1301,resource_q_prior=enabled)
                with torch.no_grad():
                    q=s.team_q(tensor) if enabled else s.online(tensor)
                    expected=int(q[0].masked_fill(~torch.as_tensor(mask),-1e9).argmax())
                actual=runner.native_choose24(obs,mask)
                assert actual==expected,(enabled,actual,expected)
                actions.append(actual)
            changed+=int(actions[0]!=actions[1])
        assert changed>0
        assert runner.time==0 and runner.active()==0
    finally:
        runner.close()


def test_source_p6_s_epsilon_contract():
    from training.trainer import original_p6_s_epsilon
    assert original_p6_s_epsilon(0)==.25
    assert math.isclose(original_p6_s_epsilon(2520),.15)
    assert math.isclose(original_p6_s_epsilon(5040),.05)
    assert original_p6_s_epsilon(100000)==.05


def test_long_demand_source_regime_has_no_second_within_gs_daily_sine(two_plans):
    # Source: LongDemandWorld._reveal_long -> DynamicWorld.reveal with
    # regime=True (amplitude=0), then DynamicWorld.rates/expected_counts.
    from simulation.demand import REGIONS, H
    for seed, plan in zip((13,14),two_plans):
        demand=FormalDemand(plan,seed)
        for p in (0,1,2):
            begin,end=p*H,(p+1)*H
            source_rate=(demand.user_counts*demand.user_rate*demand.scale*
                         demand.region_scale[REGIONS])
            assert np.array_equal(demand.rates(begin),source_rate)
            assert np.array_equal(demand.rates(begin+3000),source_rate)
            assert np.allclose(demand.expected_counts(begin,end),source_rate*H,rtol=0,atol=1e-9)
            assert np.allclose(demand.node_demand(begin,end).sum(),source_rate.sum(),rtol=0,atol=1e-10)
            demand.advance()


def test_regime_demand_first_requests_match_source_dynamicworld_thinning(two_plans):
    # Independent transcription of the original DynamicWorld.arrivals source
    # with the LifecycleDemandWorld 64-bit UID conversion.
    from simulation.demand import REGIONS
    for seed, plan in zip((13,14),two_plans):
        demand=FormalDemand(plan,seed)
        rng_source=np.random.default_rng(seed+9202)
        rng_port=np.random.default_rng(seed+9202)
        upper=float((demand.user_counts*demand.user_rate*demand.scale*
                     demand.region_scale[REGIONS]).sum())
        t=0.; oracle=[]
        while True:
            t+=rng_source.exponential(1/upper)
            if t>=10.:break
            rates=demand.rates(t)
            if rng_source.random()*upper>=rates.sum():continue
            n=int(rng_source.choice(32,p=rates/rates.sum()))
            u=int(rng_source.choice(demand.users_by_access[n]))
            j=int(rng_source.choice(10,p=demand.group_mark[n,demand.plan.group[u]]))
            oracle.append((float(t),demand.plan.uid[u],n,j))
        observed=demand.arrivals(0.,10.,rng_port)
        assert len(observed)==len(oracle)>0
        assert [(r.time,r.user,r.access,r.service) for r in observed]==oracle


def test_decision_features_use_only_ended_history():
    from comparison.physical import _decision_input, H
    from agents.deployment.policy import CompetitionMatrix39
    from simulation.demand import EvolvingDemand
    model = CompetitionMatrix39(StrictP8(13).d)
    dem,f = _decision_input(8301,{13:{'local':model}})
    assert dem.clock==H
    old = decode_scores_original(model.base(placement_features(
        np.zeros((28,32),bool),EvolvingDemand(8301))).detach().numpy())
    dem.read(H,H+10)
    assert torch.equal(f[13],placement_features(old,dem))
    assert torch.equal(model(f[13]),model.base(f[13]))
