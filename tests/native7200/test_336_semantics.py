"""Independent numerical oracles and 336-GS continuity contracts.

Synthetic tensors/rewards used exclusively as tests; no physical training
performance may be inferred. Source formulas: P7 SchedulingAgent.update
and P8 OnlineDTCredit._update_t/_update_d_block @ Git commit 733dbbc7.
"""
from __future__ import annotations
from copy import deepcopy
import math
import numpy as np
import torch
from torch.nn import functional as F

from simulation.demand import make_plan
from simulation.demand import FormalDemand, H
from agents.scheduling.policy import StrictS
from agents.timing.policy import StrictP8, DSample


def _source_q(net, inputs):
    # Independent transcription of source P7 resource-advantage algebra.
    available=inputs[...,7] > .5
    cpu_rate=inputs[...,0]*20
    stage_work=inputs[...,8]*2
    service=stage_work/cpu_rate.clamp_min(torch.finfo(inputs.dtype).eps)
    cpu_queued,cpu_inflight,route_queued=torch.expm1(inputs[...,16:19]).unbind(-1)
    cost=service+cpu_queued+cpu_inflight+route_queued+inputs[...,5]
    proxy=torch.log1p(cost)
    center=(proxy*available).sum(-1,keepdim=True)/available.sum(-1,keepdim=True).clamp_min(1)
    return net(inputs)+(center-proxy).masked_fill(~available,0)


def _assert_model_equal(a,b,atol=2.e-7):
    for (name,x),(other,y) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other
        assert torch.allclose(x,y,rtol=0,atol=atol),(name,float((x-y).abs().max()))


def test_336_extended_user_plan_is_an_exact_182_period_prefix():
    """Long horizon changes plan SHA, never the first 182 memberships or UID."""
    for seed in (13,14):
        original=make_plan(seed,training_steps=168)
        continuous=make_plan(seed,training_steps=336)
        assert (original.horizon,continuous.horizon)==(182,350)
        assert original.identity!=continuous.identity
        assert original.uid==continuous.uid[:len(original.uid)]
        assert np.array_equal(original.access,continuous.access[:len(original.access)])
        assert np.array_equal(original.group,continuous.group[:len(original.group)])
        assert np.array_equal(original.counts,continuous.counts[:182])
        assert original.joins==continuous.joins[:182]
        assert original.leaves==continuous.leaves[:182]
        for p in range(182):
            assert np.array_equal(original.active[p],continuous.active[p]),(seed,p)
        for p in range(1,177):
            assert np.array_equal(original.summary(p),continuous.summary(p))
        for p in (168,169,335,336):
            assert len(continuous.summary(p))==20
            assert np.isfinite(continuous.summary(p)).all()


def test_source_long_demand_macros_have_identical_prefix_under_336_extension():
    for seed in (13,14):
        old=FormalDemand(make_plan(seed,training_steps=168),seed)
        new=FormalDemand(make_plan(seed,training_steps=336),seed)
        for p in range(168):
            assert old.period==new.period==p+1
            assert np.array_equal(old.user_counts,new.user_counts)
            assert np.array_equal(old.rates(p*H),new.rates(p*H))
            assert np.array_equal(old.mark,new.mark)
            assert np.array_equal(old.group_mark,new.group_mark)
            assert old.hot_region==new.hot_region and old.hot_service==new.hot_service
            assert old.macro_time==new.macro_time
            assert old.daily_factor==new.daily_factor
            if p<167:
                old.advance();new.advance()
        new.advance()
        assert new.period==169


def test_source_p7_ddqn_single_gradient_and_target_polyak_numerical_parity():
    rng=np.random.default_rng(711)
    learner=StrictS(13)
    oracle=deepcopy(learner)
    rows=[]
    for k in range(96):
        obs=rng.uniform(.01,.2,size=(32,24)).astype(np.float32)
        next_obs=rng.uniform(.01,.2,size=(32,24)).astype(np.float32)
        mask=rng.random(32)>.30
        nm=rng.random(32)>.30
        if not mask.any():mask[0]=True
        if not nm.any():nm[0]=True
        obs[:,7]=mask.astype(np.float32)
        next_obs[:,7]=nm.astype(np.float32)
        a=int(rng.choice(np.flatnonzero(mask)))
        rows.append(dict(obs=obs,next_obs=next_obs,mask=mask,next_mask=nm,
            action=a,reward=float(np.float32(rng.normal(-.5,.4))),terminal=(k%7==0),
            stage=k%28,owner=k,policy_version=0,dispatch_period=0,
            timed_out=False))
    class PhysicalFixture:
        time=7200.
        def stage_counters(self):return dict(observed=96,terminal=sum(r['terminal'] for r in rows),timed_out=0)
        def drain_samples24(self):return rows,dict(pending_stages=0)
    got=learner.advance_macro(PhysicalFixture(),0)
    oracle.data=list(rows)
    choices=oracle.rng.integers(len(rows),size=64)
    batch=[rows[int(i)] for i in choices]
    x=torch.as_tensor(np.stack([r['obs'] for r in batch]))
    nx=torch.as_tensor(np.stack([r['next_obs'] for r in batch]))
    a=torch.tensor([r['action'] for r in batch],dtype=torch.long)
    rew=torch.tensor([r['reward'] for r in batch])
    nm=torch.as_tensor(np.stack([r['next_mask'] for r in batch]),dtype=torch.bool)
    done=torch.tensor([r['terminal'] for r in batch],dtype=torch.bool)
    with torch.no_grad():
        greedy=_source_q(oracle.online,nx).masked_fill(~nm,-1.e9).argmax(-1)
        next_value=_source_q(oracle.target,nx).gather(1,greedy[:,None]).squeeze(1)
        expected=rew+.99*(~done).float()*next_value
    q=_source_q(oracle.online,x).gather(1,a[:,None]).squeeze(1)
    loss=F.smooth_l1_loss(q,expected)
    oracle.optimizer.zero_grad();loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(oracle.online.parameters(),10.,error_if_nonfinite=True)
    oracle.optimizer.step()
    with torch.no_grad():
        for target,online in zip(oracle.target.parameters(),oracle.online.parameters()):target.lerp_(online,.01)
    assert got['S_updates']==1
    assert abs(learner.macro_receipts[-1]['S_updates']-1)==0
    _assert_model_equal(learner.online,oracle.online)
    _assert_model_equal(learner.target,oracle.target)
    assert learner.version==1 and learner.updates==1
    assert torch.isfinite(norm)


def test_source_p8_t_single_ddqn_gradient_numerical_parity():
    rng=np.random.default_rng(456)
    live=StrictP8(13)
    for k in range(40):
        obs=tuple(rng.uniform(-.8,.8,74).astype(np.float32).tolist())
        nxt=tuple(rng.uniform(-.8,.8,74).astype(np.float32).tolist())
        live.t_replay.append((obs,k%2,float(np.float32(-2-.01*k)),nxt,k%17==0))
    reference=deepcopy(live)
    report=live._update_t()
    picked=reference.np_rng.integers(len(reference.t_replay),size=reference.t_batch)
    batch=[reference.t_replay[int(i)] for i in picked]
    x=torch.as_tensor(np.array([v[0] for v in batch]),dtype=torch.float32)
    nx=torch.as_tensor(np.array([v[3] for v in batch]),dtype=torch.float32)
    a=torch.as_tensor([v[1] for v in batch],dtype=torch.long)
    reward=torch.as_tensor([v[2] for v in batch],dtype=torch.float32)
    terminal=torch.as_tensor([v[4] for v in batch],dtype=torch.bool)
    with torch.no_grad():
        online_next=reference.t(nx)
        greedy=online_next.argmax(dim=1)
        target_next=reference.t_target(nx).gather(1,greedy[:,None]).squeeze(1)
        target=reward+reference.gamma*(~terminal).to(reward.dtype)*target_next
    q=reference.t(x).gather(1,a[:,None]).squeeze(1)
    loss=F.smooth_l1_loss(q,target)
    reference.topt.zero_grad();loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.t.parameters(),5.,error_if_nonfinite=True)
    reference.topt.step()
    _assert_model_equal(live.t,reference.t)
    _assert_model_equal(live.t_target,reference.t_target)
    assert live.t_updates==1 and report is not None
    assert abs(report['loss']-float(loss.detach()))<1e-7


def test_source_p8_d_executed_proposals_policy_gradient_numerical_parity():
    rng=np.random.default_rng(132)
    live=StrictP8(13)
    # 8 physical periods, only two real REDEPLOY samples, no KEEP credit.
    for p in range(1,9):
        live.rewards[p]=-3.2-0.13*p
        if p not in (2,6):continue
        features=torch.as_tensor(rng.uniform(-.2,.2,(28,32,39)).astype(np.float32))
        with torch.no_grad():
            mean=live.d(features)
            latent=mean+live.sigma*torch.randn(mean.shape,generator=live.torch_rng)
            logb=float(torch.distributions.Normal(mean,live.sigma).log_prob(latent).sum())
        live.proposals[p]=DSample(p,features,latent,logb,'fixture')
    reference=deepcopy(live)
    report=live._update_d_block(0,8)
    start,end=1,9
    losses=[];returns=[]
    for p in range(start,end):
        sample=reference.proposals.pop(p,None)
        if sample is None:continue
        reward=sum(reference.gamma**(j-p)*reference.rewards[j] for j in range(p,end))
        returns.append(reward)
        mean=reference.d(sample.features).flatten()
        logp=torch.distributions.Normal(mean,reference.sigma).log_prob(sample.latent).sum()
        ratio=float(logp.detach()-sample.behavior_log_probability)
        assert abs(ratio)<12
        losses.append(-math.exp(ratio)*reward*(logp/mean.numel()))
    loss=torch.stack(losses).mean()
    reference.dopt.zero_grad();loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.d.parameters(),5.,error_if_nonfinite=True)
    reference.dopt.step()
    reference.d_baseline=float(np.mean(returns))
    _assert_model_equal(live.d,reference.d)
    assert live.d_last_closed_block==0 and live.d_updates==1
    assert report['used']==2
    assert np.isclose(live.d_baseline,reference.d_baseline)
    assert abs(report['loss']-float(loss.detach()))<1.e-7


def test_p8_t_168_boundary_is_true_terminal_without_d_clock_reset():
    m=StrictP8(13)
    zero=tuple([0.]*74)
    m.executions[167]=(zero,0)
    m.executions[168]=(zero,1)
    m.rewards[167]=-3.0
    m.rewards[168]=-3.1
    m.successors[168]=zero
    admitted=m._admit_t(168)
    assert admitted==[167,168]
    ends=[x[-1] for x in m.t_replay]
    assert ends==[True,False]
    # Source D credit is based on continuous 8-GS blocks beginning GS1;
    # it does NOT reset after the T episode terminal GS167.
    m.rewards.update({p:-3.0 for p in range(0,169)})
    for p in range(169):
        m.finish_period(p)
    assert m.last_physical_period==168
    assert m.d_last_closed_block==20  # block 20 = physical GS161..168
    assert m.d_updates==0  # test supplied no executed D candidates


def test_slow_stages_complete_with_only_elapsed_stage_time():
    from simulation.environment import Runner
    from agents.deployment.policy import decode_scores_original
    r=Runner('A')
    try:
        r.set_layout(decode_scores_original(np.full((28,32),-10.)))
        r.set_native_s24(StrictS(13).online,seed=13)
        r.arrivals([dict(arrival=.0002*i,id=i,user=i,access=i%32,service=i%10)
                    for i in range(300)])
        r.advance(2.)
        assert r.macro(0)['pending']>0 and r.macro(0)['mean_completed_s'] is None
        r.advance(120.)
        samples,info=r.drain_samples24()
        assert not any(s['timed_out'] for s in samples)
        assert info['pending_stages']==0 and sum(s['terminal'] for s in samples)==300
        assert all(s['reward']<=0 for s in samples)
        assert min(s['reward'] for s in samples)<-1.5
        assert r.macro(0)['completed']==300 and r.macro(0)['timed_out']==0
        assert -sum(s['reward'] for s in samples)<=r.macro_detail(0)[2]+1e-5
    finally:
        r.close()


def test_native_bad_legal_layout_cross_gs_completion_and_full_state_restore(tmp_path):
    """Complete late requests after a real boundary and an actual deployment change."""
    from simulation.environment import Runner
    from agents.deployment.policy import decode_scores_original
    from simulation.reward import legal
    minimal=decode_scores_original(np.full((28,32),-10,dtype=float))
    alternative=decode_scores_original(np.random.default_rng(44).normal(0,.5,(28,32)))
    assert legal(minimal) and legal(alternative)
    assert int(minimal.sum())==28
    r=Runner('A')
    try:
        r.set_layout(minimal)
        rows=[dict(arrival=7199.88+0.0002*i,id=i,user=i,
                   access=i%32,service=i%10) for i in range(120)]
        r.arrivals(rows)
        r.advance(7200.)
        before=r.macro(0)
        assert before['arrived']==120
        assert before['pending']==120
        assert before['timed_out']==0 and before['completed']==0
        assert r.active()==120
        assert r.verify()['code']==0
        physical=tmp_path/'boundary.bin'
        r.save_physical(physical)
        sibling=Runner('A')
        try:
            sibling.set_layout(minimal)
            sibling.arrivals(rows)
            sibling.advance(7200.)
            assert sibling.verify()['code']==0
            canonical=tmp_path/'boundary_independent.bin'
            sibling.save_physical(canonical)
            # A canonical physical checkpoint cannot depend on unused C++
            # structure-padding bytes or separate allocator lifetimes.
            import hashlib
            assert hashlib.sha256(physical.read_bytes()).digest()==hashlib.sha256(canonical.read_bytes()).digest()
        finally:
            sibling.close()
        resumed=Runner('A')
        try:
            resumed.restore_physical(physical)
            assert resumed.time==7200.
            assert resumed.macro(0)==before
            r.set_layout(alternative)
            resumed.set_layout(alternative)
            r.advance(7201.50001);resumed.advance(7201.50001)
            assert r.macro(0)==resumed.macro(0) and r.macro(0)['pending']>0
            r.advance(7320.);resumed.advance(7320.)
            a,b=r.macro(0),resumed.macro(0)
            assert a==b
            assert a['pending']==0
            assert a['arrived']==a['completed']+a['timed_out']==120
            assert (a['completed'],a['timed_out'])==(120,0)
            assert r.macro_detail(0)==resumed.macro_detail(0)
            arrived,pending,completed_sum=r.macro_detail(0)
            assert (arrived,pending)==(120,0)
            assert abs(a['mean_completed_s']-completed_sum/arrived)<1.e-9
            assert r.verify()['code']==resumed.verify()['code']==0
            assert r.active()==resumed.active()==0
            assert r.statistics()==resumed.statistics()
            assert r.memory_receipt()['ring_capacity']>0
        finally:
            resumed.close()
    finally:
        r.close()
