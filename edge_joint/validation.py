"""Bounded, disjoint engineering states. Never initialize formal learners from smoke."""
from copy import deepcopy
from dataclasses import replace
import time
import numpy as np
import torch
from edge_joint import matched_service as e
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.adaptive_physics import capacity_ok
from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.physics import Request
from edge_s.agent import resource_advantage
from edge_d.resource_catalog import timing_input
from edge_joint import experiment, runtime as core
from edge_joint.experiment import SEEDS,getcase
ROOT=e.ROOT

def preflight(p):
    global ROOT
    ROOT=e.ROOT
    if (ROOT/'preflight.json').exists():assert e.read(ROOT/'preflight.json')['passed'];return
    cases=[];envs=[];initial={}
    for arm in ('multi','mono'):
        e.install(arm);L=e.Learners(SEEDS[0]);root=ROOT/'preflight'/arm;eng=e.Engine(root,p)
        initial[arm]=L.hashes();assert L.counts()['D']==L.counts()['S']==0 and len(L.sreplay)==0
        cs=getcase(p,SEEDS[0],'smokeDS');env=e.world(cs,p['candidate']);envs.append(env)
        with torch.no_grad():latent=L.d(env).numpy()
        x=e.at.decode_placement(L.cfg,env,latent,cs['decoder']).matrix
        assert x.shape==(28 if arm=='multi' else 10,32) and x.any(1).all() and capacity_ok(x,env.spec,env.capacity)
        factory=e.ForkableMeasuredSimulator if arm=='multi' else e.MonoSimulator
        sim=factory(env,x,None,0,0,False,observe_placement=True)
        obs,mask=sim.observation(Request(0,Arrival(0.,1,0,0)))
        assert obs.shape==(32,24 if arm=='multi' else 19) and mask.any()
        with torch.no_grad():q=L.s.team_q(torch.as_tensor(obs)[None])
        assert torch.isfinite(q).all() and q.shape==(1,32)
        if arm=='mono':
            assert not hasattr(L,'t') and 't' not in L.state() and 'T' not in L.counts()
            from comparison.monolithic_service.environment import MONO_COLUMNS
            full=obs.copy();full24=np.zeros((32,24),np.float32);full24[:,MONO_COLUMNS]=full
            assert np.allclose(resource_advantage(torch.tensor(full24),L.s.config.latency_ref_seconds).numpy(),
                (q-L.s.online(torch.tensor(obs)[None])).detach().numpy()[0])
        else:
            dem=env.w.node_demand();inp,_,_=timing_input(env,sim,x,dict(previous=dem,anchor=dem,changed=1,executed=1),2)
            assert len(inp)==74 and L.t.online(torch.tensor(inp)).shape==(2,)
        eng.save(L,'roundtrip');restored,_=eng.load('roundtrip');assert e.digest(restored.state())==e.digest(L.state())
        rebuilt=e.Learners(SEEDS[0]);assert rebuilt.hashes()==initial[arm]
        other=e.Learners(SEEDS[1]);assert all(other.hashes()[k]!=initial[arm][k] for k in ('D','S_online'))
        sim.verify();cases.append(dict(arm=arm,D_output=len(latent),S_input=obs.shape[1],T_present=hasattr(L,'t'),checkpoint_optimizer_target_rng=True,legal=True))
    a,b=envs;assert np.array_equal(a.w.nodes,b.w.nodes) and a.reference_work==b.reference_work
    for i,chain in enumerate(a.c.services):assert np.allclose(b.w.stages[i,[0,3,4]],a.w.stages[chain][:,[0,3,4]].sum(0))
    assert a.w.arrivals(0,24,None)==b.w.arrivals(0,24,None)
    # A long T rollout and reset short mono rollout see the same exogenous slice.
    cs=getcase(p,SEEDS[0],'T',0);e.install('multi');a=e.world(cs,p['candidate'])
    for _ in range(8):a.w.advance()
    sliced=deepcopy(cs);sliced['demand_offset']=8;sliced['slots']=8;e.install('mono');b=e.world(sliced,p['candidate'])
    assert np.array_equal(a.w.node_demand(),b.w.node_demand()) and a.w.arrivals(0,24,None)==b.w.arrivals(0,24,None)
    io=e.io.checks();assert io['passed']
    e.write(ROOT/'preflight.json',dict(passed=True,cases=cases,zero_GS=True,initial_hashes=initial,
        source_hashes_verified=True,aggregation_conserved=True,paired_flow_after_reset=True,durable_checkpoint_io=io))
    print('Zero-GS preflight passed.',flush=True)

def smoke(p):
    global ROOT
    ROOT=e.ROOT
    if (ROOT/'preparation.json').exists():assert e.read(ROOT/'preparation.json')['protocol']==core.fp(p);return
    assert e.read(ROOT/'preflight.json')['passed']
    root=ROOT/'smoke';start=root/'started.json'
    assert not start.exists(),'Smoke already attempted; engineering audit required, no automatic repetition'
    e.write(start,dict(at=e.now().isoformat()));tick=time.perf_counter();begin=e.Engine(root,p).budget()['attempted'];e.install('multi')
    eng=e.Engine(root/'multi',p);L=e.Learners(SEEDS[0]);initial=L.hashes();eng.save(L,'last')
    ds=eng.ds_episode(L,getcase(p,SEEDS[0],'smokeDS'),'DS.base.000',True)
    core.seal_scales(L,core.scales_from_training(eng.root));eng.save(L,'last');restored,_=eng.load('last')
    assert e.digest(restored.state())==e.digest(L.state())
    z=eng.long_episode(restored,getcase(p,SEEDS[0],'smokeT'),'T.smoke',True,stop_after=72,engineering=True)
    L=eng.resumed_learners;assert L.t.updates==16 and z['physical_next_period']==73 and not z['complete_episode']
    e.write(root/'partial72.json',dict(next_period=73,metrics=z['metrics'],rows=z['rows'],source_sha=e.sha(eng.root/'states/current.pkl')))
    eng.save(L,'last');restored,_=eng.load('last');assert e.digest(restored.state())==e.digest(L.state())
    z=eng.long_episode(restored,getcase(p,SEEDS[0],'smokeT'),'T.smoke',True,stop_after=80,engineering=True)
    L=eng.resumed_learners;assert L.t.updates==32 and z['physical_next_period']==81
    assert {r['t_action'] for r in z['rows'][1:]}=={0,1} and all(L.hashes()[k]!=initial[k] for k in ('D','S_online','T'))
    eng.save(L,'last');evalcase=getcase(p,SEEDS[0],'smokeEval')
    # Short terminal fixed-cycle evaluation checks ordinary inference without changing T state.
    before=e.digest(L.state());ev=eng.ds_episode(L,evalcase,'eval.8',True,False);assert before==e.digest(L.state())
    multi_counts=L.counts();e.install('mono');eng2=e.Engine(root/'mono',p);M=e.Learners(SEEDS[0]);mh=M.hashes()
    md=eng2.ds_episode(M,getcase(p,SEEDS[0],'smokeDS'),'DS.base.000',True)
    assert ds['external_step_hashes']==md['external_step_hashes']
    eng2.save(M,'last');R,_=eng2.load('last');assert e.digest(R.state())==e.digest(M.state())
    me=eng2.evaluate(M,evalcase,'eval.8','2h');assert ev['external_step_hashes']==me['external_step_hashes']
    assert all(M.hashes()[k]!=mh[k] for k in ('D','S_online')) and not hasattr(M,'t')
    e.write(root/'result.json',dict(complete=True,discarded_for_formal=True,physical_gs=eng.budget()['attempted']-begin,seconds=time.perf_counter()-tick,
        multi=multi_counts,mono=M.counts(),T_physical_resume_72_to80=True,checkpoint_optimizer_replay_rng=True,
        paired_requests=True,mono_one_dispatch_per_request=True,mono_internal_wire_zero=True,mono_T_absent=True,
        updates=dict(multi=dict(D=1,baseline=1,S=64,T=32),mono=dict(D=1,baseline=1,S=64)),DS_seconds=ds['seconds'],mono_seconds=md['seconds'],T_seconds=z['seconds']))
    assert eng.budget()['attempted']-begin==112
    from edge_joint.reporting import report
    report(ROOT)
    assert (ROOT/'REPORT.md').exists() and list((root/'multi/figures').glob('*.png'))
    e.write(ROOT/'preparation.json',dict(complete=True,protocol=core.fp(p),formal_started=False,at=e.now().isoformat()))
    print('Smoke complete: 112 GS; real D/S/T gradients, mono has no T; formal models will be rebuilt from zero.',flush=True)
