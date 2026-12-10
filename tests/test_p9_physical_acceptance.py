"""P9: real 32-node/52-link/28-stage continuous-macro acceptance, not DRL quality.

All request lists below are declared complete synthetic tapes. These tests
verify the existing exact physical model and checkpoint/learning integration;
they do not validate the realism of the workload, which is a later design step.
"""
from copy import deepcopy
from hashlib import sha256
import shutil
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from edge_d._engine.edge_rl.model import Arrival
from edge_d.world import make_world, LoadAwareHeuristic
from edge_s.agent import SchedulingAgent
from edge_joint.placement_state import capture_resources
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner
from edge_joint.physical_rebuild.p6_joint import build_p4_joint_rollout
from edge_joint.physical_rebuild.p7_stages import OnlineStageStreamingSimulator
from edge_joint.physical_rebuild.p9_checkpoint import create_checkpoint, restore_checkpoint
from edge_joint.physical_rebuild.macro_reference import arrival_tape_digest
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout
from research.PHYSICAL_REBUILD_P7.smoke import FixedD, FixedT


def tapes():
    first=[Arrival(1.0+i*0.18, i+100, i%32, i%10) for i in range(30)]
    first.append(Arrival(7199.97, 910001, 0, 0))
    second=[Arrival(7200.2+i*0.21, i+200, (i+3)%32, i%10) for i in range(30)]
    return first,second


def metric_projection(result):
    return [(r['period'],r['requests'],r['completed'],r['timed_out'],r['reward_raw'],
             r['holding_cost'],r['switch_cost']) for r in result['released_rewards']]


def test_p7_stage_collection_does_not_change_exact_p4_physics(tmp_path):
    one=make_world(20261210,0,'holdout')
    other=make_world(20261210,0,'holdout')
    assert (one.N,len(one.c.links),one.K,len(one.c.services)) == (32,52,28,10)
    layout=make_legal_layout(one)
    assert np.array_equal(layout,make_legal_layout(other))
    policy=LoadAwareHeuristic()
    f1=policy.scheduler(np.random.default_rng(1),0.)
    f2=policy.scheduler(np.random.default_rng(1),0.)
    sim_a=StreamingFastPeriodSimulator(one,layout,f1,1,0,False,
                    request_timeout_seconds=1.5,observe_placement=True)
    sim_b=OnlineStageStreamingSimulator(other,layout,f2,1,0,False,
                    request_timeout_seconds=1.5,observe_placement=True,stage_capacity=128)
    a=BoundedMacroRunner(sim_a,archive_root=tmp_path/'a',
                         scheduler_identity='baseline',environment_identity='P9-physical')
    b=BoundedMacroRunner(sim_b,archive_root=tmp_path/'b',
                         scheduler_identity='baseline',environment_identity='P9-physical')
    for tape in tapes():
        digest=arrival_tape_digest(tape)
        ra=a.step_macro(tape,decision_identity='same-KEEP',tape_complete=True,
                        expected_tape_sha256=digest,advance_demand=True)
        rb=b.step_macro(tape,decision_identity='same-KEEP',tape_complete=True,
                        expected_tape_sha256=digest,advance_demand=True)
        assert metric_projection(ra)==metric_projection(rb)
        assert sim_a.events==sim_b.events
        assert sim_a.active_requests==sim_b.active_requests
        assert sim_a.timed_out_requests==sim_b.timed_out_requests
        assert sim_a.physical_completions==sim_b.physical_completions
        assert sim_a.verify()==sim_b.verify()
        for z,y in zip(sim_a.resources,sim_b.resources):
            assert abs(z.outstanding()-y.outstanding()) < 1e-8
        sim_b.assert_stage_openings()
        # Original 24-feature CPU jobs can use stage_id=-1. The P9
        # observation fallback must reconstruct their *actual* stage from
        # physical job ownership, without modifying execution.
        observed_a=capture_resources(one,sim_a)
        observed_b=capture_resources(other,sim_b)
        assert np.array_equal(observed_a.cpu_work,observed_b.cpu_work)
        assert np.array_equal(observed_a.cpu_jobs,observed_b.cpu_jobs)
        samples,info=sim_b.drain_stage_samples()
        assert info['observed']>=len(samples)
        assert info['selected']<=128
        assert all(not t.truncated for t in samples)
    assert sim_b.total_stages_observed>0


class RestorableFixedLearner:
    def __init__(self, seed, layout):
        self.seed=seed
        self.s=SchedulingAgent(seed=seed+23,resource_q_prior=False)
        self.d=FixedD(layout)
        self.t=FixedT()
        self.cfg=SimpleNamespace(d_actor='direct-matrix')

    def state(self):
        return dict(s=deepcopy(self.s.state_dict()),s_actions=self.s.actions)

    def restore(self,state):
        self.s.load_state_dict(state['s'])
        self.s.actions=state['s_actions']

    def hashes(self):
        # Require the *actual* model weight fingerprint to match across restore.
        h=sha256()
        for k,v in sorted(self.s.online.state_dict().items()):
            h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
        return dict(D='fixed-layout',S_online=h.hexdigest(),T='fixed-keep')


def test_p9_restores_real_queue_and_pending_cross_period_stage(tmp_path):
    seed=20261211
    e=make_world(seed,0,'holdout')
    layout=make_legal_layout(e)
    learners=RestorableFixedLearner(seed,layout)
    joint=build_p4_joint_rollout(learners,e,archive_root=tmp_path/'ar',
                                timeout_seconds=1.5,collect_stage_samples=True,
                                stage_capacity=128)
    joint.t_observation=lambda *a,**kw: np.zeros(74,dtype=np.float32)
    joint.enable_native_s_training(seed=seed+13,capacity=512,
                                   samples_per_update=8,min_experience=8,
                                   updates_per_macro=1)
    first,second=tapes()
    result0=joint.run_period(first,expected_tape_sha256=arrival_tape_digest(first))
    assert result0['physical']['physical_end']==7200.
    assert joint.runner.sim.active_requests>0  # boundary request is still live
    checkpoint=tmp_path/'joint_p9.pt'
    receipt=create_checkpoint(joint,checkpoint,external_fingerprint='fixed-P9-stream')
    assert receipt['physical_period']==1
    with pytest.raises(FileExistsError):
        create_checkpoint(joint,checkpoint,external_fingerprint='fixed-P9-stream')

    recovered_archive=tmp_path/'recovered_archive'
    shutil.copytree(tmp_path/'ar',recovered_archive)
    recovered_env=make_world(seed,0,'holdout')
    recovered_env.w.advance()
    recovered_env.w.t=7200.
    fresh=RestorableFixedLearner(seed,layout)
    resumed=restore_checkpoint(checkpoint,fresh,recovered_env,archive_root=recovered_archive,
                               external_fingerprint='fixed-P9-stream',
                               t_observation=lambda *a,**kw: np.zeros(74,dtype=np.float32))
    assert resumed.runner.sim.__class__ is OnlineStageStreamingSimulator
    assert resumed.runner.sim.assert_stage_openings()==joint.runner.sim.assert_stage_openings()
    assert resumed.learners.hashes()==joint.learners.hashes()
    assert resumed.runner.period==joint.runner.period==1
    expected=joint.run_period(second,expected_tape_sha256=arrival_tape_digest(second))
    got=resumed.run_period(second,expected_tape_sha256=arrival_tape_digest(second))
    assert expected['settled_credits']==got['settled_credits']
    assert expected['s_learning']['sampling_sha256']==got['s_learning']['sampling_sha256']
    assert expected['s_learning']['S_optimizer_steps']==got['s_learning']['S_optimizer_steps']
    assert resumed.learners.hashes()==joint.learners.hashes()
    assert resumed.runner.sim.active_requests==joint.runner.sim.active_requests
    assert resumed.runner.sim.verify()==joint.runner.sim.verify()


def test_p4_stage_checkpoint_without_p9_remains_fail_closed(tmp_path):
    seed=20261212
    e=make_world(seed,0,'holdout')
    layout=make_legal_layout(e)
    learner=RestorableFixedLearner(seed,layout)
    bridge=build_p4_joint_rollout(learner,e,archive_root=tmp_path/'archive',
                                  timeout_seconds=1.5,collect_stage_samples=True)
    a=tapes()[0]
    bridge.run_period(a,expected_tape_sha256=arrival_tape_digest(a))
    with pytest.raises(RuntimeError,match='checkpoint'):
        bridge.runner.checkpoint(external_fingerprint='must-use-P9')

class SyntheticPlan:
    """Only satisfies original 39/74-D/T input dimensions; NOT a user-demand model."""
    identity='P9-only-synthetic-zero-plan'
    def summary(self,period):
        return np.zeros(20,dtype=np.float32)


class DiagnosticT:
    """Test-only positive REDEPLOY preference; not evidence of learned T decisions."""
    def __init__(self):
        from copy import deepcopy
        self.online=torch.nn.Linear(74,2)
        with torch.no_grad():
            self.online.weight.zero_()
            self.online.bias.copy_(torch.tensor([0.,2.]))
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=.001)
        self.updates=self.decisions=0

    @torch.no_grad()
    def act(self,obs,epsilon):
        q=self.online(torch.as_tensor(obs,dtype=torch.float32)).numpy()
        return int(q.argmax()),q.tolist(),False


class NativeDiagnosticLearner:
    def __init__(self,seed):
        from research.D_LEARNED.policy import DirectMatrixPolicy
        from hashlib import sha256
        self.seed=seed
        self.cfg=SimpleNamespace(d_actor='direct-matrix',sigma=.4)
        torch.manual_seed(seed)
        self.d=DirectMatrixPolicy()
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=.0001)
        self.s=SchedulingAgent(seed=seed+23)
        self.t=DiagnosticT()
    def hashes(self):
        def h(net):
            v=sha256()
            for k,x in sorted(net.state_dict().items()):
                v.update(k.encode());v.update(x.detach().numpy().tobytes())
            return v.hexdigest()
        return dict(D=h(self.d),S_online=h(self.s.online),T=h(self.t.online))


def test_three_real_7200s_periods_produce_actual_D_S_T_gradients(tmp_path):
    seed=20261213
    env=make_world(seed,0,'holdout')
    env.w.user_plan=SyntheticPlan()
    env.w.plan_period=0
    learner=NativeDiagnosticLearner(seed)
    joint=build_p4_joint_rollout(learner,env,archive_root=tmp_path/'ar',
                                timeout_seconds=1.5,collect_stage_samples=True,
                                stage_capacity=512)
    joint.enable_native_s_training(seed=seed+1,capacity=1024,samples_per_update=8,
                                   min_experience=8,updates_per_macro=1)
    joint.enable_native_dt_training(seed=seed+2,t_warmup_periods=0,t_batch=1,
                                    t_update_interval=1,d_update_interval=1)
    sim=joint.runner.sim
    before=joint.learners.hashes()
    a0,a1=tapes()
    a2=[Arrival(14400.2+i*.15, i+500,(i+2)%32,i%10) for i in range(30)]
    results=[]
    for tape in (a0,a1,a2):
        results.append(joint.run_period(tape,expected_tape_sha256=arrival_tape_digest(tape),
                                        epsilon_t=0.,epsilon_s=0.))
        assert joint.runner.sim is sim
    dt=joint.dt_learning
    assert [x['physical']['physical_end'] for x in results]==[7200.,14400.,21600.]
    assert dt.d_gradients>=1
    assert dt.t_gradients>=1
    assert joint.s_learning.trained>=1
    assert results[1]['physical']['action']=='REDEPLOY'
    assert before['D']!=joint.learners.hashes()['D']
    assert before['T']!=joint.learners.hashes()['T']
    assert before['S_online']!=joint.learners.hashes()['S_online']
    assert joint.runner.sim.verify()[0]<1e-6
    assert joint.runner.sim.verify()[1]<1e-8
    assert all(not r['physical'].get('approximate',False) for r in results)
    assert all(x['score_type']=='FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD'
               for r in results for x in r['settled_credits'])
