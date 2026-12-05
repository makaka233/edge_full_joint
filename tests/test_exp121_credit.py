"""Zero-physical-GS credit, gradient and boundary contracts for EXP121."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import runtime as core
from edge_joint.placement_training import SegmentHoldingLearner, segment_credit_target, settled_holding_credit
from edge_s.agent import SchedulingAgent


def row(period, delays, holding=.2, switching=0.):
    mean = float(np.mean(delays)) if delays else 0.
    return dict(period=period, start=(period-1)*24., end=period*24., score_deadline=period*24.+8.,
                requests=len(delays), completed_delays=delays, penalized_delays=delays,
                censored=0, e2e_penalized=mean, holding_cost=holding, switch_cost=switching,
                reward_raw=-holding-switching-10*mean)


class SegmentCreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.temp.name)/'synthetic-unit-S.pt'
        # This is a synthetic unit fixture, never a mature model for experiments.
        scheduler = SchedulingAgent(20261113, resource_q_prior=True)
        scheduler.updates = 714
        state = dict(arm='multi',s=scheduler.state_dict(),s_actions=1004,
                     hashes={f'S_{name}':core.weights_digest(getattr(scheduler,name).state_dict())
                             for name in ('online','target')})
        torch.save(dict(seed=20261113,state=state),cls.source)
        cls.sha = core.sha(cls.source)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def learner(self, mode='segment_td'):
        return SegmentHoldingLearner(20261231,self.source,self.sha,mode=mode)

    def sample(self, learner, start=1, duration=4):
        features = torch.ones(28,32,39)*.05
        mean = learner.d.mean_from_features(features)
        action = mean.detach()+.25
        logp = torch.distributions.Normal(mean,learner.cfg.sigma).log_prob(action).sum()
        value = learner.critic(torch.zeros(learner.critic_inputs)).squeeze()
        learner.d_samples += 1
        return dict(start=start,logp=logp,value=value,consumed=False,
                    diagnostic=dict(duration=duration)),mean.detach().clone()

    def test_bootstrap_discount_counts_real_duration_and_terminal(self):
        ordinary = segment_credit_target([-1.,-2.,-3.,-4.],.99,-12.)
        self.assertAlmostEqual(ordinary['target'],sum(.99**i*r for i,r in enumerate([-1,-2,-3,-4]))+.99**4*(-12))
        last = segment_credit_target([-7.,-5.],.99,800.,True)
        self.assertEqual(last['bootstrap'],0.)
        self.assertAlmostEqual(last['target'],-7.-.99*5.)
        self.assertEqual(last['duration'],2)

    def test_delayed_cohort_release_and_segment_telescoping(self):
        rows = [row(1,[.3,.7],switching=.1),row(2,[]),row(3,[2.,4.]),row(4,[.9]),row(5,[.4])]
        released, returns = settled_holding_credit(rows,.99,10.,8.)
        self.assertAlmostEqual(released[0],-.3)
        self.assertAlmostEqual(released[1],-.2-5/.99)
        self.assertAlmostEqual(released[-1],-.2-9/.99-4.)
        first = segment_credit_target(released[:4],.99,returns[4])
        self.assertAlmostEqual(first['target'],returns[0])
        last = segment_credit_target(released[4:],.99,0.,True)
        self.assertAlmostEqual(last['target'],returns[4])
        self.assertAlmostEqual(returns[0],sum(.99**i*r['reward_raw'] for i,r in enumerate(rows)))

    def test_nonfinite_targets_and_invalid_discount_rejected(self):
        for rewards,gamma,value in (([],.99,0.),([float('nan')],.99,0.),([1.],0.,0.),
                                    ([1.],1.01,0.),([1.],.99,float('inf'))):
            with self.assertRaises(ValueError):
                segment_credit_target(rewards,gamma,value)
        learner = self.learner()
        sample,_ = self.sample(learner)
        before = learner.hashes()
        with self.assertRaises(ValueError):
            learner._apply_update([sample],[float('nan')],168,4)
        self.assertEqual(before,learner.hashes())
        self.assertFalse(sample['consumed'])

    def test_common_initial_critic_actor_and_immutable_s(self):
        mc,td = self.learner('mc'),self.learner('segment_td')
        self.assertEqual(mc.hashes(),td.hashes())
        self.assertEqual(td.critic_inputs,1048)
        self.assertTrue(all(p.requires_grad for p in td.critic.parameters()))
        self.assertFalse(any(p.requires_grad for p in td.baseline.parameters()))
        self.assertFalse(any(p.requires_grad for p in td.s.online.parameters()))

    def test_finite_zero_advantage_is_logged_without_discarding_sample(self):
        learner = self.learner()
        sample,_ = self.sample(learner)
        result = learner._apply_update([sample],[float(sample['value'].detach())],168,4)
        self.assertTrue(result['zero_gradient'])
        self.assertFalse(result['effective_update'])
        self.assertEqual(result['d_change'],0.)
        self.assertEqual(learner.d_updates,1)
        self.assertTrue(sample['consumed'])

    def test_real_updates_fresh_graph_and_save_restore(self):
        learner = self.learner()
        before = learner.hashes()
        first,mean_before = self.sample(learner)
        learner.training_gs = 4
        result = learner._apply_update([first],[-12.],168,4)
        self.assertGreater(result['d_gradient'],0.)
        self.assertGreater(result['d_change'],0.)
        self.assertGreater(result['critic_change'],0.)
        self.assertLessEqual(result['d_gradient_after_clip'],5.00001)
        self.assertLessEqual(result['critic_gradient_after_clip'],5.00001)
        self.assertEqual(result['counts']['D'],1)
        self.assertEqual(result['start_periods'],[1])
        self.assertEqual(result['end_periods'],[4])
        self.assertEqual(before['S_online'],learner.hashes()['S_online'])
        with self.assertRaises(ValueError):
            learner._apply_update([first],[-13.],168,4)
        second,mean_after = self.sample(learner,5)
        self.assertFalse(torch.equal(mean_before,mean_after))
        learner.training_gs = 8
        learner._apply_update([second],[-11.],168,8)
        self.assertEqual(learner.counts(),dict(D=2,S=0,T=0,baseline=2,training_gs=8,d_samples=2))
        path = Path(self.temp.name)/'segment-last.pt'
        torch.save(learner.state(),path)
        saved = torch.load(path,weights_only=False)
        restored = self.learner()
        restored.restore(saved)
        self.assertEqual(core.digest(restored.state()),core.digest(learner.state()))
        with self.assertRaises(ValueError):
            self.learner('mc').restore(saved)

    def test_observation_does_not_read_future_completion(self):
        env = SimpleNamespace(old=np.zeros((28,32),bool))
        sim = SimpleNamespace(now=24.,deployment=env.old.copy(),
                              cpu=[SimpleNamespace(outstanding=lambda:2.,capacity=2.) for _ in range(32)],
                              wired=[SimpleNamespace(outstanding=lambda:3.,capacity=3.) for _ in range(104)])
        unpaid = [SimpleNamespace(finish=20.,arrival=SimpleNamespace(time=19.)),
                  SimpleNamespace(finish=None,arrival=SimpleNamespace(time=21.))]
        with patch('edge_joint.adaptive_training.macro_state',return_value=torch.zeros(12)):
            a,stats = SegmentHoldingLearner.critic_state(env,sim,None,None,1,168,unpaid)
            unpaid[-1].finish = 900.  # Hidden future value must have no effect on today's observation.
            b,future = SegmentHoldingLearner.critic_state(env,sim,None,None,1,168,unpaid)
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(stats,future)
            self.assertEqual(stats,dict(total=2,unfinished=1,completed_delay_sum=1.,unfinished_age_sum=3.))
            self.assertEqual(a.shape,(1048,))
            np.testing.assert_allclose(a[-4:].numpy(),np.log1p([2,1,1,3]),rtol=1e-6)
            sim.now = 25.
            with self.assertRaises(ValueError):
                SegmentHoldingLearner.critic_state(env,sim,None,None,1,168,unpaid)

    def test_fixed_world_actor_denominator_and_mc_batch(self):
        learner = self.learner('mc')
        a,_ = self.sample(learner,1)
        b,_ = self.sample(learner,5)
        targets = [-20.,-12.]
        expected = sum(-s['logp'].detach()*(target-s['value'].detach())*.99**(s['start']-1)
                       for s,target in zip((a,b),targets))/168
        result = learner._apply_update([a,b],targets,168,8)
        self.assertAlmostEqual(result['actor_loss'],float(expected),places=6)
        self.assertEqual(result['d_samples'],2)
        self.assertEqual(learner.d_updates,1)
        self.assertTrue(a['consumed'] and b['consumed'])

    def test_mocked_continuous_boundaries_keep_samples_and_callback_order(self):
        # A synthetic engine double: no physical GS are executed by this test.
        from edge_joint import adaptive_training as adaptive, timing_physics as physical
        case = dict(slots=9,split='train',population=7,decoder=11,scene=0,index=0)
        for mode,expected_updates,versions in (('mc',1,[0,0,0]),('segment_td',3,[0,1,2])):
            learner = self.learner(mode)
            env = SimpleNamespace(K=28,N=32,tail=8.,failure_penalty=10.,cost={'delay_weight':10.},
                old=np.zeros((28,32),bool),spec=np.zeros((28,2)),capacity=np.ones((32,2)),
                w=SimpleNamespace(t=0.,period=0,node_demand=lambda:np.ones((32,10))*.1))
            matrix = np.zeros((28,32),bool)
            matrix[:,0] = True
            identities,terminal_calls,callback = [],[],[]

            def fake_step(e,sim,ctx,p,c,model,prepared,action,finalize=False):
                self.assertEqual(e.w.period,p-1)
                old = np.zeros((28,32),bool) if sim is None else sim.deployment.copy()
                if sim is None:
                    sim = SimpleNamespace(events=0,now=0.,requests=[],transitions=[],deployment=matrix.copy(),
                                          refresh_pressure=lambda:None)
                identities.append(id(sim))
                terminal_calls.append(finalize)
                arrival = SimpleNamespace(time=(p-1)*24.+1.,user=p,service=0,access=0)
                request = SimpleNamespace(id=p,arrival=arrival,finish=arrival.time+.1)
                sim.requests.append(request)
                sim.now = p*24.+(8. if finalize else 0.)
                sim.events += 1
                r = row(p,[.1],switching=.1 if p==1 else 0.)
                resource = dict(work_at_start=0.,work_injected=0.,work_served=0.,work_pending=0.)
                r.update(action='BOOTSTRAP' if p==1 else 'REDEPLOY' if action else 'KEEP',
                         old_matrix=adaptive.matrix_hex(old),active_matrix=adaptive.matrix_hex(matrix),
                         proposed_matrix=adaptive.matrix_hex(matrix) if action else None,active_replicas=[1]*28,
                         arriving_users=[[p,0,0,arrival.time]],cpu=[resource],wired=[resource],wireless=[resource],
                         s_decisions=0,s_dispatch_counts=[0]*32,backlog_out=0,scene=0,
                         r_train=-r['holding_cost']-r['switch_cost']-(1./.99 if p>1 else 0.)-(1. if finalize else 0.))
                if finalize:
                    physical.settle(e,r,[request])
                else:
                    e.w.period += 1
                ctx['previous'] = prepared['demand']
                return sim,r,[request]

            with ExitStack() as stack:
                stack.enter_context(patch.object(core,'world',return_value=env))
                stack.enter_context(patch.object(physical,'step',side_effect=fake_step))
                stack.enter_context(patch.object(learner,'critic_state',return_value=(
                    torch.zeros(1048),dict(total=0,unfinished=0,completed_delay_sum=0.,unfinished_age_sum=0.))))
                stack.enter_context(patch.object(learner.d,'forward',side_effect=lambda _:learner.d.mean_from_features(torch.ones(28,32,39)*.05)))
                stack.enter_context(patch.object(adaptive,'decode_placement',return_value=SimpleNamespace(matrix=matrix)))
                result = learner.rollout(case,None,(4,4,1),train=True,on_update=callback.append)
            self.assertEqual(len(set(identities)),1)
            self.assertEqual(terminal_calls,[False]*8+[True])
            self.assertEqual(sum(r['d_sample'] for r in result['rows']),3)
            self.assertEqual([r['period'] for r in result['rows'] if r['d_sample']],[1,5,9])
            self.assertEqual([r['d_policy_version'] for r in result['rows'] if r['d_sample']],versions)
            self.assertEqual(len(callback),expected_updates)
            self.assertEqual(result['updates']['D'],expected_updates)
            self.assertEqual(result['counts']['d_samples'],3)
            self.assertEqual(result['counts']['training_gs'],9)
            self.assertEqual(callback[-1]['gs'],9)
            self.assertEqual(callback[-1]['counts']['D'],expected_updates)


if __name__ == '__main__':
    unittest.main()
