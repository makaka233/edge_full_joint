"""Zero-GS checks of the registered D-only holding trajectory and its gradients."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from edge_joint import runtime as core
from edge_joint.adaptive_training import holding_starts
from edge_joint.placement_training import HoldingLearner, settled_holding_credit
from edge_s.agent import SchedulingAgent


def cohort(period, delays, *, holding=.1, switch=0., censored=0):
    mean = float(np.mean(delays)) if delays else None
    return dict(period=period, gs=period, start=(period-1)*24., end=period*24., score_deadline=period*24.+8.,
                requests=len(delays), completed_delays=delays[:len(delays)-censored], penalized_delays=delays,
                censored=censored, e2e_penalized=mean, holding_cost=holding, switch_cost=switch,
                reward_raw=-(10*(mean or 0)+holding+switch), action='KEEP')


class HoldingCreditTests(unittest.TestCase):
    def test_exogenous_lengths_partition_actual_world(self):
        self.assertEqual(holding_starts((1, 4, 12, 2), 19), {1:1, 2:4, 6:12, 18:2})
        for lengths in ((), (4, 0), (4.0,), (True, 3), (2, 1)):
            with self.assertRaises(ValueError):
                holding_starts(lengths, 4)

    def test_original_discount_and_causal_release(self):
        rows = [cohort(1, [.25, .75], holding=.2, switch=.3),
                cohort(2, [2., 5., 11.], holding=.7, censored=1),
                cohort(3, [.41], holding=.9, switch=.8)]
        gamma=.99
        released, credit=settled_holding_credit(rows, gamma, 10., 8.)
        np.testing.assert_allclose(released, [-.5, -.7-5/gamma, -1.7-60/gamma-4.1])
        self.assertAlmostEqual(credit[0], sum(gamma**i*r['reward_raw'] for i,r in enumerate(rows)), places=10)
        self.assertAlmostEqual(credit[1], released[1]+gamma*released[2], places=10)
        self.assertAlmostEqual(credit[2], released[2], places=10)
        self.assertNotAlmostEqual(credit[0], sum(released))

    def test_unsettled_or_inconsistent_request_ledger_is_rejected(self):
        for field, value in (('score_deadline', 47.), ('requests', 3), ('e2e_penalized', 8.), ('reward_raw', 0.)):
            rows = [cohort(1, [.3, .8]), cohort(2, [2., 3.])]
            rows[0][field] = value
            with self.assertRaises(ValueError):
                settled_holding_credit(rows, .99, 10., 8.)

    def test_keep_cannot_create_a_sample(self):
        rows = [dict(period=1, action='BOOTSTRAP', proposed_matrix='a', old_matrix='b', active_matrix='a', switch_cost=.1),
                dict(period=2, action='KEEP', proposed_matrix=None, old_matrix='a', active_matrix='a', switch_cost=0.),
                dict(period=3, action='REDEPLOY', proposed_matrix='a', old_matrix='a', active_matrix='a', switch_cost=0.)]
        sample = torch.tensor(-7.2)
        credit = [(None, sample, None), (None, None, None), (None, sample, None)]
        HoldingLearner._record_segments(rows, credit, {1:2, 3:1}, True)
        self.assertEqual([r['d_sample'] for r in rows], [True, False, True])
        self.assertEqual([r['holding_segment_start'] for r in rows], [1, 1, 3])
        self.assertEqual([r['holding_segment_length'] for r in rows], [2, 2, 1])
        with self.assertRaises(AssertionError):
            HoldingLearner._record_segments(rows, [credit[0], credit[0], credit[2]], {1:2,3:1}, True)

    def test_actual_d_gradient_and_frozen_source_round_trip(self):
        torch.set_num_threads(1)
        scheduler = SchedulingAgent(20261113, resource_q_prior=True)
        scheduler.updates = 714
        source = dict(seed=20261113, state=dict(arm='multi', s=scheduler.state_dict(), s_actions=1004,
                      hashes={f'S_{n}':core.weights_digest(getattr(scheduler,n).state_dict()) for n in ('online','target')}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'known-s.pt'
            torch.save(source, path)
            sha = core.sha(path)
            with self.assertRaises(ValueError):
                HoldingLearner(20261211, path, '0'*64)
            learner = HoldingLearner(20261211, path, sha)
            restored = HoldingLearner(20261211, path, sha)
            self.assertEqual(learner.hashes(), restored.hashes())
            self.assertNotIn('t', learner.state())
            rows = [cohort(1, [.3, .8]), cohort(2, [2., 3.]), cohort(3, [.7])]
            rows[0].update(action='BOOTSTRAP', d_sample=True)
            rows[1].update(d_sample=False)
            rows[2].update(action='REDEPLOY',d_sample=True)
            features = torch.ones(28, 32, 39)*.05
            mean = learner.d.mean_from_features(features)
            gaussian = torch.distributions.Normal(mean, learner.cfg.sigma)
            logp = gaussian.log_prob(mean.detach()+.25).sum()
            credit = [(None, logp if r['d_sample'] else None, learner.baseline(torch.zeros(12))[1]) for r in rows]
            before = learner.hashes()
            world = SimpleNamespace(cost={'delay_weight':10.}, tail=8.)
            result = learner._update(learner.cfg,rows,credit,{1:2,3:1},world,1)
            self.assertEqual(result['d_samples'], 2)
            self.assertGreater(result['d_gradient'], 0.)
            self.assertGreater(result['baseline_mae'], 0.)
            self.assertLessEqual(result['d_gradient_after_clip'], 5.00001)
            self.assertNotEqual(before['D'], learner.hashes()['D'])
            self.assertEqual(before['S_online'], learner.hashes()['S_online'])
            self.assertEqual(learner.s.updates, 714)
            self.assertNotIn('d_credit', rows[1])
            self.assertAlmostEqual(rows[0]['d_credit']['held_discounted']+rows[0]['d_credit']['continuation_discounted'],
                                   rows[0]['d_credit']['full_return'])
            restored.restore(learner.state())
            self.assertEqual(restored.hashes(), learner.hashes())
            self.assertEqual(restored.counts(), dict(D=1,S=0,T=0,baseline=1,training_gs=3,d_samples=2))


if __name__=='__main__':
    unittest.main()
