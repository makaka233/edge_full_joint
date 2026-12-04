import unittest

from edge_joint.lifecycle_learning import PlannedTiming
from edge_joint.runtime import digest_state, placeholder_scales
from edge_joint.versioned_timing import VersionedTransition


def learner(objective):
    scales=placeholder_scales() | dict(A0=34., C0=2., P0=100.)
    return PlannedTiming(1,2,3,'B',scales,objective=objective)


def transition(version, period, cost, delay, requests, penalty, terminal=False):
    return VersionedTransition([0.]*74,period%2,[0.]*74,terminal,period,169-period,
                               cost,penalty,requests,delay,'test','factual',0.,0.,period-1,ds_version=version)


class TestOriginalTimingReward(unittest.TestCase):
    def test_credit_reconciles_and_can_change_preference(self):
        aligned=learner('original_reward');control=learner('normalized')
        rows=[transition('',2,1.,10.,30,30.),transition('',3,3.,8.,80,64.,True)]
        self.assertAlmostEqual(sum(aligned.utilities(rows)), -(1+3+10+8)/34)
        expensive_fast=transition('',2,2.,5.,100,50.)
        cheap_slow=transition('',2,1.,10.,100,100.)
        self.assertGreater(aligned.utilities([expensive_fast])[0],aligned.utilities([cheap_slow])[0])
        almost_fast=transition('',2,2.,9.,10,9.)
        slow=transition('',2,1.,11.,10,11.)
        self.assertLess(control.utilities([almost_fast])[0],control.utilities([slow])[0])
        self.assertGreater(aligned.utilities([almost_fast])[0],aligned.utilities([slow])[0])

    def test_replay_gradient_target_and_restore(self):
        aligned=learner('original_reward');version=aligned.bind({'D':'fixed1','S':'fixed2'})
        aligned.add([transition(version,2,1.,3.,5,1.),transition(version,3,1.,3.,5,1.,True)])
        target=digest_state(aligned.target.state_dict());online=digest_state(aligned.online.state_dict())
        for _ in range(64):aligned.update()
        self.assertEqual(aligned.regular_syncs,1)
        self.assertNotEqual(target,digest_state(aligned.target.state_dict()))
        self.assertNotEqual(online,digest_state(aligned.online.state_dict()))
        state=aligned.state();restored=learner('original_reward');restored.restore(state)
        self.assertEqual(digest_state(state),digest_state(restored.state()))
        with self.assertRaisesRegex(ValueError,'objective mismatch'):learner('normalized').restore(state)
        legacy=learner('normalized');self.assertNotIn('objective',legacy.state());legacy.restore(legacy.state())
