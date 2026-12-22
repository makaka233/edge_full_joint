import unittest
import numpy as np
from training.placement_quantity import ORDER, TRAIN, DEV, TEST, toggle, count_draws
from agents.deployment.hierarchy import NEED
from report_rebuild141_archive import conditional,prefix


class JointQuantityTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(TRAIN+DEV+TEST)),912)
        self.assertEqual([i for kind,i in ORDER if kind=="position"],list(range(80)))
        self.assertEqual([i for kind,i in ORDER if kind=="count"],list(range(32)))
        self.assertEqual(ORDER[-1],("position",79))
        nodes,u = count_draws(DEV[0],2)
        np.testing.assert_array_equal(sorted(nodes),np.arange(32))
        np.testing.assert_array_equal(u,count_draws(DEV[0],2)[1])
        self.assertFalse(np.array_equal(u,count_draws(DEV[0],3)[1]))

    def test_count_proposal_support(self):
        x = np.zeros((22,32),np.uint8)
        x[:,1] = 1
        x[[2,5,11],0] = 1
        x[2,1] = 0
        caps = np.full((32,2),100000)
        caps[0] = x[:,0]@NEED+[16,18]
        expected = set()
        for i in range(22):
            y = x.copy()
            y[i,0] ^= 1
            if y.any(1).all() and (y.T@NEED<=caps).all():
                expected.add((i+1)*(1 if y[i,0] else -1))
        self.assertNotIn(-3,expected)
        self.assertTrue({-6,-12,1}<=expected)
        found = []
        for k in range(len(expected)):
            n,y,change = toggle(x,caps,0,(k+.5)/len(expected))
            self.assertEqual(n-1,len(expected))
            self.assertEqual(np.count_nonzero(y!=x),1)
            found.append(change)
        self.assertEqual(set(found),expected)

    def test_single_copy_and_exhausted_node(self):
        x = np.zeros((22,32),np.uint8)
        x[:,1] = 1
        caps = x.T@NEED
        for j in (0,1):
            n,y,k = toggle(x,caps,j,.9)
            self.assertEqual((n,k),(1,0))
            np.testing.assert_array_equal(x,y)

    def test_divergence_and_entropy(self):
        a = dict(steps=[[1],[3,.5,1],[4,.55,1],[2,.99,0]])
        b = dict(steps=[[1],[3,.5,1],[4,.45,0],[3,.52,0]])
        self.assertEqual(len(prefix(a,b)),2)
        self.assertEqual(conditional([dict(steps=a["steps"][:2])])[1],"1.0000")


if __name__=="__main__":
    unittest.main()
