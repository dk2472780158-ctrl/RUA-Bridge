import unittest
from startup_audit import current, pairs, scan, np


class StartupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = current()
        cls.groups = pairs(cls.b.m)

    def test_stationary(self):
        q = self.b.reset().qpos[:5].copy()
        r = scan(self.b,self.groups,q,2)
        self.assertEqual(r['initial_mm'],r['final_mm'])
        self.assertEqual(len(r['minimum']),5)
        self.assertFalse(r['sampled_overlap'])

    def test_unclipped_fold(self):
        r = scan(self.b,self.groups,np.array([.09129,-1.58269,1.70927,.64673,.00307]),10)
        self.assertEqual(r['start_outside_model_ids'],[3])
        self.assertLess(r['initial_mm']['red_block'],0)
        self.assertGreater(r['initial_mm']['desk'],0)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            scan(self.b,self.groups,np.full(5,np.nan))
