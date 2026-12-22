import unittest
from fold_fit import np, project, current, assess
from fold_geometry import intersect


class FoldTests(unittest.TestCase):
    def test_strict_crossing(self):
        a=np.array([[[0,0,0],[5,0,0],[0,5,0]]],float)
        b=np.array([[[1,1,-1],[1,1,1],[2,1,1]]],float)
        self.assertTrue(intersect(a,b))
        self.assertTrue(intersect(b,a))
        self.assertFalse(intersect(a,b+10))
        self.assertFalse(intersect(a,a))

    def test_no_clipping(self):
        b=current()
        limits=np.array([[1000,3000]]*5)
        q=project(np.array([2000,900,3100,2000,2000]),limits,b.m,np.pi/2)
        self.assertLess(q[1],b.m.jnt_range[1,0])
        self.assertGreater(q[2],np.pi/2)

    def test_reject_old_mapping(self):
        b=current()
        limits=np.array([[778,3383],[752,3144],[991,3218],[837,3188],[216,4037]])
        raw=np.array([[2091,760,3211,2434,2125]])
        self.assertEqual(assess(b,project(raw,limits,b.m))['self_collision'],1)
        self.assertEqual(assess(b,project(raw,limits,b.m,np.pi/2))['self_collision'],0)
