import unittest
from height_review import compare,heights,load_model,mj,np


class HeightTests(unittest.TestCase):
    def test_invariant_shoulder(self):
        m=load_model()
        d=mj.MjData(m)
        for q in (-1.,0.,1.):
            d.qpos[:5]=q
            self.assertAlmostEqual(heights(m,d)[0],116.6,places=3)

    def test_shift_and_missing(self):
        r=compare([116,135,133],[120,139,137],-14)
        self.assertEqual(r['arm_vertical_span_residual_mm'],[0,0])
        self.assertEqual(r['fixed_clearance_if_pure_vertical_shift_mm'],-10)
        r=compare([116,135,133],[None,139,140],-14)
        self.assertEqual(r['arm_vertical_span_residual_mm'],[None,3])
        self.assertIsNone(r['fixed_clearance_if_pure_vertical_shift_mm'])

    def test_invalid(self):
        for v in (np.inf,-1,0,np.nan):
            with self.assertRaises(ValueError): compare([1,2,3],[v,None,None],-1)


if __name__=='__main__':
    unittest.main()
