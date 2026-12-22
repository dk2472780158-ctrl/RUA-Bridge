import unittest
from hold_check import analyze, Hold

def sample(t,x=2000,y=2000):
    return dict(start_ms=t,model=777,raw_ticks=[2000,y,x,2000,2000,2000],torque_enable=[0]*6)


class TestHold(unittest.TestCase):
    limits=[(1051,3158)]*6

    def test_shoulder_motion(self):
        r=analyze([sample(100*i,y=2000+i) for i in range(12)],self.limits)
        self.assertEqual(r['elbow']['duration_ms'],1100)
        self.assertEqual(r['all_axes']['duration_ms'],300)
        self.assertFalse(r['stable_candidate'])

    def test_gap_limits_and_reset(self):
        h=Hold(self.limits)
        self.assertIsNone(h.add(sample(0,x=3211)))
        self.assertEqual(h.add(sample(100)),0)
        self.assertEqual(h.add(sample(500)),0)
        self.assertEqual(h.add(sample(600,x=2002)),100)
        self.assertEqual(h.add(sample(700,x=2004)),100)
        s=sample(800)
        s['torque_enable'][0]=1
        with self.assertRaises(ValueError): h.add(s)

    def test_candidate_not_permit(self):
        r=analyze([sample(i*100) for i in range(10)],self.limits)
        self.assertTrue(r['stable_candidate'])
        self.assertFalse(r['motion_allowed'])
