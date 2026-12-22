from side_measure import estimate,compare
import unittest


class TestSide(unittest.TestCase):
    def test_zero(self):
        pts=[[0,200],[28,87.43],[162.9,82.23],[0,300],[300,300]]
        for sign in (-1,1):
            p=[[sign*x,y] for x,y in pts[:3]]+pts[3:]
            r=estimate(p,sign)
            self.assertAlmostEqual(r['shoulder_deg'],0)
            self.assertAlmostEqual(r['elbow_deg'],0)
            self.assertAlmostEqual(compare(p,p,sign)['apparent_rise_mm'],0)

    def test_bad_landmarks(self):
        with self.assertRaises(ValueError):
            estimate([[0,0]]*5,1)

    def test_rise_and_tilt(self):
        import numpy as np
        def frame(angle):
            theta=np.radians(angle)
            pts=np.array([[0,0],[28,112.57],[162.9,117.77]],float)
            pts=pts@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
            points=np.vstack([pts,[[0,-80],[300,-80]]])*[2,-2]
            return points@np.array([[.96,.28],[-.28,.96]])+[150,400]
        before,after=frame(-30),frame(0)
        r=compare(before,after,1)
        self.assertAlmostEqual(r['before']['shoulder_deg'],30)
        self.assertAlmostEqual(r['apparent_rise_mm'],117.77*(1-np.cos(np.pi/6))+162.9/2)
        self.assertFalse(r['motion_allowed'])
