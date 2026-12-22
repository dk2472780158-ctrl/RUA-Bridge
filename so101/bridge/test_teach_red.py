import unittest
from teach_red import Recorder


class TestTeach(unittest.TestCase):
    def test_pause_and_stop(self):
        r=Recorder()
        for i in range(100):
            q=[2000+(i//20)*100]+[2000]*5
            r.add(dict(start_ms=i*100,end_ms=i*100+2,raw_ticks=q,model=777,torque_enable=[0]*6))
            self.assertEqual(len(r.points),max(0,(i-12)//20))
        self.assertEqual(len(r.points),4)

    def test_torque(self):
        r=Recorder()
        with self.assertRaises(ValueError):
            r.add(dict(start_ms=10,raw_ticks=[2000]*6,model=777,torque_enable=[0,1,0,0,0,0]))
