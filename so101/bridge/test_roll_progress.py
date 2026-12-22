import unittest
from roll_progress import RollProgress


class TestRollProgress(unittest.TestCase):
    def test_stable(self):
        p=RollProgress(2125,2182)
        for i in range(6):
            self.assertIsNone(p.update(.02*i,2178+i%2))
        self.assertEqual(p.update(.13,2178),'near_target_stable')

    def test_gap(self):
        p=RollProgress(2125,2182)
        for t in [0,.02,.04,.06,.08,.16]:
            self.assertIsNone(p.update(t,2178))

    def test_timeout(self):
        for value in [2125,2150,2177]:
            p=RollProgress(2125,2182)
            for i in range(12):
                self.assertIsNone(p.update(i*.02,value))
            with self.assertRaises(RuntimeError):
                p.update(.26,value)

    def test_target_and_overshoot(self):
        self.assertEqual(RollProgress(2125,2182).update(.02,2180),'target_band')
        with self.assertRaises(RuntimeError):
            RollProgress(2125,2182).update(.02,2186)
