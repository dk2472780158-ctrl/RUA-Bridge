import unittest
import numpy as np
from encoder_replay import angles,evaluate,ROOT


class TestEncoderReplay(unittest.TestCase):
    def test_midpoint(self):
        np.testing.assert_allclose(angles([2097]*5,[[995,3199]]*5),0)

    def test_no_clipping_or_second_offset(self):
        q=angles([3213]*5,[[995,3199]]*5)
        self.assertAlmostEqual(q[2],98.10989010989)
        self.assertGreater(q[2],angles([3199]*5,[[995,3199]]*5)[2])

    def test_invalid_range(self):
        for rng in ([4,4],[-1,4095],[0,float('nan')]):
            with self.assertRaises(ValueError): angles([0]*5,[rng]*5)

    def test_saved_session(self):
        path=ROOT/'field/servo-config-1797960932167.json'
        if not path.exists():
            self.skipTest('Private session unavailable')
        data=evaluate(path)
        self.assertFalse(data['motion_allowed'])
        self.assertEqual(len(data['rows']),15)
        for r in data['rows']:
            if r['pose']=='snapshot':
                self.assertEqual(r['outside_model_ids'],[3])
                self.assertLess(r['finger_clearance_mm'],-10)
            elif r['pose']=='safe_rest':
                self.assertGreater(r['finger_clearance_mm'],30)


if __name__=='__main__':
    unittest.main()
