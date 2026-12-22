import unittest
from torque_status import request, decode
from real_check import margins, compare_history


class TestReadOnly(unittest.TestCase):
    def test_torque(self):
        self.assertEqual(request(1).hex(), 'ffff0104022801cf')
        self.assertEqual(decode(1, bytes.fromhex('ffff01030000fb')), 0)
        self.assertEqual(decode(1, bytes.fromhex('ffff01030001fa')), 1)
        for bad in [request(1)[:7], b'', bytes.fromhex('ffff01030001fb'),
                    bytes.fromhex('ffff02030000fa'), bytes.fromhex('ffff01030100fa')]:
            with self.assertRaises(ValueError):
                decode(1, bad)

    def test_history(self):
        axes = [dict(id=i, name=str(i), raw_min=0, soft_min=10, soft_max=3900, raw_max=4000)
                for i in range(1,7)]
        cal = dict(joints=axes, ticks_per_rev=4096)
        joints = [dict(id=i,joint=str(i),actual=3062,target=3130) for i in range(1,7)]
        log = dict(calibration='so101-calibration-v1.json',stages=[dict(stage='safe_rest',joints=joints)])
        h = compare_history([3213]*6,cal,log)
        self.assertEqual(h['delta_from_rest_ticks'][2],151)
        self.assertEqual(h['stages']['safe_rest']['tracking_error_ticks'][2],-68)
        self.assertFalse(h['verified_model_angles'])
        joints.reverse()
        with self.assertRaises(ValueError):
            compare_history([3213]*6,cal,log)

    def test_limits(self):
        axes = [dict(id=i, raw_min=991, soft_min=1051, soft_max=3158, raw_max=3218)
                for i in range(1,7)]
        rows = margins([1050,1051,3213,3158,3157,3219], axes)
        self.assertEqual([r['margin'] for r in rows], [-1,0,-55,0,1,-61])
        self.assertFalse(rows[-1]['in_sweep'])
        with self.assertRaises(ValueError):
            margins([2000]*6, axes[::-1])


if __name__ == '__main__':
    unittest.main()
