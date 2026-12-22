import unittest
from torque_status import request, decode
from real_check import margins


class TestReadOnly(unittest.TestCase):
    def test_torque(self):
        self.assertEqual(request(1).hex(), 'ffff0104022801cf')
        self.assertEqual(decode(1, bytes.fromhex('ffff01030000fb')), 0)
        self.assertEqual(decode(1, bytes.fromhex('ffff01030001fa')), 1)
        for bad in [request(1)[:7], b'', bytes.fromhex('ffff01030001fb'),
                    bytes.fromhex('ffff02030000fa'), bytes.fromhex('ffff01030100fa')]:
            with self.assertRaises(ValueError):
                decode(1, bad)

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
