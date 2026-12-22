import unittest
from elbow_span import compare


class SpanTest(unittest.TestCase):
    def test_exact_fit(self):
        self.assertTrue(compare(1000,3048,(-90,90),4096)['offset_alone_can_fit'])

    def test_shift_invariant(self):
        for d in (4095,4096):
            a = compare(1001,3213,(-96.83,96.83),d)
            self.assertEqual(a, compare(901,3113,(-96.83,96.83),d))
            self.assertFalse(a['offset_alone_can_fit'])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            compare(3000,1000,(-90,90),4096)
