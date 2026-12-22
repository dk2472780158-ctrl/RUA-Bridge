import unittest
from rua_regions import check


class TestRegions(unittest.TestCase):
    def test_blind_order(self):
        self.assertTrue(check(dict(order=[3,2,1,0],raw='{"red":1,"tray":3}')))
        self.assertFalse(check(dict(order=[0,1,2,3],raw='{"red":1,"tray":3}')))

    def test_bad_outputs(self):
        for raw in ['{}','{"red":4,"tray":0}','{"red":4,"tray":true}',
                    '{"red":4,"tray":2,"move":true}','{"red":4,"tray":4}','junk']:
            self.assertFalse(check(dict(order=[0,1,2,3],raw=raw)))
