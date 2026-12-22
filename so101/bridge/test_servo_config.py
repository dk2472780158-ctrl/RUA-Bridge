import unittest
from unittest.mock import Mock
from servo_config import request, signed_offset, read_config


class ServoConfigTests(unittest.TestCase):
    def test_read_only(self):
        for i in range(1,7):
            for addr in range(256):
                if addr not in (9,11,31,33):
                    with self.assertRaises(ValueError): request(i,addr)
                    continue
                packet=request(i,addr)
                self.assertEqual(packet[:7],bytes([255,255,i,4,2,addr,1 if addr==33 else 2]))
                self.assertEqual(sum(packet[2:])%256,255)
        for i in (0,7,254):
            with self.assertRaises(ValueError): request(i,9)

    def test_offset(self):
        self.assertEqual([signed_offset(x) for x in (0,1,2047,2049,4095)],[0,1,2047,-1,-2047])
        with self.assertRaises(ValueError): signed_offset(4096)

    def test_response(self):
        port=Mock(in_waiting=0)
        port.write.return_value=8
        port.read.return_value=bytes.fromhex('ffff01030000fb')
        self.assertEqual(read_config(port,1,33),0)
        port.read.return_value=bytes.fromhex('ffff010400ff0fec')
        self.assertEqual(read_config(port,1,11),4095)
        port.read.return_value=request(1,9)
        with self.assertRaises(ValueError): read_config(port,1,9)

    def test_limits_are_distinct(self):
        from servo_config import compare
        axis=dict(name='elbow_flex',raw_min=991,raw_max=3218,soft_min=1051,soft_max=3158)
        row=dict(minimum=995,maximum=3199)
        for x,hw,sw in [(3213,-14,-55),(3199,0,-41),(3158,41,0),(990,-5,-61)]:
            values=compare(row,axis,x)
            self.assertEqual((values['configured_margin'],values['soft_margin']),(hw,sw))
