from unittest import TestCase
from unittest.mock import patch
import wrist_once as w


class FakePort:
    in_waiting=0
    def __init__(self,fail=False):
        self.mem=bytearray(80)
        self.mem[40:50]=w.OLD
        self.mem[9:13]=bytes.fromhex('4b 03 6e 0c')
        self.mem[31:33]=(3603).to_bytes(2,'little')
        self.sent=[]
        self.fail=fail

    def write(self,r):
        i,op,a=r[2],r[4],r[5]
        data=b''
        if op==2:
            n=r[6]
            if a==56:
                data=w.POSE[i-1].to_bytes(2,'little')
            elif a==40 and i!=4:
                data=b'\0'
            else:
                data=self.mem[a:a+n]
        else:
            assert i==4 and op==3
            self.sent.append(a)
            self.mem[a:a+len(r)-7]=r[6:-1]
            if a==42:
                self.mem[40]=1
        body=bytes([i,len(data)+2,0])+data
        self.reply=b'\xff\xff'+body+bytes([~sum(body)&255])
        if self.fail and op==3 and a==42:
            self.reply=b''
        return len(r)

    def read(self,n):
        return self.reply

    def reset_input_buffer(self):
        pass


class TestWrist(TestCase):
    def setUp(self):
        fixture=patch.object(w.json,'loads',return_value={'axes':[{}, {}, {}, dict(id=4,minimum=843,maximum=3182,offset_raw=3603,homing_offset=-1555,mode=0)]})
        path=patch.object(w,'FIELD')
        fixture.start()
        path.start()
        self.addCleanup(path.stop)
        self.addCleanup(fixture.stop)

    def test_unexpected_ack(self):
        p=FakePort(True)
        with self.assertRaises(IOError):
            w.align(p,lambda **x:None)
        self.assertEqual(p.sent,[46,42,40,46])
        self.assertEqual(p.mem[40],0)

    def test_auto_enable(self):
        p=FakePort()
        w.align(p,lambda **x:None)
        self.assertEqual(p.sent,[46,42,40,46])
        self.assertEqual(p.mem[40],0)
        self.assertEqual(p.mem[46:50],w.OLD[6:])
