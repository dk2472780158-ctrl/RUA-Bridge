from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, MagicMock
import record_pose as rp


class TestPose(TestCase):
    def test_settles_and_preserves_red(self):
        a=[2445,2184,2142,2841,2516,2454]
        moving=[dict(raw_ticks=[2300+i*20,*a[1:]]) for i in range(10)]
        with TemporaryDirectory() as tmp, patch.object(rp,'WP_FILE',Path(tmp)/'pts.json'), \
             patch.object(rp,'connect',MagicMock()), patch.object(rp,'status',return_value=0), \
             patch.object(rp,'sample',side_effect=moving+[dict(raw_ticks=a)]*10), \
             patch.object(rp.time,'sleep'), patch('sys.argv',['record_pose','--name','blue']), \
             patch('builtins.print'):
            red=rp.load_store()['red']
            rp.main()
            self.assertEqual(rp.load_store()['red'],red)
            self.assertEqual(rp.load_store()['blue']['at_block'],a[:5])

    def test_torque_change(self):
        with TemporaryDirectory() as tmp, patch.object(rp,'WP_FILE',Path(tmp)/'pts.json'), \
             patch.object(rp,'connect',MagicMock()), patch.object(rp,'status',side_effect=[0]*6+[1]), \
             patch('sys.argv',['record_pose','--name','green']):
            with self.assertRaises(RuntimeError):
                rp.main()
            self.assertFalse(rp.WP_FILE.exists())
