from unittest import TestCase
from unittest.mock import patch
from PIL import Image
from red_alignment import alignment
from wrist_check import measure,summarize
from rua_verify_tray import check


class TestRedAlignment(TestCase):
    def test_wide_is_not_confirmed(self):
        im=Image.new('RGB',(1280,720),'white')
        im.paste('black',(500,492,600,720))
        im.paste('black',(940,492,1040,720))
        im.paste('red',(560,200,935,450))
        self.assertEqual(measure(im)['status'],'jaw_geometry_uncertain')
        r=alignment(im)
        self.assertEqual(r['status'],'wide_unverified')
        self.assertEqual(r['span_px'],440)
        self.assertEqual(summarize([r]*6)['valid'],0)

    def test_red_only(self):
        obj={'red':dict(status='ok',box=[20,20,30,30]),
             'tray':dict(status='ok',corners=[[0,0],[100,0],[100,100],[0,100]]),
             'green':dict(status='clipped'),'blue':dict(status='ok')}
        with patch('rua_verify_tray.Image.open'),patch('rua_verify_tray.detect',return_value={'objects':obj}):
            with self.assertRaises(ValueError):
                check('test')
            report=check('test',red_only=True)
            self.assertEqual(report['incomplete'],['green'])
            self.assertEqual(report['inside_projection'],['red'])
            obj['red']['status']='clipped'
            with self.assertRaises(ValueError):
                check('test',red_only=True)
